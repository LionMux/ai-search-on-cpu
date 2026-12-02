"""Rotating JSONL diagnostic trace logger with secret redaction."""

from __future__ import annotations

import json
import re
import threading
import zipfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import pydantic

from aisearch.adapters import config
from aisearch.domain import models

_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{8,}")
_QUERY_TRACE_ADAPTER: pydantic.TypeAdapter[models.QueryTrace] = pydantic.TypeAdapter(
    models.QueryTrace
)


def redact_text(
    text: str,
    placeholder: str = config.DEFAULT_ADAPTERS_CONFIG.telemetry.redacted_placeholder,
) -> str:
    """Redact Hugging Face tokens and Bearer secrets from free-form text."""
    masked = _HF_TOKEN_RE.sub(placeholder, text)
    return _BEARER_RE.sub(f"Bearer {placeholder}", masked)


class JsonlTraceLogger:
    """Implements TraceLogger with rotating JSONL persistence and secret redaction."""

    def __init__(
        self,
        telemetry_cfg: config.TelemetryConfig = config.DEFAULT_ADAPTERS_CONFIG.telemetry,
    ) -> None:
        self._cfg = telemetry_cfg
        self._lock = threading.RLock()
        self._traces_dir = Path(self._cfg.traces_dir)
        self._trace_path = self._traces_dir / self._cfg.trace_filename
        self._audit_path = self._traces_dir / self._cfg.audit_filename

    def log_query_trace(self, trace: models.QueryTrace) -> None:
        """Persist a QueryTrace record to rotating JSONL without leaking tokens."""
        raw_payload = _QUERY_TRACE_ADAPTER.dump_python(trace, mode="json")
        payload = self._sanitize_value(raw_payload)
        line = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            self._append_rotating_line(self._trace_path, line)

    def log_ingestion_audit(
        self,
        workspace_id: str,
        source_id: str,
        event: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Persist a structured ingestion audit event to rotating JSONL."""
        record = {
            "timestamp": datetime.now().isoformat(),
            "workspace_id": workspace_id,
            "source_id": source_id,
            "event": event,
            "details": self._sanitize_value(dict(details or {})),
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self._append_rotating_line(self._audit_path, line)

    def get_query_trace(self, trace_id: str) -> models.QueryTrace | None:
        """Retrieve a previously recorded QueryTrace by its trace_id."""
        with self._lock:
            for file_path in self._iter_trace_files(self._trace_path):
                for raw_line in reversed(self._read_lines(file_path)):
                    parsed = self._parse_json_line(raw_line)
                    if parsed is None or parsed.get("trace_id") != trace_id:
                        continue
                    trace = self._deserialize_query_trace(parsed)
                    if trace is not None:
                        return trace
        return None

    def list_recent_traces(self, limit: int = 20) -> list[models.QueryTrace]:
        """Return the most recent QueryTrace records newest-first."""
        if limit <= 0:
            return []
        collected: list[models.QueryTrace] = []
        with self._lock:
            for file_path in self._iter_trace_files(self._trace_path):
                for raw_line in reversed(self._read_lines(file_path)):
                    parsed = self._parse_json_line(raw_line)
                    if parsed is None:
                        continue
                    trace = self._deserialize_query_trace(parsed)
                    if trace is None:
                        continue
                    collected.append(trace)
                    if len(collected) >= limit:
                        return collected
        return collected

    def export_diagnostic_bundle(self, output_zip_path: Path) -> Path:
        """Package trace, audit, and app log files into a redacted ZIP diagnostic bundle."""
        output_zip_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            self._lock,
            zipfile.ZipFile(output_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf,
        ):
            written_names: set[str] = set()
            candidates: list[Path] = []
            for base_path in (self._trace_path, self._audit_path):
                candidates.extend(self._iter_trace_files(base_path))
            for extra_name in (self._cfg.app_log_filename, "desktop_crash.log"):
                extra_path = self._traces_dir / extra_name
                if extra_path.is_file():
                    candidates.append(extra_path)

            for file_path in candidates:
                if file_path.is_file() and file_path.name not in written_names:
                    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
                    zf.writestr(file_path.name, self._sanitize_text(raw_text))
                    written_names.add(file_path.name)
        return output_zip_path

    def _append_rotating_line(self, target_path: Path, line: str) -> None:
        """Append one JSONL line, rotating backups when max_file_bytes is exceeded."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        encoded_len = len(line.encode("utf-8")) + 1
        if (
            target_path.exists()
            and target_path.stat().st_size + encoded_len > self._cfg.max_file_bytes
        ):
            self._rotate_files(target_path)
        with target_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.write("\n")

    def _rotate_files(self, base_path: Path) -> None:
        """Rotate target.jsonl -> target.jsonl.1 ... up to backup_count."""
        oldest = Path(f"{base_path}.{self._cfg.backup_count}")
        if oldest.exists():
            oldest.unlink()
        for idx in range(self._cfg.backup_count - 1, 0, -1):
            src = Path(f"{base_path}.{idx}")
            dst = Path(f"{base_path}.{idx + 1}")
            if src.exists():
                src.replace(dst)
        if base_path.exists():
            base_path.replace(Path(f"{base_path}.1"))

    def _iter_trace_files(self, base_path: Path) -> list[Path]:
        """Return active file followed by rotated backups newest-to-oldest."""
        files = [base_path]
        for idx in range(1, self._cfg.backup_count + 1):
            files.append(Path(f"{base_path}.{idx}"))
        return [path for path in files if path.is_file()]

    @staticmethod
    def _read_lines(path: Path) -> list[str]:
        """Read non-empty stripped lines from a JSONL file."""
        return [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @staticmethod
    def _parse_json_line(raw_line: str) -> dict[str, Any] | None:
        """Parse a JSONL line safely, skipping malformed lines."""
        try:
            loaded = json.loads(raw_line)
            return loaded if isinstance(loaded, dict) else None
        except json.JSONDecodeError:
            return None

    def _sanitize_text(self, text: str) -> str:
        """Redact Hugging Face tokens and Bearer secrets from free-form text."""
        return redact_text(text, self._cfg.redacted_placeholder)

    def _sanitize_value(self, value: Any, key_hint: str = "") -> Any:
        """Recursively redact sensitive fields and token patterns."""
        lowered_key = key_hint.lower()
        if any(frag in lowered_key for frag in self._cfg.secret_key_fragments) and isinstance(
            value, str
        ):
            return self._cfg.redacted_placeholder if value else ""
        if isinstance(value, str):
            return self._sanitize_text(value)
        if isinstance(value, Mapping):
            return {
                str(k): self._sanitize_value(v, str(k))
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self._sanitize_value(item, key_hint) for item in value]
        if isinstance(value, tuple):
            return [self._sanitize_value(item, key_hint) for item in value]
        return value

    def _deserialize_query_trace(self, data: dict[str, Any]) -> models.QueryTrace | None:
        """Reconstruct a QueryTrace dataclass via Pydantic TypeAdapter, skipping corrupt entries."""
        try:
            return _QUERY_TRACE_ADAPTER.validate_python(data)
        except pydantic.ValidationError:
            return None
