"""Hugging Face GGUF discovery, split-GGUF grouping, Range resume, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import httpx

from aisearch.adapters.models import config
from aisearch.domain import models
from aisearch.ports import interfaces

_SPLIT_GGUF_RE = re.compile(
    r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)
_QUANT_RE = re.compile(
    r"(?:^|[._-])((?:IQ|Q)\d+(?:_[A-Z0-9_]+)?|BF16|FP16|F16|F32)(?:[._-]|$)",
    re.IGNORECASE,
)


class InsufficientDiskSpaceError(OSError):
    """Raised when free disk space is below the required 1.2x safety margin."""


@dataclass(frozen=True)
class _TreeEntry:
    path: str
    size: int
    sha256: str | None


def extract_quantization_tag(filename: str) -> str:
    """Extract canonical GGUF quantization label (e.g., Q4_K_M, Q8_0, FP16) from filename."""
    stem = Path(filename).name
    split_match = _SPLIT_GGUF_RE.match(stem)
    if split_match:
        stem = f"{split_match.group('base')}.gguf"
    match = _QUANT_RE.search(stem)
    if match:
        return match.group(1).upper()
    return "UNKNOWN"


class HuggingFaceModelDownloader:
    """ModelDownloader adapter supporting HF URLs, split-GGUF shards, Range resume, and SHA-256."""

    def __init__(
        self,
        dl_cfg: config.HFDownloaderConfig = config.DEFAULT_HF_DOWNLOADER_CONFIG,
        http_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._cfg = dl_cfg
        self._transport = http_transport

    def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
        """Parse a Hugging Face repo ID or file URL into (repo_id, optional_filename)."""
        raw = url_or_repo.strip()
        if not raw:
            raise ValueError("Пустой URL или идентификатор репозитория Hugging Face.")

        if "://" not in raw:
            cleaned = raw.strip("/")
            parts = [p for p in cleaned.split("/") if p]
            if len(parts) < 2:
                raise ValueError(
                    f"Ожидался формат 'owner/repo' или URL Hugging Face, получено: '{url_or_repo}'."
                )
            repo_id = f"{parts[0]}/{parts[1]}"
            filename = "/".join(parts[2:]) if len(parts) > 2 else None
            return repo_id, filename

        parsed = urlparse(raw)
        if "huggingface.co" not in (parsed.netloc or "").lower():
            raise ValueError(
                f"Поддерживаются только ссылки huggingface.co, получено: '{url_or_repo}'."
            )

        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Некорректный путь в URL Hugging Face: '{url_or_repo}'.")

        repo_id = f"{parts[0]}/{parts[1]}"
        if len(parts) >= 5 and parts[2] in ("blob", "resolve", "raw"):
            filename = "/".join(parts[4:])
            return repo_id, filename or None
        if len(parts) >= 4 and parts[2] == "tree":
            subpath = "/".join(parts[4:])
            return repo_id, subpath or None
        return repo_id, None

    def list_gguf_files(
        self,
        repo_id: str,
        hf_token: str | None = None,
    ) -> list[models.HFRepoFile]:
        """List GGUF artifacts in a Hugging Face repository, grouping multi-part split GGUFs."""
        entries = self._fetch_tree_entries(repo_id, hf_token)
        gguf_entries = [e for e in entries if e.path.lower().endswith(".gguf")]

        grouped_splits: dict[tuple[str, int], dict[int, _TreeEntry]] = {}
        singles: list[_TreeEntry] = []

        for entry in gguf_entries:
            split_match = _SPLIT_GGUF_RE.match(entry.path)
            if split_match:
                base = split_match.group("base")
                idx = int(split_match.group("idx"))
                total = int(split_match.group("total"))
                grouped_splits.setdefault((base, total), {})[idx] = entry
            else:
                singles.append(entry)

        results: list[models.HFRepoFile] = []
        for entry in singles:
            results.append(
                models.HFRepoFile(
                    filename=entry.path,
                    quantization=extract_quantization_tag(entry.path),
                    size_bytes=entry.size,
                    sha256=entry.sha256,
                    shard_filenames=(entry.path,),
                    is_split=False,
                )
            )

        for (_base, expected_total), shard_map in sorted(grouped_splits.items()):
            ordered = [shard_map[i] for i in sorted(shard_map)]
            first = ordered[0]
            if len(ordered) != expected_total:
                raise ValueError(
                    self._cfg.missing_shards_msg.format(
                        filename=first.path,
                        found=len(ordered),
                        expected=expected_total,
                    )
                )
            results.append(
                models.HFRepoFile(
                    filename=first.path,
                    quantization=extract_quantization_tag(first.path),
                    size_bytes=sum(s.size for s in ordered),
                    sha256=first.sha256,
                    shard_filenames=tuple(s.path for s in ordered),
                    is_split=True,
                )
            )

        results.sort(key=lambda item: (item.quantization, item.filename))
        return results

    def download_model(
        self,
        repo_id: str,
        repo_file: models.HFRepoFile,
        target_dir: Path,
        on_progress: interfaces.DownloadProgressCb | None,
        cancel: models.CancelToken,
        hf_token: str | None = None,
    ) -> Path:
        """Download single or split GGUF shards into .part files with Range resume and SHA-256."""
        shards = (
            list(repo_file.shard_filenames)
            if repo_file.shard_filenames
            else [repo_file.filename]
        )
        shard_meta = self._resolve_shard_metadata(repo_id, shards, repo_file, hf_token)
        fallback_total = repo_file.size_bytes if sum(s for _, s, _ in shard_meta) <= 0 else 0
        downloaded = self._download_resolved_items(
            repo_id=repo_id,
            items=shard_meta,
            target_dir=target_dir,
            on_progress=on_progress,
            cancel=cancel,
            hf_token=hf_token,
            preserve_subdirs=False,
            fallback_total_bytes=fallback_total,
        )
        return downloaded[0]

    def download_files(
        self,
        repo_id: str,
        filenames: Sequence[str],
        target_dir: Path,
        on_progress: interfaces.DownloadProgressCb | None = None,
        cancel: models.CancelToken | None = None,
        hf_token: str | None = None,
        preserve_subdirs: bool = True,
    ) -> list[Path]:
        """Download a set of repo files (ONNX graphs/weights, tokenizers, mmproj) with resume."""
        if not filenames:
            raise ValueError(self._cfg.empty_files_list_msg)
        active_cancel = cancel or models.CancelToken()
        normalized = [self._validate_relpath(name) for name in filenames]
        items = self._resolve_files_metadata(repo_id, normalized, hf_token)
        return self._download_resolved_items(
            repo_id=repo_id,
            items=items,
            target_dir=target_dir,
            on_progress=on_progress,
            cancel=active_cancel,
            hf_token=hf_token,
            preserve_subdirs=preserve_subdirs,
        )

    def _download_resolved_items(
        self,
        repo_id: str,
        items: list[tuple[str, int, str | None]],
        target_dir: Path,
        on_progress: interfaces.DownloadProgressCb | None,
        cancel: models.CancelToken,
        hf_token: str | None,
        preserve_subdirs: bool,
        fallback_total_bytes: int = 0,
    ) -> list[Path]:
        cancel.raise_if_cancelled()
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_paths = [
            self._resolve_dest_path(target_dir, rel, preserve_subdirs) for rel, _, _ in items
        ]
        total_bytes = sum(size for _, size, _ in items)
        if total_bytes <= 0:
            total_bytes = fallback_total_bytes
        self._check_disk_space(target_dir, total_bytes, dest_paths)

        total_shards = len(items)
        completed_before = 0
        started_at = time.monotonic()

        with self._create_client(hf_token) as client:
            for idx, ((rel, size, sha256), dest_path) in enumerate(
                zip(items, dest_paths, strict=True), start=1
            ):
                cancel.raise_if_cancelled()
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                part_path = dest_path.with_name(f"{dest_path.name}{self._cfg.part_suffix}")

                if dest_path.is_file() and self._verify_existing_file(dest_path, size, sha256):
                    completed_before += dest_path.stat().st_size
                    self._emit_progress(
                        on_progress=on_progress,
                        repo_id=repo_id,
                        filename=rel if preserve_subdirs else dest_path.name,
                        downloaded=completed_before,
                        total=total_bytes,
                        started_at=started_at,
                        current_shard=idx,
                        total_shards=total_shards,
                    )
                    continue

                self._download_single_shard(
                    client=client,
                    repo_id=repo_id,
                    shard_rel=rel,
                    part_path=part_path,
                    dest_path=dest_path,
                    expected_size=size,
                    expected_sha256=sha256,
                    completed_before=completed_before,
                    total_bytes=total_bytes,
                    started_at=started_at,
                    current_shard=idx,
                    total_shards=total_shards,
                    on_progress=on_progress,
                    cancel=cancel,
                )
                completed_before += dest_path.stat().st_size

        return dest_paths

    def _fetch_tree_entries(self, repo_id: str, hf_token: str | None) -> list[_TreeEntry]:
        url = self._cfg.hf_tree_api_template.format(repo_id=repo_id)
        with self._create_client(hf_token) as client:
            response = client.get(url)
            response.raise_for_status()
            payload = response.json()

        entries: list[_TreeEntry] = []
        if not isinstance(payload, list):
            return entries
        for raw in payload:
            if not isinstance(raw, dict) or raw.get("type") != "file":
                continue
            path = str(raw.get("path", ""))
            lfs = raw.get("lfs")
            if isinstance(lfs, dict):
                size = int(lfs.get("size") or raw.get("size") or 0)
                sha256 = str(lfs.get("oid")) if lfs.get("oid") else None
            else:
                size = int(raw.get("size") or 0)
                raw_oid = raw.get("oid")
                sha256 = str(raw_oid) if raw_oid and len(str(raw_oid)) == 64 else None
            entries.append(_TreeEntry(path=path, size=size, sha256=sha256))
        return entries

    def _validate_relpath(self, raw_path: str) -> str:
        cleaned = raw_path.strip().lstrip("/").replace("\\", "/")
        posix = PurePosixPath(cleaned)
        if not cleaned or posix.is_absolute() or ".." in posix.parts:
            raise ValueError(self._cfg.invalid_relpath_msg.format(filename=raw_path))
        return posix.as_posix()

    @staticmethod
    def _resolve_dest_path(
        target_dir: Path,
        rel_path: str,
        preserve_subdirs: bool,
    ) -> Path:
        if preserve_subdirs:
            return target_dir.joinpath(*PurePosixPath(rel_path).parts)
        return target_dir / Path(rel_path).name

    def _resolve_files_metadata(
        self,
        repo_id: str,
        filenames: list[str],
        hf_token: str | None,
    ) -> list[tuple[str, int, str | None]]:
        try:
            entries = {e.path: e for e in self._fetch_tree_entries(repo_id, hf_token)}
        except httpx.HTTPError:
            entries = {}
        resolved: list[tuple[str, int, str | None]] = []
        for rel in filenames:
            entry = entries.get(rel)
            if entry is not None:
                resolved.append((rel, entry.size, entry.sha256))
            else:
                resolved.append((rel, 0, None))
        return resolved

    def _resolve_shard_metadata(
        self,
        repo_id: str,
        shards: list[str],
        repo_file: models.HFRepoFile,
        hf_token: str | None,
    ) -> list[tuple[str, int, str | None]]:
        if len(shards) == 1 and repo_file.size_bytes > 0 and repo_file.sha256 is not None:
            return [(shards[0], repo_file.size_bytes, repo_file.sha256)]

        try:
            entries = {e.path: e for e in self._fetch_tree_entries(repo_id, hf_token)}
        except httpx.HTTPError:
            entries = {}

        resolved: list[tuple[str, int, str | None]] = []
        for idx, shard_rel in enumerate(shards):
            entry = entries.get(shard_rel)
            if entry is not None:
                resolved.append((shard_rel, entry.size, entry.sha256))
            elif idx == 0 and len(shards) == 1:
                resolved.append((shard_rel, repo_file.size_bytes, repo_file.sha256))
            else:
                resolved.append((shard_rel, 0, None))
        return resolved

    def _check_disk_space(
        self,
        target_dir: Path,
        total_bytes: int,
        dest_paths: list[Path],
    ) -> None:
        if total_bytes <= 0:
            return
        already_on_disk = 0
        for final_file in dest_paths:
            part_file = final_file.with_name(f"{final_file.name}{self._cfg.part_suffix}")
            if final_file.is_file():
                already_on_disk += final_file.stat().st_size
            elif part_file.is_file():
                already_on_disk += part_file.stat().st_size

        remaining_bytes = max(0, total_bytes - already_on_disk)
        required_bytes = int(remaining_bytes * self._cfg.disk_safety_multiplier)
        free_bytes = shutil.disk_usage(target_dir).free
        if free_bytes < required_bytes:
            raise InsufficientDiskSpaceError(
                self._cfg.insufficient_disk_msg.format(
                    target_dir=target_dir,
                    required_mb=max(1, required_bytes // (1024 * 1024)),
                    free_mb=free_bytes // (1024 * 1024),
                )
            )

    def _download_single_shard(
        self,
        client: httpx.Client,
        repo_id: str,
        shard_rel: str,
        part_path: Path,
        dest_path: Path,
        expected_size: int,
        expected_sha256: str | None,
        completed_before: int,
        total_bytes: int,
        started_at: float,
        current_shard: int,
        total_shards: int,
        on_progress: interfaces.DownloadProgressCb | None,
        cancel: models.CancelToken,
    ) -> None:
        url = self._cfg.hf_resolve_url_template.format(repo_id=repo_id, filename=shard_rel)
        existing_size = part_path.stat().st_size if part_path.is_file() else 0

        if expected_size > 0 and existing_size == expected_size:
            self._finalize_part_file(part_path, dest_path, expected_sha256)
            return

        headers: dict[str, str] = {}
        if existing_size > 0:
            headers["Range"] = f"bytes={existing_size}-"

        with client.stream("GET", url, headers=headers) as response:
            if response.status_code == 416 and existing_size > 0:
                self._finalize_part_file(part_path, dest_path, expected_sha256)
                return

            response.raise_for_status()
            is_partial = response.status_code == 206 and existing_size > 0
            open_mode = "ab" if is_partial else "wb"
            shard_downloaded = existing_size if is_partial else 0

            if total_bytes <= 0:
                content_len = response.headers.get("Content-Length")
                if content_len and content_len.isdigit():
                    total_bytes = completed_before + shard_downloaded + int(content_len)

            with part_path.open(open_mode) as handle:
                for chunk in response.iter_bytes(chunk_size=self._cfg.chunk_size_bytes):
                    if cancel.is_cancelled():
                        raise models.OperationCancelledError(self._cfg.cancelled_msg)
                    if not chunk:
                        continue
                    handle.write(chunk)
                    shard_downloaded += len(chunk)
                    self._emit_progress(
                        on_progress=on_progress,
                        repo_id=repo_id,
                        filename=Path(shard_rel).name,
                        downloaded=completed_before + shard_downloaded,
                        total=total_bytes,
                        started_at=started_at,
                        current_shard=current_shard,
                        total_shards=total_shards,
                    )

        self._finalize_part_file(part_path, dest_path, expected_sha256)

    def _finalize_part_file(
        self,
        part_path: Path,
        dest_path: Path,
        expected_sha256: str | None,
    ) -> None:
        if expected_sha256:
            actual_sha256 = self._compute_sha256(part_path)
            if actual_sha256.lower() != expected_sha256.lower():
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    self._cfg.sha256_mismatch_msg.format(
                        filename=dest_path.name,
                        expected=expected_sha256,
                        actual=actual_sha256,
                    )
                )
        part_path.replace(dest_path)

    def _verify_existing_file(
        self,
        dest_path: Path,
        expected_size: int,
        expected_sha256: str | None,
    ) -> bool:
        if expected_size > 0 and dest_path.stat().st_size != expected_size:
            return False
        if expected_sha256:
            return self._compute_sha256(dest_path).lower() == expected_sha256.lower()
        if expected_size <= 0:
            return dest_path.stat().st_size > 0
        return True

    def _compute_sha256(self, file_path: Path) -> str:
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            while True:
                block = handle.read(self._cfg.chunk_size_bytes)
                if not block:
                    break
                digest.update(block)
        return digest.hexdigest()

    def _create_client(self, hf_token: str | None) -> httpx.Client:
        headers: dict[str, str] = {"User-Agent": self._cfg.user_agent}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        timeout = httpx.Timeout(
            self._cfg.http_timeout_s,
            connect=self._cfg.http_connect_timeout_s,
        )
        kwargs: dict[str, Any] = {
            "headers": headers,
            "timeout": timeout,
            "follow_redirects": True,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    @staticmethod
    def _emit_progress(
        on_progress: interfaces.DownloadProgressCb | None,
        repo_id: str,
        filename: str,
        downloaded: int,
        total: int,
        started_at: float,
        current_shard: int,
        total_shards: int,
    ) -> None:
        if on_progress is None:
            return
        elapsed = max(0.001, time.monotonic() - started_at)
        speed_mbps = (downloaded / (1024.0 * 1024.0)) / elapsed
        percent = min(100.0, (downloaded / total) * 100.0) if total > 0 else 0.0
        eta: float | None = None
        if total > 0 and downloaded > 0 and speed_mbps > 0:
            remaining_mb = max(0.0, (total - downloaded) / (1024.0 * 1024.0))
            eta = remaining_mb / speed_mbps

        on_progress(
            models.DownloadProgress(
                repo_id=repo_id,
                filename=filename,
                downloaded_bytes=downloaded,
                total_bytes=total,
                percent=round(percent, 2),
                speed_mbps=round(speed_mbps, 2),
                eta_seconds=round(eta, 1) if eta is not None else None,
                current_shard=current_shard,
                total_shards=total_shards,
            )
        )
