"""Output formatters (table and JSON) for aisearch-cli."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from aisearch.cli import config as cli_config
from aisearch.domain import models


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def to_json(payload: Any) -> str:
    """Serialize any dataclass, sequence, or dictionary to deterministic UTF-8 JSON."""
    if is_dataclass(payload) and not isinstance(payload, type):
        payload = asdict(payload)
    return json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)] + "…"


def render_table(headers: list[str], rows: list[list[str]], max_cell: int = 64) -> str:
    """Render an aligned plain-text table for terminal output."""
    truncated = [[_truncate(str(cell), max_cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in truncated:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(row) for row in truncated)
    return "\n".join(lines)


def format_workspace(
    ws: models.Workspace,
    output_format: str,
) -> str:
    """Format Workspace information."""
    if output_format == "json":
        return to_json(ws)
    rows = [[
        ws.workspace_id,
        ws.name,
        ws.mode.value,
        str(ws.root_path),
        ws.active_llm_model_id or "-",
        ws.active_embedding_model_id or "-",
    ]]
    return render_table(
        ["ID", "Name", "Mode", "Path", "LLM", "Embedder"],
        rows,
        cli_config.DEFAULT_CLI_CONFIG.max_table_cell_chars,
    )


def format_sources(
    sources: list[models.SourceDocument],
    output_format: str,
) -> str:
    """Format list of workspace sources."""
    if output_format == "json":
        return to_json({"sources": sources})
    if not sources:
        return cli_config.DEFAULT_CLI_MESSAGES.no_sources
    rows = [
        [
            src.source_id,
            src.file_name,
            "ON" if src.enabled else "OFF",
            src.status.value,
            f"{src.ocr_pages_done}/{src.ocr_pages_total}" if src.ocr_pages_total else "-",
            src.error_message or "-",
        ]
        for src in sources
    ]
    return render_table(
        ["Source ID", "File", "Enabled", "Status", "OCR", "Error"],
        rows,
        cli_config.DEFAULT_CLI_CONFIG.max_table_cell_chars,
    )


def format_models(
    profiles: list[models.ModelProfile],
    output_format: str,
    active_llm_id: str | None = None,
    active_emb_id: str | None = None,
) -> str:
    """Format available preset and downloaded model profiles."""
    if output_format == "json":
        return to_json({
            "active_llm_model_id": active_llm_id,
            "active_embedding_model_id": active_emb_id,
            "models": profiles,
        })
    if not profiles:
        return cli_config.DEFAULT_CLI_MESSAGES.no_models
    rows = [
        [
            m.model_id,
            m.role.value,
            m.quantization,
            f"{m.estimated_ram_mb} MB",
            "yes" if (m.local_path is not None and m.local_path.exists()) else "no",
            "*" if m.model_id in {active_llm_id, active_emb_id} else "",
        ]
        for m in profiles
    ]
    return render_table(
        ["Model ID", "Role", "Quant", "Est RAM", "Downloaded", "Active"],
        rows,
        cli_config.DEFAULT_CLI_CONFIG.max_table_cell_chars,
    )


def format_compatibility(
    hw: models.HardwareInfo,
    report: models.CompatibilityReport,
    output_format: str,
) -> str:
    """Format hardware probe and compatibility report."""
    if output_format == "json":
        return to_json({"hardware": hw, "compatibility": report})
    rows = [[
        f"{hw.total_ram_mb} MB",
        f"{hw.available_ram_mb} MB",
        f"{hw.effective_ram_budget_mb} MB",
        str(hw.physical_cores),
        "yes" if hw.llama_avx2_compatible else "no",
        "yes" if hw.onnx_avx2_compatible else "no",
        "PASS" if report.is_compatible else "FAIL",
        "; ".join(report.reasons) or "OK",
    ]]
    headers = [
        "Total RAM",
        "Avail RAM",
        "Budget",
        "P-Cores",
        "AVX2 llama",
        "AVX2 onnx",
        "Result",
        "Note",
    ]
    return render_table(
        headers,
        rows,
        cli_config.DEFAULT_CLI_CONFIG.max_table_cell_chars,
    )


def format_db_summary(summary: models.DatabaseCoverageSummary, output_format: str) -> str:
    """Format DatabaseCoverageSummary for `aisearch-cli db summary`."""
    if output_format == "json":
        return to_json(summary)
    header = (
        f"Workspace: {summary.workspace_id} | Sources: {summary.indexed_enabled_sources}/"
        f"{summary.enabled_sources} enabled indexed (total {summary.total_sources}) | "
        f"Chunks: {summary.total_chunks} | Chat unlocked: {summary.chat_unlocked}"
    )
    if not summary.sources:
        return f"{header}\n{cli_config.DEFAULT_CLI_MESSAGES.no_sources}"
    return f"{header}\n{format_sources(list(summary.sources), 'table')}"


def format_rag_response(response: models.RagResponse, output_format: str) -> str:
    """Format RagResponse for `aisearch-cli ask`."""
    if output_format == "json":
        return to_json(response)
    lines = [
        f"Trace ID: {response.trace_id}",
        f"Decision: {response.decision.value}",
        (
            f"Coverage: {response.coverage.indexed_count}/"
            f"{response.coverage.total_enabled_count} active sources"
        ),
    ]
    if response.verification is not None:
        lines.append(f"Verification: {response.verification.verdict.value}")
    if response.uncalibrated_warning:
        lines.append("Warning: active embedding profile is uncalibrated.")
    lines.append("")
    lines.append(response.answer_text)
    if response.candidates:
        lines.append("")
        lines.append("Sources:")
        for cand in response.candidates:
            loc = f"p.{cand.chunk.span.page_number}" if cand.chunk.span.page_number else "-"
            lines.append(
                f"  [{cand.chunk.chunk_id}] {cand.chunk.source_name} ({loc}) "
                f"dense={cand.dense_score:.3f} rrf={cand.rrf_score:.4f}"
            )
    if response.diagnostics_summary:
        lines.append("")
        lines.append(response.diagnostics_summary)
    return "\n".join(lines)


def format_trace(trace: models.QueryTrace | None, output_format: str) -> str:
    """Format QueryTrace for `aisearch-cli diagnose trace`."""
    if output_format == "json":
        return to_json({"trace": trace})
    if trace is None:
        return cli_config.DEFAULT_CLI_MESSAGES.no_traces
    verdict = trace.verification_result.verdict.value if trace.verification_result else "-"
    lines = [
        f"Trace ID: {trace.trace_id}",
        f"Query: {trace.query}",
        f"Decision: {trace.abstention_decision.value} | Verification: {verdict}",
        (
            f"Max Dense: {trace.max_dense_score:.4f} | "
            f"Hard Reject: {trace.hard_reject_threshold:.4f} | "
            f"Answer Floor: {trace.answer_floor_threshold:.4f}"
        ),
        (
            f"Timing: ttft={trace.ttft_ms}ms total={trace.total_ms:.1f}ms "
            f"tok/s={trace.tokens_per_sec}"
        ),
    ]
    if trace.top_candidates:
        rows = [
            [
                str(c.chunk.chunk_id),
                c.chunk.source_name,
                f"{c.dense_score:.4f}",
                f"{c.bm25_score:.4f}",
                f"{c.rrf_score:.4f}",
            ]
            for c in trace.top_candidates
        ]
        lines.append(
            render_table(
                ["Chunk", "File", "Dense", "BM25", "RRF"],
                rows,
                cli_config.DEFAULT_CLI_CONFIG.max_table_cell_chars,
            )
        )
    return "\n".join(lines)


def format_runtime_settings(
    settings: models.RuntimeSettings,
    output_format: str,
    restarted_llm: bool | None = None,
) -> str:
    """Format RuntimeSettings for `aisearch-cli settings show|set`."""
    if output_format == "json":
        payload: dict[str, Any] = {"settings": settings}
        if restarted_llm is not None:
            payload["restarted_llm"] = restarted_llm
        return to_json(payload)
    rows = [
        ["n_ctx", str(settings.n_ctx)],
        ["max_tokens", str(settings.max_tokens) if settings.max_tokens is not None else "Auto"],
        ["reasoning_budget", str(settings.reasoning_budget)],
        ["temperature", f"{settings.temperature:.2f}"],
        ["response_style", settings.response_style.value],
    ]
    out = render_table(
        ["Setting", "Value"],
        rows,
        cli_config.DEFAULT_CLI_CONFIG.max_table_cell_chars,
    )
    if restarted_llm:
        out = f"{out}\n{cli_config.DEFAULT_CLI_MESSAGES.settings_restarted_note}"
    return out
