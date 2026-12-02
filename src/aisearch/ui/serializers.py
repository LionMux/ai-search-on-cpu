"""Typed Pydantic/JSON serializers mapping domain dataclasses to UI HTTP/SSE payloads."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from aisearch.adapters.embeddings import config as emb_config
from aisearch.core import config as core_config
from aisearch.domain import models
from aisearch.ui import config as ui_config


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def serialize_workspace(ws: models.Workspace) -> dict[str, Any]:
    """Serialize Workspace domain entity for UI consumption."""
    return {
        "workspace_id": ws.workspace_id,
        "name": ws.name,
        "mode": ws.mode.name,
        "root_path": str(ws.root_path),
        "db_path": str(ws.db_path),
        "created_at": ws.created_at.isoformat(),
        "active_embedding_model_id": ws.active_embedding_model_id,
        "active_llm_model_id": ws.active_llm_model_id,
    }


def serialize_source(src: models.SourceDocument) -> dict[str, Any]:
    """Serialize SourceDocument for the left sources panel."""
    return {
        "source_id": src.source_id,
        "workspace_id": src.workspace_id,
        "file_path": str(src.file_path),
        "relative_path": src.relative_path,
        "file_name": src.file_name,
        "file_ext": src.extension,
        "size_bytes": src.size_bytes,
        "enabled": src.enabled,
        "status": src.status.value,
        "error_message": src.error_message,
        "total_pages": src.total_pages,
        "ocr_current_page": src.ocr_pages_done,
        "ocr_total_pages": src.ocr_pages_total,
        "indexed_at": _iso(src.indexed_at),
        "chunk_count": src.chunk_count,
    }


def serialize_coverage(
    coverage: models.CoverageMetadata,
    chat_unlocked: bool,
    messages: ui_config.UIMessagesConfig = ui_config.DEFAULT_UI_MESSAGES,
) -> dict[str, Any]:
    """Serialize coverage snapshot including UI banner text."""
    banner_text = ""
    if not chat_unlocked:
        banner_text = messages.chat_locked_hint
    elif not coverage.is_complete and coverage.total_enabled_count > 0:
        banner_text = messages.incomplete_coverage_template.format(
            indexed=coverage.indexed_count,
            total=coverage.total_enabled_count,
        )
    return {
        "indexed_count": coverage.indexed_count,
        "total_enabled_count": coverage.total_enabled_count,
        "is_complete": coverage.is_complete,
        "pending_files": list(coverage.pending_files),
        "failed_files": list(coverage.failed_files),
        "chat_unlocked": chat_unlocked,
        "banner_text": banner_text,
    }


def serialize_chunk(chunk: models.SourceChunk) -> dict[str, Any]:
    """Serialize SourceChunk for citation preview drawer."""
    has_visual_crop = bool(chunk.span.media_path and Path(chunk.span.media_path).is_file())
    return {
        "chunk_id": chunk.chunk_id,
        "source_id": chunk.source_id,
        "file_name": chunk.source_name or Path(chunk.relative_path).name,
        "relative_path": chunk.relative_path,
        "page_number": chunk.span.page_number,
        "sheet_name": chunk.span.sheet_name,
        "section_title": chunk.span.section_title,
        "char_start": chunk.span.char_start,
        "char_end": chunk.span.char_end,
        "extraction_method": chunk.span.extraction_method.value,
        "ocr_confidence": chunk.span.ocr_confidence,
        "bbox": list(chunk.span.bbox) if chunk.span.bbox is not None else None,
        "visual_caption": chunk.span.visual_caption,
        "has_visual_crop": has_visual_crop,
        "text": chunk.text,
    }


def serialize_candidate_citation(
    candidate: models.RetrievalCandidate,
    verified_chunk_ids: set[int] | None = None,
    citation_number: int | None = None,
) -> dict[str, Any]:
    """Serialize a retrieval candidate as a clickable citation chip payload."""
    chunk = candidate.chunk
    cid = chunk.chunk_id
    return {
        "citation_number": citation_number,
        "chunk_id": cid,
        "source_id": chunk.source_id,
        "file_name": chunk.source_name or Path(chunk.relative_path).name,
        "page_number": chunk.span.page_number,
        "sheet_name": chunk.span.sheet_name,
        "dense_score": candidate.dense_score,
        "bm25_score": candidate.bm25_score,
        "rrf_score": candidate.rrf_score,
        "verified": cid in verified_chunk_ids if (verified_chunk_ids and cid is not None) else True,
        "is_visual": chunk.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE,
        "has_visual_crop": bool(chunk.span.media_path and Path(chunk.span.media_path).is_file()),
    }


def serialize_hardware(hw: models.HardwareInfo) -> dict[str, Any]:
    """Serialize HardwareInfo for the model manager modal."""
    return {
        "total_ram_mb": hw.total_ram_mb,
        "available_ram_mb": hw.available_ram_mb,
        "effective_ram_budget_mb": hw.effective_ram_budget_mb,
        "physical_cores": hw.physical_cores,
        "logical_cores": hw.logical_cores,
        "has_avx": hw.has_avx,
        "has_avx2": hw.has_avx2,
        "has_avx512": hw.has_avx512,
        "avx2_llama": hw.llama_avx2_compatible,
        "avx2_onnx": hw.onnx_avx2_compatible,
        "free_disk_mb": hw.free_disk_mb,
    }


def is_model_profile_downloaded(profile: models.ModelProfile) -> bool:
    """Check whether model weights exist locally (handling directory-backed ONNX presets)."""
    if profile.local_path is None:
        return False
    gemma_cfg = emb_config.DEFAULT_ONNX_GEMMA_CONFIG
    server_cfg = ui_config.DEFAULT_SERVER_CONFIG
    if profile.backend == server_cfg.onnx_multimodal_backend:
        if profile.local_path.is_file():
            return True
        if not profile.local_path.is_dir():
            return False
        return (
            (profile.local_path / gemma_cfg.text_model_relpath).is_file()
            or (profile.local_path / Path(gemma_cfg.text_model_relpath).name).is_file()
        )
    if profile.backend == server_cfg.fastembed_backend:
        if profile.local_path.is_file():
            return True
        return profile.local_path.is_dir() and any(profile.local_path.iterdir())
    return profile.local_path.exists()


def serialize_model_profile(
    profile: models.ModelProfile,
    compat: models.CompatibilityReport | None = None,
    is_active: bool = False,
    is_calibrated: bool = True,
) -> dict[str, Any]:
    """Serialize ModelProfile together with compatibility and download status."""
    is_downloaded = is_model_profile_downloaded(profile)
    mmproj_downloaded = (
        profile.mmproj_local_path is not None and profile.mmproj_local_path.is_file()
    )
    supports_vision = bool(
        mmproj_downloaded
        or (
            profile.backend == ui_config.DEFAULT_SERVER_CONFIG.onnx_multimodal_backend
            and is_downloaded
        )
    )
    reason = "; ".join(compat.reasons) if (compat is not None and compat.reasons) else ""
    return {
        "model_id": profile.model_id,
        "display_name": profile.display_name,
        "role": profile.role.name,
        "repo_id": profile.repo_id,
        "filename": profile.filename,
        "quantization": profile.quantization,
        "estimated_ram_mb": profile.estimated_ram_mb,
        "estimated_disk_mb": profile.estimated_disk_mb,
        "is_preset": profile.is_preset,
        "is_downloaded": is_downloaded,
        "is_active": is_active,
        "is_calibrated": is_calibrated,
        "compatible": compat.is_compatible if compat is not None else True,
        "compatibility_reason": reason,
        "description": profile.description,
        "mmproj_filename": profile.mmproj_filename,
        "mmproj_downloaded": mmproj_downloaded,
        "supports_vision": supports_vision,
    }


def serialize_hf_file(
    repo_file: models.HFRepoFile,
    compat: models.CompatibilityReport | None = None,
) -> dict[str, Any]:
    """Serialize Hugging Face GGUF artifact with split-shard and compatibility info."""
    size_gb = round(repo_file.size_bytes / (1024**3), 2)
    return {
        "name": repo_file.quantization or repo_file.filename,
        "filename": repo_file.filename,
        "quantization": repo_file.quantization,
        "size_bytes": repo_file.size_bytes,
        "size_gb": size_gb,
        "is_split": repo_file.is_split,
        "shard_count": len(repo_file.shard_filenames) if repo_file.is_split else 1,
        "compatible": compat.is_compatible if compat is not None else True,
        "reasons": list(compat.reasons) if compat is not None else [],
    }


def serialize_download_progress(progress: models.DownloadProgress) -> dict[str, Any]:
    """Serialize DownloadProgress for SSE streaming."""
    return {
        "repo_id": progress.repo_id,
        "filename": progress.filename,
        "downloaded_bytes": progress.downloaded_bytes,
        "total_bytes": progress.total_bytes,
        "percent": progress.percent,
        "speed_mb_s": progress.speed_mbps,
        "eta_seconds": progress.eta_seconds,
        "shard_index": progress.current_shard,
        "shard_total": progress.total_shards,
    }


def serialize_indexing_event(event: models.IndexingProgressEvent) -> dict[str, Any]:
    """Serialize IndexingProgressEvent for SSE streaming."""
    return {
        "workspace_id": event.workspace_id,
        "source_id": event.source_id,
        "file_name": event.file_name,
        "stage": event.stage,
        "current_page": event.current_page,
        "total_pages": event.total_pages,
        "indexed_count": event.indexed_count,
        "total_count": event.total_count,
        "status": event.status.value,
        "message": event.message,
        "percent": event.percent,
        "processed_chunks": event.processed_chunks,
        "total_chunks": event.total_chunks,
    }


def serialize_trace(trace: models.QueryTrace) -> dict[str, Any]:
    """Serialize QueryTrace for DB diagnostic inspector."""
    verdict = trace.verification_result.verdict.value if trace.verification_result else None
    return {
        "trace_id": trace.trace_id,
        "timestamp": trace.timestamp.isoformat(),
        "workspace_id": trace.workspace_id,
        "query": trace.query,
        "embedding_model_id": trace.embedding_model_id,
        "llm_model_id": trace.llm_model_id,
        "is_calibrated": trace.is_calibrated,
        "gate_decision": trace.abstention_decision.value,
        "verification_verdict": verdict,
        "max_dense_score": trace.max_dense_score,
        "abstention_threshold": trace.hard_reject_threshold,
        "answer_floor_threshold": trace.answer_floor_threshold,
        "ttft_ms": trace.ttft_ms,
        "total_ms": trace.total_ms,
        "tokens_per_sec": trace.tokens_per_sec,
        "candidates": [serialize_candidate_citation(c) for c in trace.top_candidates],
        "error_message": trace.error_message,
    }


def serialize_db_summary(
    summary: models.DatabaseCoverageSummary,
    latest_trace: models.QueryTrace | None = None,
) -> dict[str, Any]:
    """Serialize DatabaseCoverageSummary and optional latest QueryTrace."""
    return {
        "workspace_id": summary.workspace_id,
        "total_sources": summary.total_sources,
        "enabled_sources": summary.enabled_sources,
        "indexed_enabled_sources": summary.indexed_enabled_sources,
        "pending_enabled_sources": summary.pending_enabled_sources,
        "stale_enabled_sources": summary.stale_enabled_sources,
        "failed_enabled_sources": summary.failed_enabled_sources,
        "total_chunks": summary.total_chunks,
        "embedding_model_id": summary.active_embedding_model_id,
        "active_vector_index_id": summary.active_vector_index_id,
        "chat_unlocked": summary.chat_unlocked,
        "is_complete": summary.is_complete,
        "sources": [serialize_source(src) for src in summary.sources],
        "latest_trace": serialize_trace(latest_trace) if latest_trace is not None else None,
    }


def serialize_retrieval_debug(
    debug: models.RetrievalDebugInfo | None,
) -> dict[str, Any] | None:
    """Serialize RetrievalDebugInfo for the expandable Retrieval Inspector in chat."""
    if debug is None:
        return None
    return {
        "raw_query": debug.raw_query,
        "embedding_query": debug.embedding_query,
        "fts_query": debug.fts_query,
        "embedding_model_id": debug.embedding_model_id,
        "active_sources_count": debug.active_sources_count,
        "max_dense_score": debug.max_dense_score,
        "hard_reject_threshold": debug.hard_reject_threshold,
        "answer_floor_threshold": debug.answer_floor_threshold,
        "decision": debug.decision.value,
        "candidates": [serialize_candidate_citation(c) for c in debug.candidates],
        "steps": [
            {
                "step_index": s.step_index,
                "query": s.query,
                "embedding_query": s.embedding_query,
                "fts_query": s.fts_query,
                "found_count": s.found_count,
                "max_dense_score": s.max_dense_score,
                "rationale": s.rationale,
            }
            for s in debug.steps
        ],
        "react_mode": debug.react_mode,
        "selected_count": debug.selected_count,
        "target_max_tokens": debug.target_max_tokens,
        "score_cutoff": debug.score_cutoff,
        "detail_mode": debug.detail_mode,
        "response_style": getattr(debug, "response_style", models.ResponseStyle.COHERENT.value),
    }


def serialize_settings(
    settings: models.RuntimeSettings,
    hw_ram_mb: int = 0,
) -> dict[str, Any]:
    """Serialize RuntimeSettings and allowed options for UI controls."""
    ram_gb = round(hw_ram_mb / 1024, 1) if hw_ram_mb > 0 else 0.0
    return {
        "n_ctx": settings.n_ctx,
        "max_tokens": settings.max_tokens,
        "reasoning_budget": settings.reasoning_budget,
        "temperature": settings.temperature,
        "response_style": settings.response_style.value,
        "limits": {
            "allowed_n_ctx": list(core_config.ALLOWED_N_CTX),
            "response_styles": [
                models.ResponseStyle.COHERENT.value,
                models.ResponseStyle.EXTRACTIVE.value,
            ],
            "ram_gb": ram_gb,
        },
    }


def serialize_chat_session(chat: models.ChatSession) -> dict[str, Any]:
    """Serialize a persisted ChatSession for the sidebar chat list."""
    return {
        "chat_id": chat.chat_id,
        "workspace_id": chat.workspace_id,
        "title": chat.title,
        "created_at": chat.created_at.isoformat(),
        "updated_at": chat.updated_at.isoformat(),
        "message_count": chat.message_count,
        "workspace_name": chat.workspace_name,
        "workspace_mode": chat.workspace_mode,
        "workspace_root_path": chat.workspace_root_path,
    }


def serialize_stored_chat_message(msg: models.StoredChatMessage) -> dict[str, Any]:
    """Serialize a persisted StoredChatMessage with parsed citations and retrieval debug."""
    try:
        citations = json.loads(msg.citations_json) if msg.citations_json else []
    except json.JSONDecodeError:
        citations = []
    try:
        retrieval_debug = (
            json.loads(msg.retrieval_debug_json) if msg.retrieval_debug_json else None
        )
    except json.JSONDecodeError:
        retrieval_debug = None
    try:
        coverage = json.loads(msg.coverage_json) if msg.coverage_json else None
    except json.JSONDecodeError:
        coverage = None
    return {
        "message_id": msg.message_id,
        "chat_id": msg.chat_id,
        "role": msg.role,
        "content": msg.content,
        "created_at": msg.created_at.isoformat(),
        "status_stage": msg.status_stage,
        "status_label": msg.status_label,
        "citations": citations,
        "retrieval_debug": retrieval_debug,
        "coverage": coverage,
        "trace_id": msg.trace_id,
        "reasoning_text": msg.reasoning_text,
    }
