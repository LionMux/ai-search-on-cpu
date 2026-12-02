"""Local loopback FastAPI + SSE server protected by a per-launch X-App-Token."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import json
import logging
import mimetypes
import queue
import secrets
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

import fastapi
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aisearch.application import facade as app_facade
from aisearch.application import lifecycle
from aisearch.core import citation_verifier
from aisearch.core import config as core_config
from aisearch.domain import models
from aisearch.ui import config as ui_config
from aisearch.ui import pdf_preview, serializers

_LOGGER = logging.getLogger(__name__)

FolderPickerCb = Callable[[], Path | None]
FilePickerCb = Callable[[], list[Path]]


class SelectWorkspaceRequest(BaseModel):
    """Request body for switching between GLOBAL and CUSTOM_FOLDER workspaces."""

    mode: str = Field(min_length=1)
    path: str | None = None
    workspace_id: str | None = None


class ToggleSourceRequest(BaseModel):
    """Request body for enabling or disabling a source document."""

    enabled: bool


class AskRequest(BaseModel):
    """Request body for streaming a RAG chat question."""

    question: str = Field(min_length=1)
    chat_id: str | None = None
    react_mode: bool = False
    enable_thinking: bool = False
    response_style: str | None = None
    temperature: float | None = Field(
        default=None,
        ge=core_config.MIN_TEMPERATURE,
        le=core_config.MAX_TEMPERATURE,
    )
    max_tokens: int | None = Field(
        default=None,
        ge=core_config.MIN_MAX_TOKENS,
        le=core_config.MAX_MAX_TOKENS,
    )
    reasoning_budget: int | None = Field(
        default=None,
        ge=core_config.MIN_REASONING_BUDGET,
        le=core_config.MAX_REASONING_BUDGET,
    )


class UpdateSettingsRequest(BaseModel):
    """Request body for updating persisted runtime and generation settings."""

    n_ctx: Literal[4096, 6144, 8192] | None = None
    max_tokens: int | None = Field(
        default=None,
        ge=core_config.MIN_MAX_TOKENS,
        le=core_config.MAX_MAX_TOKENS,
    )
    max_tokens_auto: bool = False
    reasoning_budget: int | None = Field(
        default=None,
        ge=core_config.MIN_REASONING_BUDGET,
        le=core_config.MAX_REASONING_BUDGET,
    )
    temperature: float | None = Field(
        default=None,
        ge=core_config.MIN_TEMPERATURE,
        le=core_config.MAX_TEMPERATURE,
    )
    response_style: Literal["coherent", "extractive", "strict"] | None = None


class CreateChatRequest(BaseModel):
    """Request body for creating a new chat thread."""

    title: str = "Новый чат"


class RenameChatRequest(BaseModel):
    """Request body for renaming an existing chat thread."""

    title: str = Field(min_length=1)


class InspectHFRequest(BaseModel):
    """Request body for inspecting GGUF quantizations in a Hugging Face repo."""

    url_or_repo: str = Field(min_length=1)
    role: str = "LLM"
    hf_token: str | None = None


class DownloadModelRequest(BaseModel):
    """Request body for downloading a preset or Hugging Face GGUF model."""

    url_or_repo: str = Field(min_length=1)
    filename: str | None = None
    quantization: str | None = None
    role: str = "LLM"
    hf_token: str | None = None


class SelectModelRequest(BaseModel):
    """Request body for selecting the active LLM or embedding model."""

    model_id: str = Field(min_length=1)
    role: str = Field(min_length=1)


class DownloadMmprojRequest(BaseModel):
    """Request body for downloading the multimodal projector (mmproj) for an LLM preset."""

    model_id: str = Field(min_length=1)
    hf_token: str | None = None


class _UIAppState:
    """Mutable session state scoped to one local desktop server instance."""

    def __init__(
        self,
        facade: app_facade.ApplicationFacade,
        app_token: str,
        server_cfg: ui_config.ServerConfig,
        messages_cfg: ui_config.UIMessagesConfig,
        folder_picker: FolderPickerCb | None = None,
        file_picker: FilePickerCb | None = None,
    ) -> None:
        self.facade = facade
        self.app_token = app_token
        self.server_cfg = server_cfg
        self.messages = messages_cfg
        self.folder_picker = folder_picker
        self.file_picker = file_picker
        self.lock = threading.Lock()
        ws = facade.init_global_workspace()
        self.active_workspace_id = ws.workspace_id
        self.index_cancel: models.CancelToken | None = None
        self.chat_cancel: models.CancelToken | None = None
        self.download_cancel: models.CancelToken | None = None


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _parse_role(raw_role: str) -> models.ModelRole:
    normalized = raw_role.strip().lower()
    if normalized in ("llm", "chat"):
        return models.ModelRole.LLM
    if normalized in ("embedding", "embed", "embedder"):
        return models.ModelRole.EMBEDDING
    if normalized == "ocr":
        return models.ModelRole.OCR
    raise fastapi.HTTPException(
        status_code=fastapi.status.HTTP_400_BAD_REQUEST,
        detail=f"Неподдерживаемая роль модели: {raw_role}",
    )


def _build_state_payload(state: _UIAppState) -> dict[str, Any]:
    with state.lock:
        ws_id = state.active_workspace_id
        indexing_active = state.index_cancel is not None

    ws = state.facade.get_workspace(ws_id) or state.facade.init_global_workspace()
    summary = state.facade.get_db_summary(ws.workspace_id)
    coverage = models.CoverageMetadata(
        indexed_count=summary.indexed_enabled_sources,
        total_enabled_count=summary.enabled_sources,
        is_complete=summary.is_complete,
    )
    llm_presets = {m.model_id: m for m in state.facade.list_llm_presets()}
    emb_presets = {e.model_id: e for e in state.facade.list_embedding_presets()}
    active_llm = llm_presets.get(ws.active_llm_model_id or "")
    active_emb = emb_presets.get(ws.active_embedding_model_id or "")

    custom_workspaces: list[dict[str, Any]] = []
    if hasattr(state.facade, "list_workspaces"):
        for item in state.facade.list_workspaces():
            if item.mode != models.WorkspaceMode.CUSTOM_FOLDER:
                continue
            item_sum = state.facade.get_db_summary(item.workspace_id)
            ws_dict = serializers.serialize_workspace(item)
            ws_dict["indexed_count"] = item_sum.indexed_enabled_sources
            ws_dict["total_sources"] = item_sum.total_sources
            custom_workspaces.append(ws_dict)

    max_workers = 4
    default_workers = 2
    hw_ram_mb = 0
    with contextlib.suppress(Exception):
        hw = state.facade.get_hardware_info()
        hw_ram_mb = hw.total_ram_mb
        max_workers = max(1, min(hw.physical_cores, 8))
        default_workers = (
            min(3, max_workers) if hw.total_ram_mb >= 24000 else min(2, max_workers)
        )

    settings_payload: dict[str, Any] | None = None
    if hasattr(state.facade, "get_runtime_settings"):
        with contextlib.suppress(Exception):
            settings_payload = serializers.serialize_settings(
                state.facade.get_runtime_settings(),
                hw_ram_mb,
            )

    chats_payload: list[dict[str, Any]] = []
    if hasattr(state.facade, "list_chats"):
        with contextlib.suppress(Exception):
            chats_payload = [
                serializers.serialize_chat_session(c)
                for c in state.facade.list_chats(None)
            ]

    return {
        "workspace": serializers.serialize_workspace(ws),
        "workspaces": custom_workspaces,
        "sources": [serializers.serialize_source(src) for src in summary.sources],
        "chats": chats_payload,
        "coverage": serializers.serialize_coverage(
            coverage,
            chat_unlocked=summary.chat_unlocked,
            messages=state.messages,
        ),
        "active_models": {
            "llm": (
                serializers.serialize_model_profile(active_llm, is_active=True)
                if active_llm is not None
                else None
            ),
            "embedding": (
                {
                    "model_id": active_emb.model_id,
                    "display_name": active_emb.display_name,
                    "is_calibrated": active_emb.is_calibrated,
                    "supports_vision": bool(
                        active_emb.model_profile is not None
                        and active_emb.backend == state.server_cfg.onnx_multimodal_backend
                        and serializers.is_model_profile_downloaded(active_emb.model_profile)
                    ),
                }
                if active_emb is not None
                else None
            ),
        },
        "indexing_active": indexing_active,
        "indexing_limits": {
            "max_workers": max_workers,
            "default_workers": default_workers,
        },
        **({"settings": settings_payload} if settings_payload is not None else {}),
    }


def _default_tk_file_picker() -> list[Path]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilenames(title="Выберите файлы для добавления")
        root.destroy()
        return [Path(p) for p in selected] if selected else []
    except Exception:
        return []


def _default_tk_folder_picker(title: str) -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title=title)
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        return None


def _verdict_stage(verdict: models.VerificationVerdict) -> str:
    if verdict == models.VerificationVerdict.VERIFIED:
        return "verified"
    if verdict == models.VerificationVerdict.PARTIAL_MISMATCH:
        return "partial_mismatch"
    return "unverified_retract"


async def _drain_thread_queue(
    event_queue: queue.Queue[tuple[str, dict[str, Any]] | None],
    heartbeat_seconds: float,
) -> AsyncIterator[str]:
    while True:
        try:
            item = await asyncio.to_thread(event_queue.get, True, heartbeat_seconds)
        except queue.Empty:
            yield _sse_event("ping", {})
            continue
        if item is None:
            break
        event_name, payload = item
        yield _sse_event(event_name, payload)


def _register_workspace_routes(
    app: fastapi.FastAPI,
    state: _UIAppState,
    auth_dep: Any,
) -> None:
    @app.get("/api/state", dependencies=[auth_dep])
    def get_state() -> dict[str, Any]:
        return _build_state_payload(state)

    @app.post("/api/workspace/select", dependencies=[auth_dep])
    def select_workspace(req: SelectWorkspaceRequest) -> dict[str, Any]:
        mode_norm = req.mode.strip().upper()
        if mode_norm == "GLOBAL":
            ws = state.facade.init_global_workspace()
        elif mode_norm == "WORKSPACE_ID":
            if not req.workspace_id:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                    detail="Не указан workspace_id.",
                )
            existing = state.facade.get_workspace(req.workspace_id)
            if existing is None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_404_NOT_FOUND,
                    detail=f"Папка '{req.workspace_id}' не найдена.",
                )
            ws = existing
        elif mode_norm == "CUSTOM_FOLDER":
            if not req.path:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                    detail="Не указан путь к папке рабочего пространства.",
                )
            try:
                ws = state.facade.open_custom_workspace(Path(req.path))
            except NotADirectoryError as exc:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
        else:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=f"Неизвестный режим рабочего пространства: {req.mode}",
            )

        with state.lock:
            state.active_workspace_id = ws.workspace_id
        state.facade.scan_sources(ws.workspace_id)
        return _build_state_payload(state)

    @app.post("/api/workspace/clear-index", dependencies=[auth_dep])
    def clear_workspace_index() -> dict[str, Any]:
        with state.lock:
            if state.index_cancel is not None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_409_CONFLICT,
                    detail="Сначала остановите текущую индексацию.",
                )
            ws_id = state.active_workspace_id
        dropped = state.facade.clear_workspace_index(ws_id)
        return {"dropped_count": dropped, "state": _build_state_payload(state)}

    @app.delete("/api/workspace/{workspace_id}", dependencies=[auth_dep])
    def delete_workspace(workspace_id: str) -> dict[str, Any]:
        with state.lock:
            if state.index_cancel is not None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_409_CONFLICT,
                    detail="Сначала остановите текущую индексацию.",
                )
        try:
            state.facade.delete_workspace(workspace_id)
        except ValueError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except KeyError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        with state.lock:
            if state.active_workspace_id == workspace_id:
                remaining = [
                    w
                    for w in state.facade.list_workspaces()
                    if w.mode == models.WorkspaceMode.CUSTOM_FOLDER
                ]
                state.active_workspace_id = (
                    remaining[0].workspace_id
                    if remaining
                    else core_config.DEFAULT_WORKSPACE_ID
                )
        return _build_state_payload(state)

    @app.post("/api/sources/upload", dependencies=[auth_dep])
    async def upload_source(
        request: fastapi.Request,
        x_file_name: str | None = fastapi.Header(default=None, alias="X-File-Name"),
    ) -> dict[str, Any]:
        if not x_file_name:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail="Отсутствует заголовок X-File-Name.",
            )
        filename = unquote(x_file_name)
        content = await request.body()
        with state.lock:
            ws_id = state.active_workspace_id
        try:
            state.facade.upload_files(ws_id, [(filename, content)])
        except ValueError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return _build_state_payload(state)

    @app.post("/api/sources/pick-files", dependencies=[auth_dep])
    def pick_files() -> dict[str, Any]:
        picker = state.file_picker
        chosen = picker() if picker is not None else _default_tk_file_picker()
        if not chosen:
            return {"cancelled": True, "added": 0, "state": _build_state_payload(state)}
        with state.lock:
            ws_id = state.active_workspace_id
        try:
            state.facade.add_local_files(ws_id, chosen)
        except ValueError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return {"cancelled": False, "added": len(chosen), "state": _build_state_payload(state)}

    @app.delete("/api/sources/{source_id}", dependencies=[auth_dep])
    def delete_source(source_id: str) -> dict[str, Any]:
        with state.lock:
            ws_id = state.active_workspace_id
        ws = state.facade.get_workspace(ws_id)
        delete_disk = ws is not None and ws.mode == models.WorkspaceMode.GLOBAL
        try:
            state.facade.delete_source(source_id, delete_disk_file=delete_disk)
        except KeyError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        return _build_state_payload(state)

    @app.post("/api/workspace/pick-folder", dependencies=[auth_dep])
    def pick_folder() -> dict[str, Any]:
        picker = state.folder_picker
        chosen = (
            picker()
            if picker is not None
            else _default_tk_folder_picker(state.messages.folder_dialog_title)
        )
        if chosen is None:
            return {"cancelled": True, "path": None}
        return {"cancelled": False, "path": str(chosen)}

    @app.post("/api/sources/{source_id}/toggle", dependencies=[auth_dep])
    def toggle_source(source_id: str, req: ToggleSourceRequest) -> dict[str, Any]:
        try:
            updated = state.facade.toggle_source(source_id, req.enabled)
        except KeyError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        summary = state.facade.get_db_summary(updated.workspace_id)
        cov = models.CoverageMetadata(
            indexed_count=summary.indexed_enabled_sources,
            total_enabled_count=summary.enabled_sources,
            is_complete=summary.is_complete,
        )
        return {
            "source": serializers.serialize_source(updated),
            "coverage": serializers.serialize_coverage(
                cov,
                chat_unlocked=summary.chat_unlocked,
                messages=state.messages,
            ),
        }

    @app.get("/api/chunks/{chunk_id}", dependencies=[auth_dep])
    def get_chunk(chunk_id: int) -> dict[str, Any]:
        chunk = state.facade.get_chunk_preview(chunk_id)
        if chunk is None:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=f"Фрагмент {chunk_id} не найден.",
            )
        payload = serializers.serialize_chunk(chunk)
        src = (
            state.facade.get_source(chunk.source_id)
            if hasattr(state.facade, "get_source")
            else None
        )
        if src is not None and src.extension.lower() == ".pdf" and src.file_path.is_file():
            with contextlib.suppress(Exception):
                meta = pdf_preview.get_pdf_metadata(src.file_path)
                payload["is_pdf"] = True
                payload["pdf_total_pages"] = meta["total_pages"]
                payload["pdf_pages"] = meta["pages"]
                highlights_by_page: dict[str, list[dict[str, float]]] = {}
                target_page = chunk.span.page_number or 1
                bbox_rect = (
                    pdf_preview.bbox_to_highlight_rect(chunk.span.bbox)
                    if chunk.span.bbox is not None
                    else None
                )
                if bbox_rect is not None:
                    highlights_by_page[str(target_page)] = [bbox_rect]
                else:
                    for pg in (target_page, target_page + 1):
                        if 1 <= pg <= meta["total_pages"]:
                            rects = pdf_preview.find_chunk_highlights(
                                src.file_path, pg, chunk.text
                            )
                            if rects:
                                highlights_by_page[str(pg)] = rects
                payload["highlights_by_page"] = highlights_by_page
        else:
            payload["is_pdf"] = False
        return payload

    @app.get("/api/chunks/{chunk_id}/crop", dependencies=[auth_dep])
    def get_chunk_crop(chunk_id: int) -> Response:
        chunk = state.facade.get_chunk_preview(chunk_id)
        if chunk is None or not chunk.span.media_path:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail="Визуальный кроп фрагмента не найден.",
            )
        crop_path = Path(chunk.span.media_path)
        if not crop_path.is_file():
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail="Файл визуального кропа не найден на диске.",
            )
        mime_type, _ = mimetypes.guess_type(crop_path.name)
        resolved_mime = (
            mime_type
            if (mime_type and mime_type.startswith("image/"))
            else state.server_cfg.default_crop_mime_type
        )
        return Response(
            content=crop_path.read_bytes(),
            media_type=resolved_mime,
            headers={"Cache-Control": state.server_cfg.crop_cache_control},
        )

    @app.get("/api/sources/{source_id}/pdf-page/{page_number}", dependencies=[auth_dep])
    def get_pdf_page(source_id: str, page_number: int, dpi: int = 144) -> Response:
        src = (
            state.facade.get_source(source_id)
            if hasattr(state.facade, "get_source")
            else None
        )
        if src is None or src.extension.lower() != ".pdf" or not src.file_path.is_file():
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail="PDF-источник не найден.",
            )
        try:
            png_bytes = pdf_preview.render_pdf_page_png(src.file_path, page_number, dpi=dpi)
        except IndexError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=300"},
        )


def _register_streaming_routes(
    app: fastapi.FastAPI,
    state: _UIAppState,
    auth_dep: Any,
) -> None:
    @app.post("/api/sources/index", dependencies=[auth_dep])
    async def index_sources(request: fastapi.Request) -> StreamingResponse:
        requested_workers: int | None = None
        raw_body = await request.body()
        if raw_body:
            with contextlib.suppress(Exception):
                body_json = json.loads(raw_body.decode("utf-8"))
                if isinstance(body_json, dict) and body_json.get("workers") is not None:
                    requested_workers = max(1, int(body_json["workers"]))

        with state.lock:
            if state.index_cancel is not None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_409_CONFLICT,
                    detail="Индексация уже выполняется.",
                )
            cancel = models.CancelToken()
            state.index_cancel = cancel
            ws_id = state.active_workspace_id

        event_q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _worker() -> None:
            try:
                event_q.put(("scan_started", {"workspace_id": ws_id}))

                def _on_progress(ev: models.IndexingProgressEvent) -> None:
                    payload = serializers.serialize_indexing_event(ev)
                    if ev.total_pages > 0 and ev.stage in ("ocr", "ocr_page", "ocr_running"):
                        event_q.put(("page_ocr_progress", payload))
                    else:
                        event_q.put(("file_progress", payload))
                    if ev.status in (models.SourceStatus.INDEXED, models.SourceStatus.FAILED):
                        event_q.put(
                            (
                                "file_done",
                                {
                                    "source_id": ev.source_id,
                                    "status": ev.status.value,
                                    "percent": 100.0
                                    if ev.status == models.SourceStatus.INDEXED
                                    else 0.0,
                                    "error_message": ev.message
                                    if ev.status == models.SourceStatus.FAILED
                                    else None,
                                },
                            )
                        )
                    if ev.total_count > 0:
                        cov = models.CoverageMetadata(
                            indexed_count=ev.indexed_count,
                            total_enabled_count=ev.total_count,
                            is_complete=ev.indexed_count >= ev.total_count,
                        )
                        event_q.put(
                            (
                                "coverage_update",
                                serializers.serialize_coverage(
                                    cov,
                                    chat_unlocked=ev.indexed_count > 0,
                                    messages=state.messages,
                                ),
                            )
                        )

                idx_kwargs: dict[str, Any] = {
                    "on_progress": _on_progress,
                    "cancel": cancel,
                    "rescan": True,
                }
                sig = inspect.signature(state.facade.index_workspace)
                if "max_workers" in sig.parameters and requested_workers is not None:
                    idx_kwargs["max_workers"] = requested_workers

                summary = state.facade.index_workspace(ws_id, **idx_kwargs)
                cov = models.CoverageMetadata(
                    indexed_count=summary.indexed_enabled_sources,
                    total_enabled_count=summary.enabled_sources,
                    is_complete=summary.is_complete,
                )
                event_q.put(
                    (
                        "coverage_update",
                        serializers.serialize_coverage(
                            cov,
                            chat_unlocked=summary.chat_unlocked,
                            messages=state.messages,
                        ),
                    )
                )
                event_q.put(("index_complete", {"workspace_id": ws_id}))
            except Exception as exc:
                event_q.put(("error", {"message": str(exc)}))
            finally:
                with state.lock:
                    state.index_cancel = None
                event_q.put(None)

        threading.Thread(target=_worker, daemon=True).start()
        return StreamingResponse(
            _drain_thread_queue(event_q, state.server_cfg.sse_heartbeat_seconds),
            media_type="text/event-stream",
        )

    @app.post("/api/sources/index/cancel", dependencies=[auth_dep])
    def cancel_index() -> dict[str, bool]:
        with state.lock:
            if state.index_cancel is not None:
                state.index_cancel.cancel()
                mgr = getattr(state.facade, "lifecycle_manager", None)
                if mgr is not None and hasattr(mgr, "cancel_ocr_pool"):
                    with contextlib.suppress(Exception):
                        mgr.cancel_ocr_pool()
                return {"cancelled": True}
        return {"cancelled": False}

    @app.get("/api/chats", dependencies=[auth_dep])
    def list_chats() -> dict[str, Any]:
        chats = (
            [serializers.serialize_chat_session(c) for c in state.facade.list_chats(None)]
            if hasattr(state.facade, "list_chats")
            else []
        )
        return {"chats": chats}

    @app.post("/api/chats", dependencies=[auth_dep])
    def create_chat(req: CreateChatRequest) -> dict[str, Any]:
        with state.lock:
            ws_id = state.active_workspace_id
        chat = state.facade.create_chat(ws_id, req.title)
        return {"chat": serializers.serialize_chat_session(chat)}

    @app.get("/api/chats/{chat_id}", dependencies=[auth_dep])
    def get_chat(chat_id: str) -> dict[str, Any]:
        chat = state.facade.get_chat(chat_id)
        if chat is None:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=f"Чат '{chat_id}' не найден.",
            )
        switched = False
        with state.lock:
            if (
                state.active_workspace_id != chat.workspace_id
                and state.facade.get_workspace(chat.workspace_id) is not None
            ):
                state.active_workspace_id = chat.workspace_id
                switched = True
        messages = state.facade.list_chat_messages(chat_id)
        return {
            "chat": serializers.serialize_chat_session(chat),
            "messages": [serializers.serialize_stored_chat_message(m) for m in messages],
            "state": _build_state_payload(state) if switched else None,
        }

    @app.patch("/api/chats/{chat_id}", dependencies=[auth_dep])
    def rename_chat(chat_id: str, req: RenameChatRequest) -> dict[str, Any]:
        try:
            state.facade.rename_chat(chat_id, req.title)
        except KeyError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        chat = state.facade.get_chat(chat_id)
        return {"chat": serializers.serialize_chat_session(chat) if chat else None}

    @app.delete("/api/chats/{chat_id}", dependencies=[auth_dep])
    def delete_chat(chat_id: str) -> dict[str, Any]:
        try:
            state.facade.delete_chat(chat_id)
        except KeyError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        chats = [serializers.serialize_chat_session(c) for c in state.facade.list_chats(None)]
        return {"deleted": True, "chats": chats}

    @app.post("/api/chat/ask", dependencies=[auth_dep])
    async def chat_ask(req: AskRequest) -> StreamingResponse:
        requested_style: models.ResponseStyle | None = None
        if req.response_style is not None:
            try:
                requested_style = models.ResponseStyle.normalize(req.response_style)
            except ValueError as exc:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc

        with state.lock:
            if state.chat_cancel is not None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_409_CONFLICT,
                    detail="Другой запрос в чат ещё выполняется.",
                )
            cancel = models.CancelToken()
            state.chat_cancel = cancel
            ws_id = state.active_workspace_id

        active_chat_id: str | None = None
        active_chat_title: str | None = None
        prior_history: list[models.ChatMessage] = []
        if hasattr(state.facade, "create_chat") and hasattr(state.facade, "append_chat_message"):
            with contextlib.suppress(Exception):
                existing = state.facade.get_chat(req.chat_id) if req.chat_id else None
                if existing is not None:
                    active_chat_id = existing.chat_id
                    active_chat_title = existing.title
                    for prev_msg in state.facade.list_chat_messages(existing.chat_id)[-6:]:
                        prior_history.append(
                            models.ChatMessage(role=prev_msg.role, content=prev_msg.content)
                        )
                    if existing.message_count == 0 and existing.title == "Новый чат":
                        auto_title = req.question.strip().splitlines()[0][:64]
                        state.facade.rename_chat(existing.chat_id, auto_title)
                        active_chat_title = auto_title
                else:
                    auto_title = req.question.strip().splitlines()[0][:64] or "Новый чат"
                    created = state.facade.create_chat(ws_id, auto_title)
                    active_chat_id = created.chat_id
                    active_chat_title = created.title
                if active_chat_id is not None:
                    state.facade.append_chat_message(
                        chat_id=active_chat_id,
                        role="user",
                        content=req.question,
                    )

        event_q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _persist_assistant(
            content: str,
            stage: str,
            label: str,
            cites: list[dict[str, Any]],
            debug_payload: dict[str, Any] | None,
            cov_payload: dict[str, Any] | None,
            trace_id: str | None,
            reasoning_text: str = "",
        ) -> None:
            if active_chat_id is None:
                return
            with contextlib.suppress(Exception):
                state.facade.append_chat_message(
                    chat_id=active_chat_id,
                    role="assistant",
                    content=content,
                    status_stage=stage,
                    status_label=label,
                    citations_json=json.dumps(cites, ensure_ascii=False),
                    retrieval_debug_json=(
                        json.dumps(debug_payload, ensure_ascii=False)
                        if debug_payload is not None
                        else None
                    ),
                    coverage_json=(
                        json.dumps(cov_payload, ensure_ascii=False)
                        if cov_payload is not None
                        else None
                    ),
                    trace_id=trace_id,
                    reasoning_text=reasoning_text,
                )

        def _worker() -> None:
            try:
                if active_chat_id is not None:
                    event_q.put(
                        ("chat_meta", {"chat_id": active_chat_id, "title": active_chat_title})
                    )
                event_q.put(
                    ("status", {"stage": "searching", "label": state.messages.status_searching})
                )
                ask_kwargs: dict[str, Any] = {"cancel": cancel}
                sig_params = inspect.signature(state.facade.stream_ask).parameters
                if "history" in sig_params:
                    ask_kwargs["history"] = prior_history
                if "react_mode" in sig_params:
                    ask_kwargs["react_mode"] = req.react_mode
                if "enable_thinking" in sig_params:
                    ask_kwargs["enable_thinking"] = req.enable_thinking
                has_overrides = any(
                    val is not None
                    for val in (
                        requested_style,
                        req.temperature,
                        req.max_tokens,
                        req.reasoning_budget,
                    )
                )
                has_saved = hasattr(state.facade, "get_runtime_settings")
                if "gen_cfg" in sig_params and (has_overrides or has_saved):
                    saved_settings = (
                        state.facade.get_runtime_settings()
                        if has_saved
                        else models.RuntimeSettings()
                    )
                    eff_style = (
                        requested_style
                        if requested_style is not None
                        else saved_settings.response_style
                    )
                    eff_temp = (
                        req.temperature
                        if req.temperature is not None
                        else saved_settings.temperature
                    )
                    eff_max = (
                        req.max_tokens
                        if req.max_tokens is not None
                        else saved_settings.max_tokens
                    )
                    eff_budget = (
                        req.reasoning_budget
                        if req.reasoning_budget is not None
                        else saved_settings.reasoning_budget
                    )
                    ask_kwargs["gen_cfg"] = models.GenerationConfig(
                        temperature=eff_temp,
                        max_tokens=eff_max or 1024,
                        max_tokens_override=eff_max,
                        suppress_thinking=not req.enable_thinking,
                        reasoning_budget=eff_budget,
                        response_style=eff_style,
                    )
                for ev in state.facade.stream_ask(ws_id, req.question, **ask_kwargs):
                    debug_payload = serializers.serialize_retrieval_debug(ev.retrieval_debug)
                    if ev.event_type == "status":
                        event_q.put(
                            (
                                "status",
                                {
                                    "stage": "generating",
                                    "label": ev.status_label or state.messages.status_generating,
                                    "retrieval_debug": debug_payload,
                                },
                            )
                        )
                    elif ev.event_type == "thinking":
                        event_q.put(("thinking", {"delta": ev.reasoning_text}))
                    elif ev.event_type == "token":
                        event_q.put(("token", {"delta": ev.text}))
                    elif ev.event_type == "abstain":
                        cov_payload = (
                            serializers.serialize_coverage(
                                ev.coverage,
                                chat_unlocked=ev.coverage.indexed_count > 0,
                                messages=state.messages,
                            )
                            if ev.coverage is not None
                            else None
                        )
                        cites = [
                            serializers.serialize_candidate_citation(c) for c in ev.candidates
                        ]
                        label = ev.status_label or state.messages.status_abstained
                        event_q.put(("status", {"stage": "abstained", "label": label}))
                        event_q.put(
                            (
                                "citations",
                                {
                                    "chat_id": active_chat_id,
                                    "answer_text": ev.text,
                                    "replace_text": True,
                                    "citations": cites,
                                    "coverage": cov_payload,
                                    "trace_id": ev.trace_id,
                                    "abstention_reason": ev.status_label,
                                    "retrieval_debug": debug_payload,
                                },
                            )
                        )
                        _persist_assistant(
                            ev.text,
                            "abstained",
                            label,
                            cites,
                            debug_payload,
                            cov_payload,
                            ev.trace_id,
                        )
                    elif ev.event_type == "extractive":
                        cov_payload = (
                            serializers.serialize_coverage(
                                ev.coverage,
                                chat_unlocked=True,
                                messages=state.messages,
                            )
                            if ev.coverage is not None
                            else None
                        )
                        cites = [
                            serializers.serialize_candidate_citation(c) for c in ev.candidates
                        ]
                        label = ev.status_label or state.messages.status_extractive_fallback
                        event_q.put(("status", {"stage": "extractive_fallback", "label": label}))
                        event_q.put(
                            (
                                "citations",
                                {
                                    "chat_id": active_chat_id,
                                    "answer_text": ev.text,
                                    "replace_text": True,
                                    "citations": cites,
                                    "coverage": cov_payload,
                                    "trace_id": ev.trace_id,
                                    "retrieval_debug": debug_payload,
                                },
                            )
                        )
                        _persist_assistant(
                            ev.text,
                            "extractive_fallback",
                            label,
                            cites,
                            debug_payload,
                            cov_payload,
                            ev.trace_id,
                        )
                    elif ev.event_type == "verification":
                        verdict = (
                            ev.verification.verdict
                            if ev.verification is not None
                            else models.VerificationVerdict.VERIFIED
                        )
                        verified_ids = (
                            set(ev.verification.cited_chunk_ids)
                            if ev.verification is not None
                            else None
                        )
                        cov_payload = (
                            serializers.serialize_coverage(
                                ev.coverage,
                                chat_unlocked=True,
                                messages=state.messages,
                            )
                            if ev.coverage is not None
                            else None
                        )
                        remapped_text, ordered_cited = citation_verifier.renumber_citations(
                            ev.text,
                            ev.candidates,
                        )
                        cites = [
                            serializers.serialize_candidate_citation(
                                cand,
                                verified_ids,
                                citation_number=num,
                            )
                            for num, cand in ordered_cited
                        ]
                        stage = _verdict_stage(verdict)
                        label = ev.status_label or verdict.value
                        event_q.put(("status", {"stage": stage, "label": label}))
                        event_q.put(
                            (
                                "citations",
                                {
                                    "chat_id": active_chat_id,
                                    "answer_text": remapped_text,
                                    "replace_text": True,
                                    "verdict": verdict.value,
                                    "citations": cites,
                                    "coverage": cov_payload,
                                    "trace_id": ev.trace_id,
                                    "retrieval_debug": debug_payload,
                                    "reasoning_text": ev.reasoning_text,
                                },
                            )
                        )
                        _persist_assistant(
                            remapped_text,
                            stage,
                            label,
                            cites,
                            debug_payload,
                            cov_payload,
                            ev.trace_id,
                            reasoning_text=ev.reasoning_text,
                        )
                event_q.put(("done", {"chat_id": active_chat_id}))
            except Exception as exc:
                event_q.put(("error", {"message": str(exc)}))
            finally:
                with state.lock:
                    state.chat_cancel = None
                event_q.put(None)

        threading.Thread(target=_worker, daemon=True).start()
        return StreamingResponse(
            _drain_thread_queue(event_q, state.server_cfg.sse_heartbeat_seconds),
            media_type="text/event-stream",
        )

    @app.post("/api/chat/cancel", dependencies=[auth_dep])
    def cancel_chat() -> dict[str, bool]:
        with state.lock:
            if state.chat_cancel is not None:
                state.chat_cancel.cancel()
                return {"cancelled": True}
        return {"cancelled": False}


def _register_db_and_model_routes(
    app: fastapi.FastAPI,
    state: _UIAppState,
    auth_dep: Any,
) -> None:
    @app.get("/api/db/summary", dependencies=[auth_dep])
    def db_summary() -> dict[str, Any]:
        with state.lock:
            ws_id = state.active_workspace_id
        summary = state.facade.get_db_summary(ws_id)
        traces = state.facade.list_recent_traces(limit=1)
        latest = traces[0] if traces else None
        return serializers.serialize_db_summary(summary, latest_trace=latest)

    @app.post("/api/db/prune", dependencies=[auth_dep])
    def db_prune() -> dict[str, Any]:
        with state.lock:
            ws_id = state.active_workspace_id
        inactive_ids: list[str] = []
        if hasattr(state.facade, "list_vector_indexes"):
            inactive_ids = [
                idx.index_id
                for idx in state.facade.list_vector_indexes(ws_id)
                if not idx.is_active
            ]
        dropped_count = state.facade.prune_inactive_indexes(ws_id)
        dropped_list = (
            inactive_ids
            if len(inactive_ids) == dropped_count
            else [f"index_{i + 1}" for i in range(dropped_count)]
        )
        return {
            "dropped_count": dropped_count,
            "dropped_indexes": dropped_list,
        }

    @app.get("/api/models", dependencies=[auth_dep])
    def list_models() -> dict[str, Any]:
        with state.lock:
            ws_id = state.active_workspace_id
        ws = state.facade.get_workspace(ws_id) or state.facade.init_global_workspace()
        hw = state.facade.get_hardware_info()

        items: list[dict[str, Any]] = []
        for llm_prof in state.facade.list_llm_presets():
            compat = state.facade.check_model_compatibility(llm_prof, models.ModelRole.LLM)
            items.append(
                serializers.serialize_model_profile(
                    llm_prof,
                    compat=compat,
                    is_active=(llm_prof.model_id == ws.active_llm_model_id),
                    is_calibrated=True,
                )
            )
        for emb_prof in state.facade.list_embedding_presets():
            if emb_prof.model_profile is None:
                continue
            compat = state.facade.check_model_compatibility(
                emb_prof.model_profile,
                models.ModelRole.EMBEDDING,
            )
            items.append(
                serializers.serialize_model_profile(
                    emb_prof.model_profile,
                    compat=compat,
                    is_active=(emb_prof.model_id == ws.active_embedding_model_id),
                    is_calibrated=emb_prof.is_calibrated,
                )
            )
        return {
            "hardware": serializers.serialize_hardware(hw),
            "models": items,
        }

    @app.post("/api/models/inspect-hf", dependencies=[auth_dep])
    def inspect_hf(req: InspectHFRequest) -> dict[str, Any]:
        role = _parse_role(req.role)
        try:
            files = state.facade.inspect_hf_repo(req.url_or_repo, hf_token=req.hf_token)
        except Exception as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        hw = state.facade.get_hardware_info()
        serialized = []
        for repo_file in files:
            est_disk_mb = max(1, int(repo_file.size_bytes / (1024 * 1024)))
            est_ram_mb = int(est_disk_mb * 1.25)
            probe_profile = models.ModelProfile(
                model_id=repo_file.filename,
                display_name=repo_file.filename,
                role=role,
                repo_id=req.url_or_repo,
                filename=repo_file.filename,
                quantization=repo_file.quantization,
                estimated_ram_mb=est_ram_mb,
                estimated_disk_mb=est_disk_mb,
            )
            compat = state.facade.check_model_compatibility(probe_profile, role)
            serialized.append(serializers.serialize_hf_file(repo_file, compat=compat))

        summary = (
            f"Доступный бюджет ОЗУ: {hw.effective_ram_budget_mb} МБ · "
            f"AVX2 (llama-server): {'Да' if hw.llama_avx2_compatible else 'Нет'}"
        )
        return {"quantizations": serialized, "compatibility_summary": summary}

    @app.post("/api/models/download", dependencies=[auth_dep])
    async def download_model(req: DownloadModelRequest) -> StreamingResponse:
        role = _parse_role(req.role)
        with state.lock:
            if state.download_cancel is not None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_409_CONFLICT,
                    detail="Другая загрузка модели уже выполняется.",
                )
            cancel = models.CancelToken()
            state.download_cancel = cancel

        event_q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _worker() -> None:
            try:
                preset_ids = {m.model_id for m in state.facade.list_llm_presets()} | {
                    e.model_id for e in state.facade.list_embedding_presets()
                }
                is_preset_id = req.url_or_repo in preset_ids
                resolved_filename = req.filename
                if not is_preset_id and not resolved_filename and req.quantization:
                    with contextlib.suppress(Exception):
                        candidates = state.facade.inspect_hf_repo(
                            req.url_or_repo,
                            hf_token=req.hf_token,
                        )
                        for item in candidates:
                            if req.quantization.lower() in (
                                item.quantization.lower(),
                                item.filename.lower(),
                            ):
                                resolved_filename = item.filename
                                break

                def _on_progress(prog: models.DownloadProgress) -> None:
                    event_q.put(("progress", serializers.serialize_download_progress(prog)))

                profile = state.facade.download_hf_model(
                    url_or_repo_or_preset=req.url_or_repo,
                    filename=resolved_filename,
                    role=role,
                    on_progress=_on_progress,
                    cancel=cancel,
                    hf_token=req.hf_token,
                )
                with state.lock:
                    ws_id = state.active_workspace_id
                if role == models.ModelRole.LLM:
                    state.facade.select_llm_model(ws_id, profile.model_id)
                elif role == models.ModelRole.EMBEDDING:
                    state.facade.select_embedding_model(ws_id, profile.model_id)

                event_q.put(
                    (
                        "done",
                        {
                            "model": serializers.serialize_model_profile(
                                profile,
                                is_active=True,
                            )
                        },
                    )
                )
            except Exception as exc:
                event_q.put(("error", {"message": str(exc)}))
            finally:
                with state.lock:
                    state.download_cancel = None
                event_q.put(None)

        threading.Thread(target=_worker, daemon=True).start()
        return StreamingResponse(
            _drain_thread_queue(event_q, state.server_cfg.sse_heartbeat_seconds),
            media_type="text/event-stream",
        )

    @app.post("/api/models/download/cancel", dependencies=[auth_dep])
    def cancel_download() -> dict[str, bool]:
        with state.lock:
            if state.download_cancel is not None:
                state.download_cancel.cancel()
                return {"cancelled": True}
        return {"cancelled": False}

    @app.post("/api/models/download-mmproj", dependencies=[auth_dep])
    async def download_mmproj(req: DownloadMmprojRequest) -> StreamingResponse:
        with state.lock:
            if state.download_cancel is not None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_409_CONFLICT,
                    detail="Другая загрузка модели уже выполняется.",
                )
            cancel = models.CancelToken()
            state.download_cancel = cancel

        event_q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _worker() -> None:
            try:
                def _on_progress(prog: models.DownloadProgress) -> None:
                    event_q.put(("progress", serializers.serialize_download_progress(prog)))

                mmproj_path = state.facade.download_mmproj(
                    model_id=req.model_id,
                    on_progress=_on_progress,
                    cancel=cancel,
                    hf_token=req.hf_token,
                )
                event_q.put(
                    (
                        "done",
                        {
                            "model_id": req.model_id,
                            "mmproj_path": str(mmproj_path),
                        },
                    )
                )
            except Exception as exc:
                event_q.put(("error", {"message": str(exc)}))
            finally:
                with state.lock:
                    state.download_cancel = None
                event_q.put(None)

        threading.Thread(target=_worker, daemon=True).start()
        return StreamingResponse(
            _drain_thread_queue(event_q, state.server_cfg.sse_heartbeat_seconds),
            media_type="text/event-stream",
        )

    @app.post("/api/models/select", dependencies=[auth_dep])
    def select_model(req: SelectModelRequest) -> dict[str, Any]:
        role = _parse_role(req.role)
        with state.lock:
            ws_id = state.active_workspace_id
        try:
            if role == models.ModelRole.LLM:
                ws = state.facade.select_llm_model(ws_id, req.model_id)
                return {
                    "workspace": serializers.serialize_workspace(ws),
                    "warning": None,
                }
            if role == models.ModelRole.EMBEDDING:
                ws, warning = state.facade.select_embedding_model(ws_id, req.model_id)
                return {
                    "workspace": serializers.serialize_workspace(ws),
                    "warning": warning,
                }
        except KeyError as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except (ValueError, lifecycle.InsufficientRAMError) as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        raise fastapi.HTTPException(
            status_code=fastapi.status.HTTP_400_BAD_REQUEST,
            detail=f"Выбор модели для роли {role.value} не поддерживается.",
        )


def _probe_hw_ram_mb(state: _UIAppState) -> int:
    with contextlib.suppress(Exception):
        return int(state.facade.get_hardware_info().total_ram_mb)
    return 0


def _register_settings_routes(
    app: fastapi.FastAPI,
    state: _UIAppState,
    auth_dep: Any,
) -> None:
    @app.get("/api/settings", dependencies=[auth_dep])
    def get_settings() -> dict[str, Any]:
        hw_ram_mb = _probe_hw_ram_mb(state)
        settings = (
            state.facade.get_runtime_settings()
            if hasattr(state.facade, "get_runtime_settings")
            else models.RuntimeSettings()
        )
        low_ram_warning = 0 < hw_ram_mb <= state.server_cfg.low_ram_warning_threshold_mb
        return {
            "settings": serializers.serialize_settings(settings, hw_ram_mb),
            "hw_ram_mb": hw_ram_mb,
            "low_ram_warning": low_ram_warning,
            "ram_warning_text": state.messages.settings_ram_warning_16gb,
        }

    @app.post("/api/settings", dependencies=[auth_dep])
    async def update_settings(req: UpdateSettingsRequest) -> dict[str, Any]:
        with state.lock:
            if state.chat_cancel is not None:
                raise fastapi.HTTPException(
                    status_code=fastapi.status.HTTP_409_CONFLICT,
                    detail=state.messages.settings_conflict_chat_active,
                )

        if not hasattr(state.facade, "update_runtime_settings"):
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_501_NOT_IMPLEMENTED,
                detail="Текущий бэкенд не поддерживает сохранение настроек.",
            )

        update_kwargs: dict[str, Any] = {}
        if req.n_ctx is not None:
            update_kwargs["n_ctx"] = req.n_ctx
        if req.max_tokens_auto:
            update_kwargs["max_tokens"] = None
        elif req.max_tokens is not None:
            update_kwargs["max_tokens"] = req.max_tokens
        if req.reasoning_budget is not None:
            update_kwargs["reasoning_budget"] = req.reasoning_budget
        if req.temperature is not None:
            update_kwargs["temperature"] = req.temperature
        if req.response_style is not None:
            update_kwargs["response_style"] = req.response_style

        try:
            updated, restarted = await asyncio.to_thread(
                lambda: state.facade.update_runtime_settings(**update_kwargs)
            )
        except (ValueError, lifecycle.InsufficientRAMError) as exc:
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        hw_ram_mb = _probe_hw_ram_mb(state)
        return {
            "settings": serializers.serialize_settings(updated, hw_ram_mb),
            "restarted_llm": restarted,
            "message": (
                state.messages.settings_saved_restarted
                if restarted
                else state.messages.settings_saved
            ),
        }


def create_app(
    facade: app_facade.ApplicationFacade,
    app_token: str | None = None,
    server_cfg: ui_config.ServerConfig = ui_config.DEFAULT_SERVER_CONFIG,
    messages_cfg: ui_config.UIMessagesConfig = ui_config.DEFAULT_UI_MESSAGES,
    folder_picker: FolderPickerCb | None = None,
    file_picker: FilePickerCb | None = None,
) -> fastapi.FastAPI:
    """Create the local FastAPI application protected by X-App-Token."""
    resolved_token = app_token or secrets.token_urlsafe(server_cfg.token_num_bytes)
    state = _UIAppState(
        facade=facade,
        app_token=resolved_token,
        server_cfg=server_cfg,
        messages_cfg=messages_cfg,
        folder_picker=folder_picker,
        file_picker=file_picker,
    )

    app = fastapi.FastAPI(title="AI Search on CPU Local API", docs_url=None, redoc_url=None)
    app.state.ui_state = state
    app.state.app_token = resolved_token

    @app.middleware("http")
    async def _log_request_timing(
        request: fastapi.Request,
        call_next: Callable[[fastapi.Request], Awaitable[Response]],
    ) -> Response:
        path = request.url.path
        if not path.startswith("/api/") or path in server_cfg.timing_skip_paths:
            return await call_next(request)
        started_at = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            _LOGGER.warning("HTTP %s %s failed after %.1f ms", request.method, path, elapsed_ms)
            raise
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if response.status_code >= 500 or elapsed_ms >= server_cfg.slow_request_warn_ms:
            _LOGGER.warning(
                "HTTP %s %s -> %d in %.1f ms",
                request.method,
                path,
                response.status_code,
                elapsed_ms,
            )
        else:
            _LOGGER.info(
                "HTTP %s %s -> %d in %.1f ms",
                request.method,
                path,
                response.status_code,
                elapsed_ms,
            )
        return response

    def _require_token(
        x_app_token: str | None = fastapi.Header(default=None, alias=server_cfg.token_header),
    ) -> None:
        if x_app_token is None or not hmac.compare_digest(x_app_token, state.app_token):
            raise fastapi.HTTPException(
                status_code=fastapi.status.HTTP_403_FORBIDDEN,
                detail=messages_cfg.auth_error_detail,
            )

    auth_dep = fastapi.Depends(_require_token)

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_path = server_cfg.static_dir / server_cfg.index_filename
        html = index_path.read_text(encoding="utf-8").replace("__APP_TOKEN__", state.app_token)
        return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})

    @app.get("/api/health", dependencies=[auth_dep])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    _register_workspace_routes(app, state, auth_dep)
    _register_streaming_routes(app, state, auth_dep)
    _register_db_and_model_routes(app, state, auth_dep)
    _register_settings_routes(app, state, auth_dep)

    if server_cfg.static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(server_cfg.static_dir)), name="static")

    return app
