"""Tests for FastAPI UI server: X-App-Token auth, endpoints, and SSE streaming payloads."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from aisearch.domain import models
from aisearch.ui import server as ui_server


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


class _StubFacade:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.ws = models.Workspace(
            workspace_id="global",
            name="Global Knowledge Base",
            mode=models.WorkspaceMode.GLOBAL,
            root_path=tmp_path / "global_docs",
            db_path=tmp_path / "workspace.db",
            created_at=datetime.now(),
            active_embedding_model_id="embeddinggemma-2-q8_0",
            active_llm_model_id="gemma-4-e4b-q4_k_m",
        )
        self.source = models.SourceDocument(
            source_id="src-1",
            workspace_id="global",
            file_path=tmp_path / "doc.pdf",
            relative_path="doc.pdf",
            file_name="doc.pdf",
            extension=".pdf",
            size_bytes=1234,
            mtime_ns=1,
            file_sha256="a" * 64,
            enabled=True,
            status=models.SourceStatus.INDEXED,
            total_pages=2,
        )
        self.chunk = models.SourceChunk(
            chunk_id=42,
            source_id="src-1",
            workspace_id="global",
            chunk_index=0,
            text="Бюджет проекта равен 10 млн руб.",
            span=models.EvidenceSpan(page_number=2, char_start=0, char_end=31),
            chunking_version="v1",
            source_name="doc.pdf",
            relative_path="doc.pdf",
        )
        self.llm_profile = models.ModelProfile(
            model_id="gemma-4-e4b-q4_k_m",
            display_name="Gemma 4 E4B",
            role=models.ModelRole.LLM,
            repo_id="unsloth/gemma-4-E4B-it-GGUF",
            filename="gemma-4-E4B-it-Q4_K_M.gguf",
            quantization="Q4_K_M",
            estimated_ram_mb=5400,
            estimated_disk_mb=4800,
            is_preset=True,
        )
        self.emb_profile = models.EmbeddingProfile(
            model_id="embeddinggemma-2-q8_0",
            display_name="EmbeddingGemma 2",
            dimension=768,
            max_tokens=8192,
            is_calibrated=True,
            model_profile=models.ModelProfile(
                model_id="embeddinggemma-2-q8_0",
                display_name="EmbeddingGemma 2",
                role=models.ModelRole.EMBEDDING,
                repo_id="unsloth/embeddinggemma-2-GGUF",
                filename="embeddinggemma-2-Q8_0.gguf",
                quantization="Q8_0",
                estimated_ram_mb=420,
                estimated_disk_mb=320,
                is_preset=True,
            ),
        )
        self.ask_mode = "verified"

    def init_global_workspace(self) -> models.Workspace:
        return self.ws

    def get_workspace(self, workspace_id: str) -> models.Workspace | None:
        return self.ws if workspace_id == self.ws.workspace_id else None

    def open_custom_workspace(self, folder_path: Path, name: str | None = None) -> models.Workspace:
        if not folder_path.is_dir():
            raise NotADirectoryError(str(folder_path))
        self.ws = models.Workspace(
            workspace_id="ws-custom",
            name=name or folder_path.name,
            mode=models.WorkspaceMode.CUSTOM_FOLDER,
            root_path=folder_path,
            db_path=self.root / "workspace.db",
            created_at=datetime.now(),
            active_embedding_model_id=self.ws.active_embedding_model_id,
            active_llm_model_id=self.ws.active_llm_model_id,
        )
        return self.ws

    def scan_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        return [self.source]

    def toggle_source(self, source_id: str, enabled: bool) -> models.SourceDocument:
        if source_id != self.source.source_id:
            raise KeyError(source_id)
        self.source = models.SourceDocument(
            source_id=self.source.source_id,
            workspace_id=self.source.workspace_id,
            file_path=self.source.file_path,
            relative_path=self.source.relative_path,
            file_name=self.source.file_name,
            extension=self.source.extension,
            size_bytes=self.source.size_bytes,
            mtime_ns=self.source.mtime_ns,
            file_sha256=self.source.file_sha256,
            enabled=enabled,
            status=self.source.status,
            total_pages=self.source.total_pages,
        )
        return self.source

    def get_chunk_preview(self, chunk_id: int) -> models.SourceChunk | None:
        return self.chunk if chunk_id == 42 else None

    def index_workspace(
        self,
        workspace_id: str,
        on_progress: Any = None,
        cancel: models.CancelToken | None = None,
        rescan: bool = True,
    ) -> models.DatabaseCoverageSummary:
        if on_progress is not None:
            on_progress(
                models.IndexingProgressEvent(
                    workspace_id=workspace_id,
                    source_id="src-1",
                    file_name="doc.pdf",
                    stage="ocr",
                    current_page=1,
                    total_pages=2,
                    indexed_count=0,
                    total_count=1,
                    status=models.SourceStatus.OCR_RUNNING,
                )
            )
            on_progress(
                models.IndexingProgressEvent(
                    workspace_id=workspace_id,
                    source_id="src-1",
                    file_name="doc.pdf",
                    stage="embedding",
                    current_page=0,
                    total_pages=0,
                    indexed_count=0,
                    total_count=1,
                    status=models.SourceStatus.INDEXING_TEXT,
                    message="Векторы 3/5: doc.pdf",
                    percent=92.8,
                    processed_chunks=3,
                    total_chunks=5,
                )
            )
            on_progress(
                models.IndexingProgressEvent(
                    workspace_id=workspace_id,
                    source_id="src-1",
                    file_name="doc.pdf",
                    stage="completed",
                    current_page=2,
                    total_pages=2,
                    indexed_count=1,
                    total_count=1,
                    status=models.SourceStatus.INDEXED,
                )
            )
        return self.get_db_summary(workspace_id)

    def stream_ask(
        self,
        workspace_id: str,
        query: str,
        cancel: models.CancelToken | None = None,
    ) -> Iterator[models.RagStreamEvent]:
        cov = models.CoverageMetadata(1, 1, True)
        cand = models.RetrievalCandidate(chunk=self.chunk, dense_score=0.85, rrf_score=0.03)
        if self.ask_mode == "abstain":
            yield models.RagStreamEvent(
                event_type="abstain",
                text="Недостаточно данных в документах.",
                status_label="Отказ (недостаточно данных)",
                decision=models.AbstentionDecision.ABSTAIN,
                candidates=(cand,),
                coverage=cov,
                trace_id="tr-abstain",
            )
            return

        yield models.RagStreamEvent(
            event_type="status",
            status_label="Проверка источников...",
            decision=models.AbstentionDecision.ANSWER,
            candidates=(cand,),
            coverage=cov,
            trace_id="tr-ok",
        )
        yield models.RagStreamEvent(event_type="token", text="Бюджет равен 10 млн руб. [42].")
        yield models.RagStreamEvent(
            event_type="verification",
            text="Бюджет равен 10 млн руб. [42].",
            status_label="Проверено",
            decision=models.AbstentionDecision.ANSWER,
            candidates=(cand,),
            verification=models.CitationCheckResult(
                verdict=models.VerificationVerdict.VERIFIED,
                sentences=(),
                cited_chunk_ids=(42,),
                verified_count=1,
                total_checked_count=1,
            ),
            coverage=cov,
            trace_id="tr-ok",
        )

    def get_db_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        enabled_cnt = 1 if self.source.enabled else 0
        return models.DatabaseCoverageSummary(
            workspace_id=workspace_id,
            total_sources=1,
            enabled_sources=enabled_cnt,
            indexed_enabled_sources=enabled_cnt,
            pending_enabled_sources=0,
            stale_enabled_sources=0,
            failed_enabled_sources=0,
            total_chunks=1,
            active_embedding_model_id=self.ws.active_embedding_model_id,
            active_vector_index_id="idx-1",
            chat_unlocked=enabled_cnt > 0,
            is_complete=enabled_cnt > 0,
            sources=(self.source,),
        )

    def prune_inactive_indexes(self, workspace_id: str) -> int:
        return 2

    def list_recent_traces(self, limit: int = 20) -> list[models.QueryTrace]:
        return []

    def get_hardware_info(self) -> models.HardwareInfo:
        return models.HardwareInfo(32768, 24000, 20000, 6, 12, True, True, False, True, True, 50000)

    def list_llm_presets(self) -> list[models.ModelProfile]:
        return [self.llm_profile]

    def list_embedding_presets(self) -> list[models.EmbeddingProfile]:
        return [self.emb_profile]

    def check_model_compatibility(
        self,
        model_id_or_profile: str | models.ModelProfile,
        role: models.ModelRole = models.ModelRole.LLM,
    ) -> models.CompatibilityReport:
        return models.CompatibilityReport(True, True, True, True, 4000, 20000, 0.0)

    def inspect_hf_repo(
        self, url_or_repo: str, hf_token: str | None = None
    ) -> list[models.HFRepoFile]:
        return [
            models.HFRepoFile(
                filename="model-Q4_K_M.gguf",
                quantization="Q4_K_M",
                size_bytes=2 * 1024**3,
                shard_filenames=("model-Q4_K_M.gguf",),
            )
        ]

    def download_hf_model(
        self,
        url_or_repo_or_preset: str,
        filename: str | None = None,
        role: models.ModelRole = models.ModelRole.LLM,
        on_progress: Any = None,
        cancel: models.CancelToken | None = None,
        hf_token: str | None = None,
    ) -> models.ModelProfile:
        if on_progress is not None:
            on_progress(
                models.DownloadProgress(
                    repo_id=url_or_repo_or_preset,
                    filename=filename or "model-Q4_K_M.gguf",
                    downloaded_bytes=1024,
                    total_bytes=1024,
                    percent=100.0,
                    speed_mbps=25.0,
                )
            )
        return self.llm_profile

    def select_llm_model(self, workspace_id: str, model_id: str) -> models.Workspace:
        return self.ws

    def select_embedding_model(
        self, workspace_id: str, model_id: str
    ) -> tuple[models.Workspace, str | None]:
        return self.ws, "При следующей индексации векторный индекс будет пересобран."

    def list_workspaces(self) -> list[models.Workspace]:
        return [self.ws]

    def upload_files(
        self, workspace_id: str, files: list[tuple[str, bytes]]
    ) -> list[models.SourceDocument]:
        self.uploaded = list(files)
        return [self.source]

    def delete_source(self, source_id: str, delete_disk_file: bool = False) -> None:
        self.deleted_source_id = source_id

    def clear_workspace_index(self, workspace_id: str) -> int:
        return 1

    def delete_workspace(self, workspace_id: str) -> None:
        self.deleted_ws_id = workspace_id


def test_ui_server_requires_x_app_token_and_injects_token_into_index(tmp_path: Path) -> None:
    facade = _StubFacade(tmp_path)
    app = ui_server.create_app(facade=facade, app_token="secret-app-token-xyz")  # type: ignore[arg-type]
    client = TestClient(app)

    # Index HTML must inject the session token and prevent caching
    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "secret-app-token-xyz" in index_resp.text
    assert "__APP_TOKEN__" not in index_resp.text
    assert index_resp.headers.get("Cache-Control") == "no-store"

    # Protected endpoints reject missing or wrong X-App-Token
    assert client.get("/api/health").status_code == 403
    assert client.get("/api/state", headers={"X-App-Token": "wrong"}).status_code == 403
    assert client.post("/api/chat/ask", json={"question": "hi"}).status_code == 403

    # Valid X-App-Token succeeds
    headers = {"X-App-Token": "secret-app-token-xyz"}
    assert client.get("/api/health", headers=headers).json() == {"status": "ok"}
    state = client.get("/api/state", headers=headers).json()
    assert state["workspace"]["workspace_id"] == "global"
    assert state["coverage"]["chat_unlocked"] is True


def test_ui_server_endpoints_and_sse_streaming_payloads(tmp_path: Path) -> None:
    custom_dir = tmp_path / "docs"
    custom_dir.mkdir()
    facade = _StubFacade(tmp_path)
    app = ui_server.create_app(
        facade=facade,  # type: ignore[arg-type]
        app_token="tok-1",
        folder_picker=lambda: custom_dir,
    )
    client = TestClient(app)
    headers = {"X-App-Token": "tok-1"}

    # Pick folder & select custom workspace
    pick_res = client.post("/api/workspace/pick-folder", headers=headers)
    assert pick_res.status_code == 200
    assert pick_res.json()["path"] == str(custom_dir)

    ws_res = client.post(
        "/api/workspace/select",
        headers=headers,
        json={"mode": "CUSTOM_FOLDER", "path": str(custom_dir)},
    )
    assert ws_res.status_code == 200
    assert ws_res.json()["workspace"]["workspace_id"] == "ws-custom"

    # Toggle source & chunk preview
    tog = client.post("/api/sources/src-1/toggle", headers=headers, json={"enabled": False}).json()
    assert tog["source"]["enabled"] is False
    assert tog["coverage"]["chat_unlocked"] is False
    client.post("/api/sources/src-1/toggle", headers=headers, json={"enabled": True})

    chunk = client.get("/api/chunks/42", headers=headers).json()
    assert chunk["chunk_id"] == 42
    assert chunk["page_number"] == 2

    # Indexing SSE
    idx_resp = client.post("/api/sources/index", headers=headers)
    assert idx_resp.status_code == 200
    idx_events = _parse_sse(idx_resp.text)
    idx_names = [name for name, _ in idx_events]
    assert "scan_started" in idx_names
    assert "page_ocr_progress" in idx_names
    assert "file_progress" in idx_names
    assert "file_done" in idx_names
    assert "index_complete" in idx_names
    emb_payload = next(
        p for n, p in idx_events if n == "file_progress" and p.get("stage") == "embedding"
    )
    assert emb_payload["processed_chunks"] == 3
    assert emb_payload["total_chunks"] == 5
    assert emb_payload["total_pages"] == 0
    assert emb_payload["current_page"] == 0

    app_js = client.get("/static/app.js").text
    assert 'event === "page_ocr_progress" || payload.total_pages > 0' in app_js
    assert "Векторы ${payload.processed_chunks || 0}/${payload.total_chunks}" in app_js

    # Chat SSE (verified flow)
    chat_resp = client.post("/api/chat/ask", headers=headers, json={"question": "Какой бюджет?"})
    assert chat_resp.status_code == 200
    chat_events = _parse_sse(chat_resp.text)
    chat_names = [name for name, _ in chat_events]
    assert "status" in chat_names
    assert "token" in chat_names
    assert "citations" in chat_names
    assert "done" in chat_names
    cit_payload = next(p for n, p in chat_events if n == "citations")
    assert cit_payload["verdict"] == "VERIFIED"
    assert cit_payload["trace_id"] == "tr-ok"

    # Chat SSE (abstain flow)
    facade.ask_mode = "abstain"
    abstain_resp = client.post("/api/chat/ask", headers=headers, json={"question": "Неизвестно?"})
    abstain_events = _parse_sse(abstain_resp.text)
    assert any(n == "status" and p["stage"] == "abstained" for n, p in abstain_events)

    # DB summary, prune, HF inspect, model download SSE, select embedding
    assert client.get("/api/db/summary", headers=headers).json()["total_chunks"] == 1
    assert client.get("/api/db/summary", headers=headers).json()["sources"][0]["chunk_count"] == 0
    assert client.post("/api/db/prune", headers=headers).json()["dropped_count"] == 2
    hf_res = client.post(
        "/api/models/inspect-hf",
        headers=headers,
        json={"url_or_repo": "owner/repo", "role": "LLM"},
    ).json()
    assert hf_res["quantizations"][0]["quantization"] == "Q4_K_M"

    dl_resp = client.post(
        "/api/models/download",
        headers=headers,
        json={"url_or_repo": "owner/repo", "quantization": "Q4_K_M", "role": "LLM"},
    )
    dl_events = _parse_sse(dl_resp.text)
    assert any(n == "progress" and p["percent"] == 100.0 for n, p in dl_events)
    assert any(n == "done" for n, _ in dl_events)

    sel_emb = client.post(
        "/api/models/select",
        headers=headers,
        json={"model_id": "embeddinggemma-2-q8_0", "role": "EMBEDDING"},
    ).json()
    assert "пересобран" in sel_emb["warning"]

    # Upload file (Drag & Drop), delete source, clear index, delete custom workspace
    up_resp = client.post(
        "/api/sources/upload",
        headers={**headers, "X-File-Name": "notes.txt"},
        content=b"hello world",
    )
    assert up_resp.status_code == 200
    assert facade.uploaded == [("notes.txt", b"hello world")]

    clr_resp = client.post("/api/workspace/clear-index", headers=headers)
    assert clr_resp.status_code == 200
    assert clr_resp.json()["dropped_count"] == 1

    del_src = client.delete("/api/sources/src-1", headers=headers)
    assert del_src.status_code == 200
    assert facade.deleted_source_id == "src-1"

    del_ws = client.delete("/api/workspace/ws-custom", headers=headers)
    assert del_ws.status_code == 200
    assert facade.deleted_ws_id == "ws-custom"


def test_pdf_preview_renders_pages_and_locates_highlights(tmp_path: Path) -> None:
    """PDF preview module returns page metadata, PNG bytes, and normalized highlight boxes."""
    import fitz

    from aisearch.ui import pdf_preview

    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), "Machine learning estimates fault distance from waveforms.")
    doc.save(str(pdf_path))
    doc.close()

    meta = pdf_preview.get_pdf_metadata(pdf_path)
    assert meta["total_pages"] == 1
    assert meta["pages"][0]["page"] == 1

    png = pdf_preview.render_pdf_page_png(pdf_path, 1, dpi=96)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")

    rects = pdf_preview.find_chunk_highlights(
        pdf_path,
        1,
        "Machine learning estimates fault distance from waveforms.",
    )
    assert len(rects) >= 1
    assert 0.0 <= rects[0]["x"] <= 100.0
    assert 0.0 <= rects[0]["y"] <= 100.0
    assert rects[0]["w"] > 0.0 and rects[0]["h"] > 0.0


class _SettingsStubFacade(_StubFacade):
    def __init__(
        self,
        tmp_path: Path,
        *,
        total_ram_mb: int = 16384,
        llm_running: bool = True,
    ) -> None:
        super().__init__(tmp_path)
        self.total_ram_mb = total_ram_mb
        self.llm_running = llm_running
        self.runtime_settings = models.RuntimeSettings()
        self.recorded_gen_cfgs: list[models.GenerationConfig | None] = []

    def get_hardware_info(self) -> models.HardwareInfo:
        return models.HardwareInfo(
            self.total_ram_mb,
            10000,
            9000,
            6,
            12,
            True,
            True,
            False,
            True,
            True,
            50000,
        )

    def get_runtime_settings(self) -> models.RuntimeSettings:
        return self.runtime_settings

    def update_runtime_settings(
        self,
        *,
        n_ctx: int | None = None,
        max_tokens: int | None | object = ...,
        reasoning_budget: int | None = None,
        temperature: float | None = None,
        response_style: str | models.ResponseStyle | None = None,
    ) -> tuple[models.RuntimeSettings, bool]:
        prev_n_ctx = self.runtime_settings.n_ctx
        eff_max = (
            self.runtime_settings.max_tokens
            if max_tokens is ...
            else (None if max_tokens is None else int(max_tokens))  # type: ignore[arg-type]
        )
        updated = models.RuntimeSettings(
            n_ctx=n_ctx if n_ctx is not None else self.runtime_settings.n_ctx,
            max_tokens=eff_max,
            reasoning_budget=(
                reasoning_budget
                if reasoning_budget is not None
                else self.runtime_settings.reasoning_budget
            ),
            temperature=(
                float(temperature)
                if temperature is not None
                else self.runtime_settings.temperature
            ),
            response_style=(
                models.ResponseStyle.normalize(response_style)
                if response_style is not None
                else self.runtime_settings.response_style
            ),
        )
        self.runtime_settings = updated
        restarted = self.llm_running and updated.n_ctx != prev_n_ctx
        return updated, restarted

    def stream_ask(
        self,
        workspace_id: str,
        query: str,
        cancel: models.CancelToken | None = None,
        gen_cfg: models.GenerationConfig | None = None,
        history: Any = (),
        react_mode: bool = False,
        enable_thinking: bool = False,
    ) -> Iterator[models.RagStreamEvent]:
        self.recorded_gen_cfgs.append(gen_cfg)
        return super().stream_ask(workspace_id, query, cancel=cancel)


def test_ui_settings_get_post_and_state_hydration(tmp_path: Path) -> None:
    facade = _SettingsStubFacade(tmp_path, total_ram_mb=16384, llm_running=True)
    app = ui_server.create_app(facade=facade, app_token="tok-settings")  # type: ignore[arg-type]
    client = TestClient(app)
    headers = {"X-App-Token": "tok-settings"}

    # /api/state includes serialized settings
    state = client.get("/api/state", headers=headers).json()
    assert state["settings"]["n_ctx"] == 4096
    assert state["settings"]["max_tokens"] is None
    assert state["settings"]["response_style"] == "coherent"
    assert state["settings"]["limits"]["allowed_n_ctx"] == [4096, 6144, 8192]

    # GET /api/settings reports low_ram_warning=True on 16GB
    got = client.get("/api/settings", headers=headers)
    assert got.status_code == 200
    got_json = got.json()
    assert got_json["hw_ram_mb"] == 16384
    assert got_json["low_ram_warning"] is True
    assert got_json["settings"]["limits"]["ram_gb"] == 16.0

    # POST /api/settings updates fields and restarts LLM when n_ctx changes
    upd = client.post(
        "/api/settings",
        headers=headers,
        json={
            "n_ctx": 6144,
            "max_tokens": 1800,
            "reasoning_budget": 1024,
            "temperature": 0.15,
            "response_style": "extractive",
        },
    )
    assert upd.status_code == 200
    upd_json = upd.json()
    assert upd_json["restarted_llm"] is True
    assert upd_json["settings"]["n_ctx"] == 6144
    assert upd_json["settings"]["max_tokens"] == 1800
    assert upd_json["settings"]["reasoning_budget"] == 1024
    assert upd_json["settings"]["temperature"] == 0.15
    assert upd_json["settings"]["response_style"] == "extractive"

    # Switching max_tokens back to Auto (None) without changing n_ctx
    upd_auto = client.post(
        "/api/settings",
        headers=headers,
        json={"max_tokens_auto": True},
    )
    assert upd_auto.status_code == 200
    assert upd_auto.json()["restarted_llm"] is False
    assert upd_auto.json()["settings"]["max_tokens"] is None

    # Invalid n_ctx or temperature rejected with 422
    assert (
        client.post("/api/settings", headers=headers, json={"n_ctx": 2048}).status_code == 422
    )
    assert (
        client.post("/api/settings", headers=headers, json={"temperature": 2.5}).status_code == 422
    )


def test_ui_settings_conflict_during_active_chat_and_chat_overrides(tmp_path: Path) -> None:
    facade = _SettingsStubFacade(tmp_path, total_ram_mb=32768, llm_running=True)
    app = ui_server.create_app(facade=facade, app_token="tok-chat")  # type: ignore[arg-type]
    client = TestClient(app)
    headers = {"X-App-Token": "tok-chat"}

    # 32GB machine should not trigger low_ram_warning
    assert client.get("/api/settings", headers=headers).json()["low_ram_warning"] is False

    # Active chat stream blocks POST /api/settings with 409 Conflict
    app.state.ui_state.chat_cancel = models.CancelToken()
    try:
        conflict = client.post("/api/settings", headers=headers, json={"n_ctx": 8192})
        assert conflict.status_code == 409
    finally:
        app.state.ui_state.chat_cancel = None

    # /api/chat/ask forwards generation overrides and saved runtime settings
    resp = client.post(
        "/api/chat/ask",
        headers=headers,
        json={
            "question": "Что сказано в документе?",
            "enable_thinking": True,
            "response_style": "extractive",
            "temperature": 0.25,
            "max_tokens": 2500,
            "reasoning_budget": 256,
        },
    )
    assert resp.status_code == 200
    assert len(facade.recorded_gen_cfgs) == 1
    cfg = facade.recorded_gen_cfgs[0]
    assert cfg is not None
    assert cfg.suppress_thinking is False
    assert cfg.response_style == models.ResponseStyle.EXTRACTIVE
    assert cfg.temperature == 0.25
    assert cfg.max_tokens_override == 2500
    assert cfg.reasoning_budget == 256

    # HTML & JS assets include settings button, modal, and API calls
    html = client.get("/").text
    assert 'id="btn-open-settings"' in html
    assert 'id="settings-modal-backdrop"' in html
    assert 'id="setting-n-ctx"' in html
    assert 'id="setting-ram-warning"' in html
    app_js = client.get("/static/app.js").text
    assert '"/api/settings"' in app_js
