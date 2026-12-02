"""Unified ApplicationFacade entrypoint shared by the pywebview UI and Headless CLI."""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

from aisearch.adapters import config as adapters_config
from aisearch.adapters.llm import llama_server
from aisearch.adapters.models import config as models_config
from aisearch.adapters.models import hf_downloader
from aisearch.adapters.system import win_hardware
from aisearch.adapters.telemetry import trace_logger
from aisearch.application import config, indexing, lifecycle
from aisearch.application.model_manager import ModelManagerService
from aisearch.application.rag_pipeline import RagPipeline
from aisearch.core import chunker, citation_verifier, prompts
from aisearch.core import config as core_config
from aisearch.domain import models
from aisearch.ports import interfaces


class _UnsetType:
    """Sentinel type distinguishing omitted arguments from explicit None."""


_UNSET = _UnsetType()


class ApplicationFacade:
    """Hexagonal application facade coordinating indexing, RAG Q&A, models, and diagnostics."""

    def __init__(
        self,
        core_cfg: core_config.CoreConfig,
        adapters_cfg: adapters_config.AdaptersConfig,
        app_cfg: config.ApplicationConfig,
        store: interfaces.KnowledgeStore,
        hardware_probe: interfaces.HardwareProbe,
        llm_provider: interfaces.LLMProvider,
        downloader: interfaces.ModelDownloader,
        lifecycle_mgr: lifecycle.DefaultModelLifecycleManager,
        indexing_orchestrator: indexing.IndexingOrchestrator,
        rag: RagPipeline,
        model_mgr: ModelManagerService,
        trace_log: interfaces.TraceLogger | None = None,
    ) -> None:
        self._core_cfg = core_cfg
        self._adapters_cfg = adapters_cfg
        self._app_cfg = app_cfg
        self._store = store
        self._probe = hardware_probe
        self._llm = llm_provider
        self._downloader = downloader
        self._lifecycle = lifecycle_mgr
        self._indexing = indexing_orchestrator
        self._rag = rag
        self._models = model_mgr
        self._trace_logger = trace_log
        self._fallback_runtime_settings = models.RuntimeSettings()
        self._store.initialize()

    @classmethod
    def create_default(
        cls,
        root_dir: Path | None = None,
        core_cfg: core_config.CoreConfig | None = None,
        adapters_cfg: adapters_config.AdaptersConfig | None = None,
        app_cfg: config.ApplicationConfig | None = None,
        store: interfaces.KnowledgeStore | None = None,
        parsers: Sequence[interfaces.DocumentParser] | None = None,
        ocr_provider: interfaces.OCRProvider | None = None,
        llm_provider: interfaces.LLMProvider | None = None,
    ) -> ApplicationFacade:
        """Assemble ApplicationFacade with default infrastructure adapters."""
        resolved_core = core_cfg or (
            core_config.CoreConfig(paths=core_config.CorePathsConfig.from_root(root_dir))
            if root_dir is not None
            else core_config.DEFAULT_CORE_CONFIG
        )
        resolved_adapters = adapters_cfg or adapters_config.AdaptersConfig.from_core(resolved_core)
        resolved_app = app_cfg or config.DEFAULT_APPLICATION_CONFIG

        resolved_core.paths.global_docs_dir.mkdir(parents=True, exist_ok=True)
        resolved_core.paths.workspaces_dir.mkdir(parents=True, exist_ok=True)
        resolved_core.paths.llm_models_dir.mkdir(parents=True, exist_ok=True)
        resolved_core.paths.embedding_models_dir.mkdir(parents=True, exist_ok=True)
        resolved_core.paths.ocr_models_dir.mkdir(parents=True, exist_ok=True)

        hw_probe = win_hardware.WindowsHardwareProbe(
            probe_cfg=resolved_adapters.hardware,
            adapters_cfg=resolved_adapters,
        )
        t_logger = trace_logger.JsonlTraceLogger(telemetry_cfg=resolved_adapters.telemetry)
        llm_srv_cfg = ModelManagerService.build_llama_server_config(
            resolved_adapters.llama_server
        )
        resolved_llm = llm_provider or llama_server.LlamaServerLLMProvider(server_cfg=llm_srv_cfg)
        dl_cfg = models_config.HFDownloaderConfig(
            hf_base_url=resolved_adapters.downloader.hf_api_base_url,
            part_suffix=resolved_adapters.downloader.part_suffix,
            chunk_size_bytes=resolved_adapters.downloader.chunk_size_bytes,
            disk_safety_multiplier=resolved_adapters.downloader.disk_safety_multiplier,
            http_timeout_s=resolved_adapters.downloader.download_timeout_s,
            http_connect_timeout_s=resolved_adapters.downloader.request_timeout_s,
            max_retries=resolved_adapters.downloader.max_retries,
        )
        dl = hf_downloader.HuggingFaceModelDownloader(dl_cfg=dl_cfg)
        lifecycle_mgr = lifecycle.DefaultModelLifecycleManager(
            hardware_probe=hw_probe,
            llm_provider=resolved_llm,
            lifecycle_cfg=resolved_app.lifecycle,
        )

        resolved_store = store or cls._build_default_store(resolved_core, resolved_adapters)
        resolved_ocr = ocr_provider or cls._build_default_ocr(resolved_adapters)
        crops_dir = resolved_core.paths.workspaces_dir / resolved_app.indexing.crops_dirname
        resolved_parsers = (
            list(parsers)
            if parsers is not None
            else cls._build_default_parsers(resolved_adapters, crops_dir=crops_dir)
        )

        text_chunker = chunker.TextChunker(resolved_core.chunking)
        verifier = citation_verifier.CitationVerifier(resolved_core.verifier)
        pdf_worker_fn, img_worker_fn = cls._resolve_ocr_workers()
        idx_orch = indexing.IndexingOrchestrator(
            store=resolved_store,
            parsers=resolved_parsers,
            lifecycle_mgr=lifecycle_mgr,
            ocr_provider=resolved_ocr,
            text_chunker=text_chunker,
            indexing_cfg=resolved_app.indexing,
            trace_logger=t_logger,
            image_extensions=resolved_adapters.parsers.image_extensions,
            pdf_ocr_worker_fn=pdf_worker_fn,
            image_ocr_worker_fn=img_worker_fn,
            ocr_cfg=resolved_adapters.ocr,
        )
        rag = RagPipeline(
            store=resolved_store,
            llm_provider=resolved_llm,
            lifecycle_mgr=lifecycle_mgr,
            hardware_probe=hw_probe,
            trace_logger=t_logger,
            rag_cfg=resolved_app.rag,
            verifier=verifier,
            text_chunker=text_chunker,
            prompt_templates=prompts.DEFAULT_PROMPT_TEMPLATES,
        )
        mgr = ModelManagerService(
            adapters_cfg=resolved_adapters,
            hardware_probe=hw_probe,
            downloader=dl,
            lifecycle_mgr=lifecycle_mgr,
            mgr_cfg=resolved_app.models,
        )
        return cls(
            core_cfg=resolved_core,
            adapters_cfg=resolved_adapters,
            app_cfg=resolved_app,
            store=resolved_store,
            hardware_probe=hw_probe,
            llm_provider=resolved_llm,
            downloader=dl,
            lifecycle_mgr=lifecycle_mgr,
            indexing_orchestrator=idx_orch,
            rag=rag,
            model_mgr=mgr,
            trace_log=t_logger,
        )

    @staticmethod
    def _build_default_store(
        core_cfg: core_config.CoreConfig,
        adapters_cfg: adapters_config.AdaptersConfig,
    ) -> interfaces.KnowledgeStore:
        mod = importlib.import_module("aisearch.adapters.storage.sqlite_store")
        db_path = core_cfg.paths.workspaces_dir / "workspace.db"
        store: interfaces.KnowledgeStore = mod.SQLiteKnowledgeStore(
            db_path=db_path,
            storage_cfg=adapters_cfg.storage,
        )
        return store

    @staticmethod
    def _build_default_ocr(adapters_cfg: adapters_config.AdaptersConfig) -> interfaces.OCRProvider:
        mod = importlib.import_module("aisearch.adapters.ocr.rapidocr_cyrillic")
        provider: interfaces.OCRProvider = mod.RapidOCRCyrillicProvider(ocr_cfg=adapters_cfg.ocr)
        return provider

    @staticmethod
    def _build_default_parsers(
        adapters_cfg: adapters_config.AdaptersConfig,
        crops_dir: Path | None = None,
    ) -> list[interfaces.DocumentParser]:
        pdf_mod = importlib.import_module("aisearch.adapters.parsers.pdf_pymupdf")
        office_mod = importlib.import_module("aisearch.adapters.parsers.office_text")
        pdf_cls = (
            pdf_mod.PyMuPDFParser
            if hasattr(pdf_mod, "PyMuPDFParser")
            else pdf_mod.PdfPyMuPdfParser
        )
        cfg = adapters_cfg.parsers
        return [
            pdf_cls(parser_cfg=cfg, crops_dir=crops_dir),
            office_mod.DocxParser(parser_cfg=cfg, crops_dir=crops_dir),
            office_mod.XlsxParser(parser_cfg=cfg),
            office_mod.PlainTextParser(parser_cfg=cfg),
            office_mod.ImageParser(parser_cfg=cfg),
        ]

    @staticmethod
    def _resolve_ocr_workers() -> tuple[
        indexing.PdfOcrBatchWorker | None,
        indexing.ImageOcrWorker | None,
    ]:
        try:
            ocr_mod = importlib.import_module("aisearch.adapters.ocr.rapidocr_cyrillic")
        except ImportError:
            return None, None
        pdf_fn = (
            ocr_mod.run_pdf_pages_ocr_worker
            if hasattr(ocr_mod, "run_pdf_pages_ocr_worker")
            else None
        )
        img_fn = (
            ocr_mod.run_image_ocr_worker
            if hasattr(ocr_mod, "run_image_ocr_worker")
            else None
        )
        return pdf_fn, img_fn

    @property
    def lifecycle_manager(self) -> lifecycle.DefaultModelLifecycleManager:
        """Expose lifecycle manager for controlled shutdown hooks."""
        return self._lifecycle

    # ------------------------------------------------------------------
    # Workspaces
    # ------------------------------------------------------------------

    def init_global_workspace(self) -> models.Workspace:
        """Get or initialize the default global document workspace."""
        ws_id = core_config.DEFAULT_WORKSPACE_ID
        existing = self._store.get_workspace(ws_id)
        if existing is not None:
            return existing

        ws = models.Workspace(
            workspace_id=ws_id,
            name=core_config.DEFAULT_WORKSPACE_NAME,
            mode=models.WorkspaceMode.GLOBAL,
            root_path=self._core_cfg.paths.global_docs_dir,
            db_path=self._core_cfg.paths.workspaces_dir / "workspace.db",
            created_at=datetime.now(),
            active_embedding_model_id=self._app_cfg.models.default_embedding_model_id,
            active_llm_model_id=self._app_cfg.models.default_llm_model_id,
        )
        self._store.upsert_workspace(ws)
        return ws

    def open_custom_workspace(
        self,
        folder_path: Path,
        name: str | None = None,
    ) -> models.Workspace:
        """Register or open an isolated workspace pointing to a custom user folder."""
        resolved = folder_path.expanduser().resolve()
        if not resolved.is_dir():
            raise NotADirectoryError(f"Папка рабочего пространства не найдена: {resolved}")

        ws_id = "ws-" + hashlib.sha1(str(resolved).lower().encode()).hexdigest()[:12]
        existing = self._store.get_workspace(ws_id)
        if existing is not None:
            return existing

        ws = models.Workspace(
            workspace_id=ws_id,
            name=name or resolved.name or str(resolved),
            mode=models.WorkspaceMode.CUSTOM_FOLDER,
            root_path=resolved,
            db_path=self._core_cfg.paths.workspaces_dir / "workspace.db",
            created_at=datetime.now(),
            active_embedding_model_id=self._app_cfg.models.default_embedding_model_id,
            active_llm_model_id=self._app_cfg.models.default_llm_model_id,
        )
        self._store.upsert_workspace(ws)
        return ws

    def get_workspace(self, workspace_id: str) -> models.Workspace | None:
        """Return workspace by ID, or None if not registered."""
        return self._store.get_workspace(workspace_id)

    def list_workspaces(self) -> list[models.Workspace]:
        """List all registered workspaces."""
        return self._store.list_workspaces()

    def _require_workspace(self, workspace_id: str) -> models.Workspace:
        if workspace_id == core_config.DEFAULT_WORKSPACE_ID:
            return self.init_global_workspace()
        ws = self._store.get_workspace(workspace_id)
        if ws is None:
            raise KeyError(f"Рабочее пространство '{workspace_id}' не найдено.")
        return ws

    # ------------------------------------------------------------------
    # Sources & Indexing
    # ------------------------------------------------------------------

    def scan_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        """Scan the workspace directory for new, modified, or deleted documents."""
        ws = self._require_workspace(workspace_id)
        return self._indexing.scan_workspace(ws)

    def list_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        """List all tracked sources in the workspace."""
        self._require_workspace(workspace_id)
        return self._store.list_sources(workspace_id)

    def toggle_source(self, source_id: str, enabled: bool) -> models.SourceDocument:
        """Enable or disable a source for instant search filtering without re-indexing."""
        self._store.set_source_enabled(source_id, enabled)
        updated = self._store.get_source(source_id)
        if updated is None:
            raise KeyError(f"Источник '{source_id}' не найден.")
        return updated

    def index_workspace(
        self,
        workspace_id: str,
        on_progress: interfaces.IndexingProgressCb | None = None,
        cancel: models.CancelToken | None = None,
        rescan: bool = True,
        retry_failed: bool = False,
        max_workers: int | None = None,
    ) -> models.DatabaseCoverageSummary:
        """Run two-stage indexing and embedding for all queued/stale workspace sources."""
        ws = self._require_workspace(workspace_id)
        emb_profile = self._models.get_embedding_profile(ws.active_embedding_model_id)
        embedder = self._models.create_embedding_provider(emb_profile)
        return self._indexing.index_workspace(
            workspace=ws,
            embedder=embedder,
            on_progress=on_progress,
            cancel=cancel,
            rescan=rescan,
            retry_failed=retry_failed,
            max_workers=max_workers,
        )

    def upload_files(
        self,
        workspace_id: str,
        files: Sequence[tuple[str, bytes]],
    ) -> list[models.SourceDocument]:
        """Save uploaded files into the workspace directory and rescan sources."""
        ws = self._require_workspace(workspace_id)
        ws.root_path.mkdir(parents=True, exist_ok=True)
        allowed = self._app_cfg.indexing.supported_extensions
        for raw_name, content in files:
            safe_name = Path(raw_name).name.strip()
            if not safe_name:
                raise ValueError("Имя загружаемого файла не может быть пустым.")
            ext = Path(safe_name).suffix.lower()
            if ext not in allowed:
                raise ValueError(f"Неподдерживаемый формат файла: '{safe_name}'.")
            dest = (ws.root_path / safe_name).resolve()
            if ws.root_path.resolve() not in dest.parents:
                raise ValueError(f"Недопустимое имя файла: '{safe_name}'.")
            dest.write_bytes(content)
        return self.scan_sources(ws.workspace_id)

    def add_local_files(
        self,
        workspace_id: str,
        file_paths: Sequence[Path],
    ) -> list[models.SourceDocument]:
        """Copy selected local files into the workspace directory and rescan sources."""
        ws = self._require_workspace(workspace_id)
        ws.root_path.mkdir(parents=True, exist_ok=True)
        allowed = self._app_cfg.indexing.supported_extensions
        for src_path in file_paths:
            resolved_src = src_path.expanduser().resolve()
            if not resolved_src.is_file():
                continue
            if resolved_src.suffix.lower() not in allowed:
                raise ValueError(f"Неподдерживаемый формат файла: '{resolved_src.name}'.")
            dest = (ws.root_path / resolved_src.name).resolve()
            if dest != resolved_src:
                shutil.copy2(resolved_src, dest)
        return self.scan_sources(ws.workspace_id)

    def delete_source(self, source_id: str, delete_disk_file: bool = False) -> None:
        """Delete a source from the index and optionally remove its copy in global_docs."""
        src = self._store.get_source(source_id)
        if src is None:
            raise KeyError(f"Источник '{source_id}' не найден.")
        self._store.delete_source(source_id)
        if delete_disk_file and src.workspace_id == core_config.DEFAULT_WORKSPACE_ID:
            global_root = self._core_cfg.paths.global_docs_dir.resolve()
            candidate = src.file_path.resolve()
            if global_root in candidate.parents and candidate.is_file():
                candidate.unlink(missing_ok=True)

    def clear_workspace_index(self, workspace_id: str) -> int:
        """Remove all indexed chunks, FTS, canonical cache, and vec0 tables for workspace."""
        self._require_workspace(workspace_id)
        clear_fn = getattr(self._store, "clear_workspace_index", None)
        if clear_fn is None:
            raise NotImplementedError("Хранилище не поддерживает очистку индекса.")
        return int(clear_fn(workspace_id))

    def delete_workspace(self, workspace_id: str) -> None:
        """Delete a custom folder workspace and its indexed data without deleting disk files."""
        if workspace_id == core_config.DEFAULT_WORKSPACE_ID:
            raise ValueError(
                "Глобальную базу нельзя удалить целиком; используйте очистку индекса."
            )
        self._require_workspace(workspace_id)
        del_fn = getattr(self._store, "delete_workspace", None)
        if del_fn is None:
            raise NotImplementedError("Хранилище не поддерживает удаление рабочего пространства.")
        del_fn(workspace_id)

    def get_chunk_preview(self, chunk_id: int) -> models.SourceChunk | None:
        """Fetch a single source chunk for clickable citation preview."""
        return self._store.get_chunk_by_id(chunk_id)

    def get_source(self, source_id: str) -> models.SourceDocument | None:
        """Fetch source document metadata by source_id."""
        return self._store.get_source(source_id)

    # ------------------------------------------------------------------
    # Chat / RAG
    # ------------------------------------------------------------------

    def stream_ask(
        self,
        workspace_id: str,
        query: str,
        cancel: models.CancelToken | None = None,
        gen_cfg: models.GenerationConfig | None = None,
        history: Sequence[models.ChatMessage] = (),
        react_mode: bool = False,
        enable_thinking: bool = False,
        n_ctx: int | None = None,
    ) -> Iterator[models.RagStreamEvent]:
        """Stream RAG search/abstention/generation/verification events."""
        ws = self._require_workspace(workspace_id)
        emb_profile = self._models.get_embedding_profile(ws.active_embedding_model_id)
        embedder = self._models.create_embedding_provider(emb_profile)
        llm_profile = self._models.get_llm_profile(ws.active_llm_model_id)
        settings = self.get_runtime_settings()
        runtime_cfg = self._models.build_llm_runtime_config(
            llm_profile,
            n_ctx=n_ctx if n_ctx is not None else settings.n_ctx,
            reasoning_budget=settings.reasoning_budget,
        )
        effective_gen_cfg = gen_cfg or models.GenerationConfig(
            temperature=settings.temperature,
            max_tokens=settings.max_tokens or 1024,
            max_tokens_override=settings.max_tokens,
            suppress_thinking=not enable_thinking,
            reasoning_budget=settings.reasoning_budget,
            response_style=settings.response_style,
        )
        return self._rag.stream_ask(
            workspace=ws,
            query=query,
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            gen_cfg=effective_gen_cfg,
            cancel=cancel,
            history=history,
            react_mode=react_mode,
            enable_thinking=enable_thinking,
        )

    def ask(
        self,
        workspace_id: str,
        query: str,
        cancel: models.CancelToken | None = None,
        gen_cfg: models.GenerationConfig | None = None,
        react_mode: bool = False,
        enable_thinking: bool = False,
        n_ctx: int | None = None,
    ) -> models.RagResponse:
        """Execute a synchronous factual RAG query and return a complete RagResponse."""
        ws = self._require_workspace(workspace_id)
        emb_profile = self._models.get_embedding_profile(ws.active_embedding_model_id)
        embedder = self._models.create_embedding_provider(emb_profile)
        llm_profile = self._models.get_llm_profile(ws.active_llm_model_id)
        settings = self.get_runtime_settings()
        runtime_cfg = self._models.build_llm_runtime_config(
            llm_profile,
            n_ctx=n_ctx if n_ctx is not None else settings.n_ctx,
            reasoning_budget=settings.reasoning_budget,
        )
        effective_gen_cfg = gen_cfg or models.GenerationConfig(
            temperature=settings.temperature,
            max_tokens=settings.max_tokens or 1024,
            max_tokens_override=settings.max_tokens,
            suppress_thinking=not enable_thinking,
            reasoning_budget=settings.reasoning_budget,
            response_style=settings.response_style,
        )
        return self._rag.ask(
            workspace=ws,
            query=query,
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            gen_cfg=effective_gen_cfg,
            cancel=cancel,
            react_mode=react_mode,
            enable_thinking=enable_thinking,
        )

    # ------------------------------------------------------------------
    # Persisted Chats
    # ------------------------------------------------------------------

    def create_chat(self, workspace_id: str, title: str = "Новый чат") -> models.ChatSession:
        """Create a persisted chat thread inside the given workspace."""
        self._require_workspace(workspace_id)
        create_fn = getattr(self._store, "create_chat", None)
        if create_fn is None:
            raise NotImplementedError("Хранилище не поддерживает сохранение чатов.")
        result: models.ChatSession = create_fn(workspace_id, title)
        return result

    def get_chat(self, chat_id: str) -> models.ChatSession | None:
        """Fetch a persisted chat session by id."""
        get_fn = getattr(self._store, "get_chat", None)
        if get_fn is None:
            return None
        result: models.ChatSession | None = get_fn(chat_id)
        return result

    def list_chats(self, workspace_id: str | None = None) -> list[models.ChatSession]:
        """List persisted chat threads (for one workspace or across all workspaces)."""
        if workspace_id is not None:
            self._require_workspace(workspace_id)
        list_fn = getattr(self._store, "list_chats", None)
        if list_fn is None:
            return []
        result: list[models.ChatSession] = list_fn(workspace_id)
        return result

    def rename_chat(self, chat_id: str, title: str) -> None:
        """Rename a persisted chat session."""
        rename_fn = getattr(self._store, "update_chat_title", None)
        if rename_fn is None:
            raise NotImplementedError("Хранилище не поддерживает переименование чатов.")
        rename_fn(chat_id, title)

    def delete_chat(self, chat_id: str) -> None:
        """Delete a persisted chat session and its messages."""
        del_fn = getattr(self._store, "delete_chat", None)
        if del_fn is None:
            raise NotImplementedError("Хранилище не поддерживает удаление чатов.")
        del_fn(chat_id)

    def append_chat_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        status_stage: str = "",
        status_label: str = "",
        citations_json: str = "[]",
        retrieval_debug_json: str | None = None,
        coverage_json: str | None = None,
        trace_id: str | None = None,
        reasoning_text: str = "",
    ) -> models.StoredChatMessage:
        """Persist a single user or assistant message in a chat session."""
        append_fn = getattr(self._store, "append_chat_message", None)
        if append_fn is None:
            raise NotImplementedError("Хранилище не поддерживает сохранение сообщений.")
        result: models.StoredChatMessage = append_fn(
            chat_id=chat_id,
            role=role,
            content=content,
            status_stage=status_stage,
            status_label=status_label,
            citations_json=citations_json,
            retrieval_debug_json=retrieval_debug_json,
            coverage_json=coverage_json,
            trace_id=trace_id,
            reasoning_text=reasoning_text,
        )
        return result

    def list_chat_messages(self, chat_id: str) -> list[models.StoredChatMessage]:
        """List all persisted messages in a chat thread."""
        list_fn = getattr(self._store, "list_chat_messages", None)
        if list_fn is None:
            return []
        result: list[models.StoredChatMessage] = list_fn(chat_id)
        return result

    # ------------------------------------------------------------------
    # Database & Diagnostics
    # ------------------------------------------------------------------

    def get_db_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        """Return workspace database coverage and source diagnostic summary."""
        self._require_workspace(workspace_id)
        return self._store.get_coverage_summary(workspace_id)

    def list_vector_indexes(self, workspace_id: str) -> list[models.VectorIndexInfo]:
        """Return all Layer-2 vector indexes registered for the workspace."""
        self._require_workspace(workspace_id)
        return self._store.list_vector_indexes(workspace_id)

    def prune_inactive_indexes(self, workspace_id: str) -> int:
        """Drop unused vec_chunks_* tables and run SQLite VACUUM."""
        self._require_workspace(workspace_id)
        return self._store.prune_inactive_vector_indexes(workspace_id)

    def get_trace(self, trace_id: str) -> models.QueryTrace | None:
        """Fetch a single QueryTrace by trace_id from JSONL telemetry."""
        if self._trace_logger is None:
            return None
        return self._trace_logger.get_query_trace(trace_id)

    def list_recent_traces(self, limit: int = 20) -> list[models.QueryTrace]:
        """List recent QueryTrace entries newest-first."""
        if self._trace_logger is None:
            return []
        return self._trace_logger.list_recent_traces(limit=limit)

    # ------------------------------------------------------------------
    # Hardware & Model Management
    # ------------------------------------------------------------------

    def get_runtime_settings(self) -> models.RuntimeSettings:
        """Load persisted RuntimeSettings or return defaults when missing/corrupt."""
        if not isinstance(self._store, interfaces.SettingsStore):
            return self._fallback_runtime_settings
        raw = self._store.get_app_setting(self._app_cfg.rag.runtime_settings_key)
        if not raw:
            return self._fallback_runtime_settings
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return models.RuntimeSettings()
        if not isinstance(data, dict):
            return models.RuntimeSettings()

        defaults = models.RuntimeSettings()
        raw_n_ctx = data.get("n_ctx")
        n_ctx = (
            raw_n_ctx
            if isinstance(raw_n_ctx, int)
            and not isinstance(raw_n_ctx, bool)
            and raw_n_ctx in core_config.ALLOWED_N_CTX
            else defaults.n_ctx
        )
        raw_max_tokens = data.get("max_tokens")
        max_tokens = (
            raw_max_tokens
            if isinstance(raw_max_tokens, int)
            and not isinstance(raw_max_tokens, bool)
            and core_config.MIN_MAX_TOKENS <= raw_max_tokens <= core_config.MAX_MAX_TOKENS
            else None
        )
        raw_budget = data.get("reasoning_budget")
        reasoning_budget = (
            raw_budget
            if isinstance(raw_budget, int)
            and not isinstance(raw_budget, bool)
            and core_config.MIN_REASONING_BUDGET
            <= raw_budget
            <= core_config.MAX_REASONING_BUDGET
            else defaults.reasoning_budget
        )
        raw_temp = data.get("temperature")
        temperature = (
            float(raw_temp)
            if isinstance(raw_temp, (int, float))
            and not isinstance(raw_temp, bool)
            and core_config.MIN_TEMPERATURE <= float(raw_temp) <= core_config.MAX_TEMPERATURE
            else defaults.temperature
        )
        try:
            response_style = models.ResponseStyle.normalize(data.get("response_style"))
        except ValueError:
            response_style = defaults.response_style

        return models.RuntimeSettings(
            n_ctx=n_ctx,
            max_tokens=max_tokens,
            reasoning_budget=reasoning_budget,
            temperature=temperature,
            response_style=response_style,
        )

    def update_runtime_settings(
        self,
        *,
        n_ctx: int | None = None,
        max_tokens: int | None | _UnsetType = _UNSET,
        reasoning_budget: int | None = None,
        temperature: float | None = None,
        response_style: str | models.ResponseStyle | None = None,
    ) -> tuple[models.RuntimeSettings, bool]:
        """Validate, persist RuntimeSettings, and restart running LLM if n_ctx changed."""
        current = self.get_runtime_settings()

        if n_ctx is not None:
            if (
                not isinstance(n_ctx, int)
                or isinstance(n_ctx, bool)
                or n_ctx not in core_config.ALLOWED_N_CTX
            ):
                raise ValueError(
                    f"Недопустимое значение n_ctx={n_ctx}; разрешены {core_config.ALLOWED_N_CTX}."
                )
            new_n_ctx = n_ctx
        else:
            new_n_ctx = current.n_ctx

        if not isinstance(max_tokens, _UnsetType):
            if max_tokens is None:
                new_max_tokens: int | None = None
            elif (
                not isinstance(max_tokens, int)
                or isinstance(max_tokens, bool)
                or not (core_config.MIN_MAX_TOKENS <= max_tokens <= core_config.MAX_MAX_TOKENS)
            ):
                raise ValueError(
                    f"max_tokens должен быть в диапазоне "
                    f"[{core_config.MIN_MAX_TOKENS}, {core_config.MAX_MAX_TOKENS}] или None."
                )
            else:
                new_max_tokens = max_tokens
        else:
            new_max_tokens = current.max_tokens

        if reasoning_budget is not None:
            if (
                not isinstance(reasoning_budget, int)
                or isinstance(reasoning_budget, bool)
                or not (
                    core_config.MIN_REASONING_BUDGET
                    <= reasoning_budget
                    <= core_config.MAX_REASONING_BUDGET
                )
            ):
                raise ValueError(
                    f"reasoning_budget должен быть в диапазоне "
                    f"[{core_config.MIN_REASONING_BUDGET}, {core_config.MAX_REASONING_BUDGET}]."
                )
            new_reasoning_budget = reasoning_budget
        else:
            new_reasoning_budget = current.reasoning_budget

        if temperature is not None:
            if (
                not isinstance(temperature, (int, float))
                or isinstance(temperature, bool)
                or not (
                    core_config.MIN_TEMPERATURE
                    <= float(temperature)
                    <= core_config.MAX_TEMPERATURE
                )
            ):
                raise ValueError(
                    f"temperature должна быть в диапазоне "
                    f"[{core_config.MIN_TEMPERATURE}, {core_config.MAX_TEMPERATURE}]."
                )
            new_temperature = float(temperature)
        else:
            new_temperature = current.temperature

        new_style = (
            models.ResponseStyle.normalize(response_style)
            if response_style is not None
            else current.response_style
        )

        updated = models.RuntimeSettings(
            n_ctx=new_n_ctx,
            max_tokens=new_max_tokens,
            reasoning_budget=new_reasoning_budget,
            temperature=new_temperature,
            response_style=new_style,
        )
        self._fallback_runtime_settings = updated
        if isinstance(self._store, interfaces.SettingsStore):
            payload = json.dumps(
                {
                    "n_ctx": updated.n_ctx,
                    "max_tokens": updated.max_tokens,
                    "reasoning_budget": updated.reasoning_budget,
                    "temperature": updated.temperature,
                    "response_style": updated.response_style.value,
                },
                ensure_ascii=False,
            )
            self._store.set_app_setting(self._app_cfg.rag.runtime_settings_key, payload)

        restarted = False
        if updated.n_ctx != current.n_ctx and self._llm.is_running():
            llm_profile = self._resolve_active_llm_profile()
            if llm_profile is not None:
                runtime_cfg = self._models.build_llm_runtime_config(
                    llm_profile,
                    n_ctx=updated.n_ctx,
                    reasoning_budget=updated.reasoning_budget,
                )
                restarted = self._lifecycle.restart_llm_if_n_ctx_changed(llm_profile, runtime_cfg)
        return updated, restarted

    def _resolve_active_llm_profile(self) -> models.ModelProfile | None:
        active_id = self._llm.active_model_id()
        if active_id is not None:
            try:
                return self._models.get_llm_profile(active_id)
            except KeyError:
                pass
        global_ws = self._store.get_workspace(core_config.DEFAULT_WORKSPACE_ID)
        if global_ws is not None and global_ws.active_llm_model_id:
            try:
                return self._models.get_llm_profile(global_ws.active_llm_model_id)
            except KeyError:
                pass
        return None

    def get_hardware_info(self) -> models.HardwareInfo:
        """Probe system RAM, physical P-cores, AVX2 compatibility, and disk space."""
        return self._probe.probe()

    def list_llm_presets(self) -> list[models.ModelProfile]:
        """List available LLM presets and registered custom models."""
        return self._models.list_llm_presets()

    def list_embedding_presets(self) -> list[models.EmbeddingProfile]:
        """List available embedding presets and registered custom models."""
        return self._models.list_embedding_presets()

    def check_model_compatibility(
        self,
        model_id_or_profile: str | models.ModelProfile,
        role: models.ModelRole = models.ModelRole.LLM,
    ) -> models.CompatibilityReport:
        """Evaluate RAM budget, AVX2, and disk space for a preset or ModelProfile."""
        if isinstance(model_id_or_profile, models.ModelProfile):
            profile = model_id_or_profile
        elif role == models.ModelRole.EMBEDDING:
            emb = self._models.get_embedding_profile(model_id_or_profile)
            if emb.model_profile is None:
                raise ValueError(f"Профиль '{model_id_or_profile}' не содержит ModelProfile.")
            profile = emb.model_profile
        else:
            profile = self._models.get_llm_profile(model_id_or_profile)
        return self._models.check_model_compatibility(profile)

    def inspect_hf_repo(
        self,
        url_or_repo: str,
        hf_token: str | None = None,
    ) -> list[models.HFRepoFile]:
        """Inspect a Hugging Face URL/repo and return available GGUF files/quants."""
        _, _, files = self._models.inspect_hf_repo(url_or_repo, hf_token=hf_token)
        return files

    def download_hf_model(
        self,
        url_or_repo_or_preset: str,
        filename: str | None = None,
        role: models.ModelRole = models.ModelRole.LLM,
        on_progress: interfaces.DownloadProgressCb | None = None,
        cancel: models.CancelToken | None = None,
        hf_token: str | None = None,
        include_mmproj: bool = False,
    ) -> models.ModelProfile:
        """Download a preset or custom HF GGUF/ONNX model with Range resume and SHA-256."""
        return self._models.download_preset_or_hf_model(
            url_or_repo_or_preset=url_or_repo_or_preset,
            filename=filename,
            role=role,
            on_progress=on_progress,
            cancel=cancel,
            hf_token=hf_token,
            include_mmproj=include_mmproj,
        )

    def download_mmproj(
        self,
        model_id: str,
        on_progress: interfaces.DownloadProgressCb | None = None,
        cancel: models.CancelToken | None = None,
        hf_token: str | None = None,
    ) -> Path:
        """Download the multimodal projector (mmproj) GGUF for a preset/custom LLM."""
        return self._models.download_mmproj(
            model_id=model_id,
            on_progress=on_progress,
            cancel=cancel,
            hf_token=hf_token,
        )

    def select_llm_model(self, workspace_id: str, model_id: str) -> models.Workspace:
        """Switch the active LLM model for a workspace."""
        ws = self._require_workspace(workspace_id)
        profile = self._models.get_llm_profile(model_id)
        updated = models.Workspace(
            workspace_id=ws.workspace_id,
            name=ws.name,
            mode=ws.mode,
            root_path=ws.root_path,
            db_path=ws.db_path,
            created_at=ws.created_at,
            active_embedding_model_id=ws.active_embedding_model_id,
            active_llm_model_id=profile.model_id,
        )
        self._store.upsert_workspace(updated)
        return updated

    def select_embedding_model(
        self,
        workspace_id: str,
        model_id: str,
    ) -> tuple[models.Workspace, str | None]:
        """Switch active embedding model, returning an index-rebuild warning if docs exist."""
        ws = self._require_workspace(workspace_id)
        emb_profile = self._models.get_embedding_profile(model_id)
        summary = self._store.get_coverage_summary(workspace_id)
        warning = self._models.build_rebuild_warning(
            previous_model_id=ws.active_embedding_model_id,
            new_model_id=emb_profile.model_id,
            has_indexed_sources=summary.indexed_enabled_sources > 0,
        )
        updated = models.Workspace(
            workspace_id=ws.workspace_id,
            name=ws.name,
            mode=ws.mode,
            root_path=ws.root_path,
            db_path=ws.db_path,
            created_at=ws.created_at,
            active_embedding_model_id=emb_profile.model_id,
            active_llm_model_id=ws.active_llm_model_id,
        )
        self._store.upsert_workspace(updated)
        return updated, warning

    def register_custom_gguf(
        self,
        local_path: Path,
        role: models.ModelRole,
        model_id: str | None = None,
        dimension: int | None = None,
    ) -> models.ModelProfile:
        """Register a local GGUF file manually without downloading."""
        return self._models.register_custom_gguf(
            local_path=local_path,
            role=role,
            model_id=model_id,
            dimension=dimension,
        )

    def shutdown(self) -> None:
        """Stop all managed processes (llama-server.exe, OCR worker) and close SQLite."""
        try:
            self._lifecycle.stop_all()
        finally:
            self._store.close()
