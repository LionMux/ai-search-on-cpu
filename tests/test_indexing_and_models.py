"""Tests for IndexingOrchestrator and ModelManagerService."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from aisearch.adapters import config as adapters_config
from aisearch.adapters.embeddings import fastembed_onnx, llama_embedder, onnx_multimodal_gemma
from aisearch.adapters.llm import llama_server
from aisearch.application import config as app_config
from aisearch.application import facade, indexing, lifecycle, model_manager
from aisearch.core import config as core_config
from aisearch.domain import models


class _FakeHardwareProbe:
    def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
        return models.HardwareInfo(32768, 24000, 20000, 6, 12, True, True, False, True, True, 50000)

    def check_compatibility(
        self,
        required_ram_mb: int,
        required_disk_mb: int,
        requires_avx2: bool,
        target_dir: Path | None = None,
    ) -> models.CompatibilityReport:
        return models.CompatibilityReport(True, True, True, True, required_ram_mb, 20000, 0.0)


class _InMemoryStore:
    def __init__(self) -> None:
        self.sources: dict[str, models.SourceDocument] = {}
        self.blocks: dict[tuple[str, str], list[models.ExtractedBlock]] = {}
        self.chunks: dict[str, list[models.SourceChunk]] = {}
        self.vectors: dict[str, dict[int, list[float]]] = {}
        self._next_chunk_id = 1

    def upsert_source(self, source: models.SourceDocument) -> None:
        self.sources[source.source_id] = source

    def list_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        return [s for s in self.sources.values() if s.workspace_id == workspace_id]

    def delete_source(self, source_id: str) -> None:
        self.sources.pop(source_id, None)
        self.chunks.pop(source_id, None)

    def update_source_status(
        self,
        source_id: str,
        status: models.SourceStatus,
        error_message: str | None = None,
        ocr_pages_done: int | None = None,
        ocr_pages_total: int | None = None,
    ) -> None:
        old = self.sources[source_id]
        self.sources[source_id] = models.SourceDocument(
            source_id=old.source_id,
            workspace_id=old.workspace_id,
            file_path=old.file_path,
            relative_path=old.relative_path,
            file_name=old.file_name,
            extension=old.extension,
            size_bytes=old.size_bytes,
            mtime_ns=old.mtime_ns,
            file_sha256=old.file_sha256,
            enabled=old.enabled,
            status=status,
            error_message=error_message,
            total_pages=ocr_pages_total if ocr_pages_total is not None else old.total_pages,
            ocr_pages_done=ocr_pages_done if ocr_pages_done is not None else old.ocr_pages_done,
            ocr_pages_total=ocr_pages_total if ocr_pages_total is not None else old.ocr_pages_total,
            indexed_at=datetime.now() if status == models.SourceStatus.INDEXED else old.indexed_at,
        )

    def get_canonical_blocks(
        self, file_sha256: str, parser_version: str
    ) -> list[models.ExtractedBlock]:
        return list(self.blocks.get((file_sha256, parser_version), []))

    def save_canonical_blocks(
        self,
        source_id: str,
        file_sha256: str,
        parser_version: str,
        ocr_version: str | None,
        blocks: Sequence[models.ExtractedBlock],
    ) -> None:
        self.blocks[(file_sha256, parser_version)] = list(blocks)

    def save_chunks(
        self,
        source_id: str,
        workspace_id: str,
        chunks: Sequence[models.SourceChunk],
    ) -> list[models.SourceChunk]:
        saved: list[models.SourceChunk] = []
        for chunk in chunks:
            cid = self._next_chunk_id
            self._next_chunk_id += 1
            saved.append(
                models.SourceChunk(
                    chunk_id=cid,
                    source_id=source_id,
                    workspace_id=workspace_id,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    span=chunk.span,
                    chunking_version=chunk.chunking_version,
                    token_estimate=chunk.token_estimate,
                    source_name=chunk.source_name,
                    relative_path=chunk.relative_path,
                )
            )
        self.chunks[source_id] = saved
        return saved

    def ensure_vector_index(
        self,
        workspace_id: str,
        embedding_model_id: str,
        chunking_version: str,
        dimension: int,
    ) -> models.VectorIndexInfo:
        idx_id = f"idx_{embedding_model_id}"
        self.vectors.setdefault(idx_id, {})
        return models.VectorIndexInfo(
            index_id=idx_id,
            workspace_id=workspace_id,
            embedding_model_id=embedding_model_id,
            chunking_version=chunking_version,
            dimension=dimension,
            table_name=f"vec_chunks_{idx_id}",
            is_active=True,
            created_at=datetime.now(),
        )

    def upsert_chunk_vectors(
        self, index_id: str, chunk_vectors: Sequence[tuple[int, Sequence[float]]]
    ) -> None:
        bucket = self.vectors.setdefault(index_id, {})
        for cid, vec in chunk_vectors:
            bucket[cid] = list(vec)

    def get_chunks_missing_vectors(
        self, workspace_id: str, index_id: str
    ) -> list[models.SourceChunk]:
        existing = self.vectors.get(index_id, {})
        missing: list[models.SourceChunk] = []
        for src_id, src in self.sources.items():
            if src.workspace_id == workspace_id and src.status == models.SourceStatus.INDEXED:
                for chunk in self.chunks.get(src_id, []):
                    if chunk.chunk_id is not None and chunk.chunk_id not in existing:
                        missing.append(chunk)
        return missing

    def get_coverage_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        ws_sources = self.list_sources(workspace_id)
        enabled = [s for s in ws_sources if s.enabled]
        indexed = [s for s in enabled if s.status == models.SourceStatus.INDEXED]
        failed = [s for s in enabled if s.status == models.SourceStatus.FAILED]
        total_chunks = sum(len(self.chunks.get(s.source_id, [])) for s in ws_sources)
        return models.DatabaseCoverageSummary(
            workspace_id=workspace_id,
            total_sources=len(ws_sources),
            enabled_sources=len(enabled),
            indexed_enabled_sources=len(indexed),
            pending_enabled_sources=0,
            stale_enabled_sources=0,
            failed_enabled_sources=len(failed),
            total_chunks=total_chunks,
            active_embedding_model_id="emb-1",
            active_vector_index_id="idx_emb-1",
            chat_unlocked=len(indexed) > 0,
            is_complete=len(indexed) == len(enabled) and len(enabled) > 0,
            sources=tuple(ws_sources),
        )


class _StubEmbedder:
    def __init__(self, model_id: str = "emb-1") -> None:
        self._profile = models.EmbeddingProfile(
            model_id=model_id,
            display_name=model_id,
            dimension=3,
            max_tokens=512,
        )

    @property
    def profile(self) -> models.EmbeddingProfile:
        return self._profile

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        return [[0.5, 0.5, 0.0] for _ in texts]


class _StubTxtParser:
    parser_version = "txt-v1"

    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".txt"})

    def parse(
        self,
        path: Path,
        ocr: Any,
        on_page: Any,
        cancel: models.CancelToken,
    ) -> models.ParsedDocument:
        if "broken" in path.name:
            raise ValueError("Corrupt file")
        txt = path.read_text(encoding="utf-8")
        return models.ParsedDocument(
            source_path=path,
            blocks=(
                models.ExtractedBlock(
                    block_index=0,
                    text=txt,
                    span=models.EvidenceSpan(page_number=1, char_start=0, char_end=len(txt)),
                ),
            ),
            total_pages=1,
            parser_version=self.parser_version,
        )


def test_indexing_orchestrator_ignores_locks_isolates_failures_and_rebuilds_vectors(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "~$temp.docx").write_text("lock", encoding="utf-8")
    (docs_dir / "valid.txt").write_text(
        "Бюджет проекта 2026 года равен 15 млн руб.",
        encoding="utf-8",
    )
    (docs_dir / "valid2.txt").write_text(
        "Срок сдачи второго этапа — 01.10.2026.",
        encoding="utf-8",
    )
    (docs_dir / "broken.txt").write_text("bad", encoding="utf-8")

    ws = models.Workspace(
        workspace_id="ws-1",
        name="WS",
        mode=models.WorkspaceMode.CUSTOM_FOLDER,
        root_path=docs_dir,
        db_path=tmp_path / "ws.db",
        created_at=datetime.now(),
    )
    store = _InMemoryStore()
    probe = _FakeHardwareProbe()
    mgr = lifecycle.DefaultModelLifecycleManager(probe)
    orch = indexing.IndexingOrchestrator(
        store=store,  # type: ignore[arg-type]
        parsers=[_StubTxtParser()],
        lifecycle_mgr=mgr,
    )
    events: list[models.IndexingProgressEvent] = []
    summary = orch.index_workspace(
        ws,
        _StubEmbedder("emb-1"),
        on_progress=events.append,
        max_workers=2,
    )

    # ~$temp.docx ignored, broken.txt isolated as FAILED, valid.txt + valid2.txt INDEXED
    assert summary.total_sources == 3
    assert summary.indexed_enabled_sources == 2
    assert summary.failed_enabled_sources == 1
    assert summary.chat_unlocked is True
    assert any(e.stage == "completed" and e.percent == 100.0 for e in events)
    assert any(e.stage == "failed" for e in events)
    # indexed_count must never regress back to 0 once at least one file has completed
    seen_positive = False
    for ev in events:
        if ev.indexed_count > 0:
            seen_positive = True
        elif seen_positive:
            raise AssertionError(f"indexed_count regressed to 0 on event {ev}")

    # Switching embedder rebuilds vectors from Layer-1 chunks without re-parsing
    rebuilt = orch.rebuild_missing_vectors(ws, _StubEmbedder("emb-2"))
    assert rebuilt == 2
    assert len(store.vectors["idx_emb-2"]) == 2


def test_model_manager_presets_registration_and_rebuild_warning(tmp_path: Path) -> None:
    core_cfg = core_config.CoreConfig(paths=core_config.CorePathsConfig.from_root(tmp_path))
    adapters_cfg = adapters_config.AdaptersConfig.from_core(core_cfg)
    probe = _FakeHardwareProbe()
    mgr = lifecycle.DefaultModelLifecycleManager(probe)

    class _FakeDL:
        def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
            return "owner/repo", None

        def list_gguf_files(
            self, repo_id: str, hf_token: str | None = None
        ) -> list[models.HFRepoFile]:
            return [
                models.HFRepoFile(
                    "m-Q4_K_M.gguf",
                    "Q4_K_M",
                    1024 * 1024,
                    shard_filenames=("m-Q4_K_M.gguf",),
                )
            ]

        def download_model(self, *args: Any, **kwargs: Any) -> Path:
            p = tmp_path / "m-Q4_K_M.gguf"
            p.write_bytes(b"GGUF")
            return p

    svc = model_manager.ModelManagerService(
        adapters_cfg=adapters_cfg,
        hardware_probe=probe,
        downloader=_FakeDL(),
        lifecycle_mgr=mgr,
    )
    assert svc.get_llm_profile("gemma-4-e4b-q4_k_m").quantization == "Q4_K_M"
    assert svc.get_embedding_profile("embeddinggemma-2-q8_0").dimension == 768

    custom_gguf = tmp_path / "custom-emb-Q8_0.gguf"
    custom_gguf.write_bytes(b"GGUF")
    reg = svc.register_custom_gguf(custom_gguf, models.ModelRole.EMBEDDING, dimension=384)
    emb_prof = svc.get_embedding_profile(reg.model_id)
    assert emb_prof.is_calibrated is False
    assert emb_prof.query_prefix == ""
    assert emb_prof.dimension == 384

    # FP16 custom EmbeddingGemma must be rejected
    bad_fp16 = tmp_path / "embeddinggemma-2-FP16.gguf"
    bad_fp16.write_bytes(b"GGUF")
    with pytest.raises(Exception, match="FP16"):
        svc.register_custom_gguf(bad_fp16, models.ModelRole.EMBEDDING)

    warn = svc.build_rebuild_warning(
        "embeddinggemma-2-q8_0", reg.model_id, has_indexed_sources=True
    )
    assert warn is not None
    assert svc.build_rebuild_warning("a", "a", has_indexed_sources=True) is None

    # Custom registered profiles persist across ModelManagerService restarts
    svc_reloaded = model_manager.ModelManagerService(
        adapters_cfg=adapters_cfg,
        hardware_probe=probe,
        downloader=_FakeDL(),
        lifecycle_mgr=mgr,
    )
    reloaded_emb = svc_reloaded.get_embedding_profile(reg.model_id)
    assert reloaded_emb.dimension == 384
    assert reloaded_emb.is_calibrated is False

    emb_rt = svc_reloaded.build_embedding_runtime_config(reloaded_emb)
    assert emb_rt.is_embedding_server is True
    assert emb_rt.threads == 6


def test_indexing_embedding_batching_upsert_buffering_and_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = app_config.IndexingConfig(
        vector_upsert_batch_size=4,
        embedding_log_interval_s=60.0,
        slow_embedding_batch_warn_ms=0.0,
    )
    assert cfg.vector_upsert_batch_size == 4
    default_cfg = app_config.IndexingConfig()
    assert default_cfg.vector_upsert_batch_size == 64
    assert default_cfg.embedding_log_interval_s == 15.0
    assert default_cfg.slow_embedding_batch_warn_ms == 10000.0

    default_ev = models.IndexingProgressEvent("ws", "src", "f.txt", "embedding")
    assert default_ev.processed_chunks == 0
    assert default_ev.total_chunks == 0

    docs_dir = tmp_path / "docs_batch"
    docs_dir.mkdir()
    # 5 separate paragraphs -> force 5 chunks via a stub chunker
    (docs_dir / "multi.txt").write_text("chunk1\nchunk2\nchunk3\nchunk4\nchunk5", encoding="utf-8")

    ws = models.Workspace(
        workspace_id="ws-batch",
        name="WS Batch",
        mode=models.WorkspaceMode.CUSTOM_FOLDER,
        root_path=docs_dir,
        db_path=tmp_path / "ws_batch.db",
        created_at=datetime.now(),
    )

    class _TrackingStore(_InMemoryStore):
        def __init__(self) -> None:
            super().__init__()
            self.upsert_sizes: list[int] = []

        def upsert_chunk_vectors(
            self, index_id: str, chunk_vectors: Sequence[tuple[int, Sequence[float]]]
        ) -> None:
            self.upsert_sizes.append(len(chunk_vectors))
            super().upsert_chunk_vectors(index_id, chunk_vectors)

    class _FiveChunker:
        class _Cfg:
            chunking_version = "v-test"

        config = _Cfg()

        def chunk_blocks(
            self,
            blocks: Sequence[models.ExtractedBlock],
            source_id: str,
            workspace_id: str,
            source_name: str,
            relative_path: str,
        ) -> list[models.SourceChunk]:
            return [
                models.SourceChunk(
                    chunk_id=None,
                    source_id=source_id,
                    workspace_id=workspace_id,
                    chunk_index=idx,
                    text=f"chunk {idx}",
                    span=models.EvidenceSpan(page_number=1, char_start=0, char_end=7),
                    chunking_version="v-test",
                    source_name=source_name,
                    relative_path=relative_path,
                )
                for idx in range(5)
            ]

    class _PreferredBatchEmbedder(_StubEmbedder):
        preferred_batch_size = 2

        def __init__(self) -> None:
            super().__init__("emb-pref")
            self.calls: list[tuple[int, int]] = []

        def embed_documents(
            self, texts: Sequence[str], batch_size: int = 16
        ) -> list[list[float]]:
            self.calls.append((len(texts), batch_size))
            return [[0.1, 0.2, 0.3] for _ in texts]

    store = _TrackingStore()
    probe = _FakeHardwareProbe()
    mgr = lifecycle.DefaultModelLifecycleManager(probe)
    orch = indexing.IndexingOrchestrator(
        store=store,  # type: ignore[arg-type]
        parsers=[_StubTxtParser()],
        lifecycle_mgr=mgr,
        text_chunker=_FiveChunker(),  # type: ignore[arg-type]
        indexing_cfg=cfg,
    )
    embedder = _PreferredBatchEmbedder()
    events: list[models.IndexingProgressEvent] = []

    with caplog.at_level(logging.DEBUG, logger="aisearch.application.indexing"):
        summary = orch.index_workspace(ws, embedder, on_progress=events.append)

    assert summary.indexed_enabled_sources == 1
    assert embedder.calls == [(2, 2), (2, 2), (1, 2)]
    assert store.upsert_sizes == [4, 1]

    emb_events = [e for e in events if e.stage == "embedding"]
    actual_emb_progress = [
        (e.processed_chunks, e.total_chunks, e.current_page, e.total_pages)
        for e in emb_events
    ]
    assert actual_emb_progress == [
        (0, 5, 0, 0),
        (2, 5, 0, 0),
        (4, 5, 0, 0),
        (5, 5, 0, 0),
    ]

    emb_debug = [
        r
        for r in caplog.records
        if r.levelno == logging.DEBUG and "Embedding batch" in r.message
    ]
    emb_info = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO and "Embedding progress" in r.message
    ]
    emb_warn = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "Slow embedding batch" in r.message
    ]
    assert len(emb_debug) == 3
    assert len(emb_info) == 2  # first and last batch only (interval=60s)
    assert len(emb_warn) == 3  # slow_embedding_batch_warn_ms=0.0


def test_rebuild_missing_vectors_flushes_on_cancel_and_excludes_wait_from_batch_ms(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    docs_dir = tmp_path / "docs_rebuild"
    docs_dir.mkdir()
    file_path = docs_dir / "doc.txt"
    file_path.write_text("hello", encoding="utf-8")

    ws = models.Workspace(
        workspace_id="ws-rebuild",
        name="WS Rebuild",
        mode=models.WorkspaceMode.CUSTOM_FOLDER,
        root_path=docs_dir,
        db_path=tmp_path / "ws_rebuild.db",
        created_at=datetime.now(),
    )
    store = _InMemoryStore()
    store.upsert_source(
        models.SourceDocument(
            source_id="src-1",
            workspace_id="ws-rebuild",
            file_path=file_path,
            relative_path="doc.txt",
            file_name="doc.txt",
            extension=".txt",
            size_bytes=5,
            mtime_ns=1,
            file_sha256="a" * 64,
            enabled=True,
            status=models.SourceStatus.INDEXED,
        )
    )
    store.save_chunks(
        "src-1",
        "ws-rebuild",
        [
            models.SourceChunk(
                chunk_id=None,
                source_id="src-1",
                workspace_id="ws-rebuild",
                chunk_index=i,
                text=f"c{i}",
                span=models.EvidenceSpan(page_number=1, char_start=0, char_end=2),
                chunking_version="v1",
            )
            for i in range(4)
        ],
    )

    class _SlowWaitLifecycle(lifecycle.DefaultModelLifecycleManager):
        def wait_if_chat_active(self, cancel: models.CancelToken | None = None) -> None:
            super().wait_if_chat_active(cancel)
            time.sleep(0.05)

    cancel = models.CancelToken()

    class _CancellingEmbedder(_StubEmbedder):
        preferred_batch_size = 2

        def __init__(self) -> None:
            super().__init__("emb-cancel")
            self.call_count = 0

        def embed_documents(
            self, texts: Sequence[str], batch_size: int = 16
        ) -> list[list[float]]:
            self.call_count += 1
            cancel.cancel()
            return [[0.2, 0.3, 0.4] for _ in texts]

    cfg = app_config.IndexingConfig(
        vector_upsert_batch_size=64,
        slow_embedding_batch_warn_ms=35.0,
    )
    mgr = _SlowWaitLifecycle(_FakeHardwareProbe())
    orch = indexing.IndexingOrchestrator(
        store=store,  # type: ignore[arg-type]
        parsers=[_StubTxtParser()],
        lifecycle_mgr=mgr,
        indexing_cfg=cfg,
    )

    with (
        caplog.at_level(logging.DEBUG, logger="aisearch.application.indexing"),
        pytest.raises(models.OperationCancelledError),
    ):
        orch.rebuild_missing_vectors(ws, _CancellingEmbedder(), cancel=cancel)

    # First batch (2 pairs < vector_upsert_batch_size=64) must be flushed in finally on cancel
    assert len(store.vectors["idx_emb-cancel"]) == 2
    # Wait duration (50ms) happened before lock/timer, so slow_embedding_batch_warn_ms did not fire
    assert not any(
        r.levelno == logging.WARNING and "Slow embedding batch" in r.message
        for r in caplog.records
    )


def test_model_manager_passes_physical_cores_and_syncs_llama_server_config(
    tmp_path: Path,
) -> None:
    core_cfg = core_config.CoreConfig(paths=core_config.CorePathsConfig.from_root(tmp_path))
    custom_bin = tmp_path / "custom-llama-server.exe"
    custom_bin.write_bytes(b"EXE")
    custom_llama_cfg = adapters_config.LlamaServerConfig(
        explicit_binary_path=custom_bin,
        default_n_ctx=8192,
        cache_type_k="q4_0",
        startup_timeout_s=75.0,
        shutdown_timeout_s=9.0,
        health_poll_interval_s=0.15,
        request_timeout_s=240.0,
        stdout_ring_buffer_lines=350,
        default_flash_attn="off",
        default_batch_size=1536,
        default_ubatch_size=768,
        embedding_ubatch_size=1536,
        embedding_parallel_slots=3,
        default_reasoning_budget=256,
        default_reasoning_budget_message="Done thinking.",
    )
    adapters_cfg = adapters_config.AdaptersConfig(
        paths=core_cfg.paths,
        llama_server=custom_llama_cfg,
        llm_presets=adapters_config.build_llm_presets(paths=core_cfg.paths),
        embedding_presets=adapters_config.build_embedding_presets(paths=core_cfg.paths),
    )
    probe = _FakeHardwareProbe()
    mgr = lifecycle.DefaultModelLifecycleManager(probe)

    class _NoopDL:
        def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
            return "owner/repo", None

        def list_gguf_files(
            self, repo_id: str, hf_token: str | None = None
        ) -> list[models.HFRepoFile]:
            return []

        def download_model(self, *args: Any, **kwargs: Any) -> Path:
            return tmp_path / "unused.gguf"

    svc = model_manager.ModelManagerService(
        adapters_cfg=adapters_cfg,
        hardware_probe=probe,
        downloader=_NoopDL(),
        lifecycle_mgr=mgr,
    )

    # FastEmbedOnnxProvider receives threads=max(1, hw.physical_cores)
    e5_profile = svc.get_embedding_profile("multilingual-e5-small")
    fastembed_provider = svc.create_embedding_provider(e5_profile)
    assert isinstance(fastembed_provider, fastembed_onnx.FastEmbedOnnxProvider)
    assert fastembed_provider._threads == 6

    # OnnxMultimodalGemmaEmbedder receives threads=max(1, hw.physical_cores) when ONNX files exist
    onnx_profile = svc.get_embedding_profile("embeddinggemma-2-onnx-multimodal")
    assert onnx_profile.model_profile is not None
    onnx_dir = onnx_profile.model_profile.local_path
    assert onnx_dir is not None

    # Fallback ONNX -> GGUF also receives synced LlamaServerConfig
    gguf_profile = svc.get_embedding_profile("embeddinggemma-2-q8_0")
    assert gguf_profile.model_profile is not None
    assert gguf_profile.model_profile.local_path is not None
    gguf_profile.model_profile.local_path.parent.mkdir(parents=True, exist_ok=True)
    gguf_profile.model_profile.local_path.write_bytes(b"GGUF")
    fallback_provider = svc.create_embedding_provider(onnx_profile)
    assert isinstance(fallback_provider, llama_embedder.LlamaServerEmbeddingProvider)

    (onnx_dir / "onnx").mkdir(parents=True, exist_ok=True)
    (onnx_dir / "onnx" / "model_quantized.onnx").write_bytes(b"ONNX")
    (onnx_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    onnx_provider = svc.create_embedding_provider(onnx_profile)
    assert isinstance(onnx_provider, onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder)
    assert onnx_provider._threads == 6

    # LlamaServerEmbeddingProvider and ApplicationFacade share the exact synced LlamaServerConfig
    gguf_provider = svc.create_embedding_provider(gguf_profile)
    assert isinstance(gguf_provider, llama_embedder.LlamaServerEmbeddingProvider)

    app = facade.ApplicationFacade.create_default(
        root_dir=tmp_path,
        core_cfg=core_cfg,
        adapters_cfg=adapters_cfg,
    )
    try:
        assert isinstance(app._llm, llama_server.LlamaServerLLMProvider)
        llm_cfg = app._llm._server._cfg
        emb_cfg = gguf_provider._server_cfg
        assert fallback_provider._server_cfg == llm_cfg
        assert emb_cfg == llm_cfg
        assert emb_cfg.explicit_binary_path == custom_bin
        assert emb_cfg.default_n_ctx == 8192
        assert emb_cfg.default_kv_cache_type == "q4_0"
        assert emb_cfg.stop_timeout_s == 9.0
        assert emb_cfg.startup_poll_interval_s == 0.15
        assert emb_cfg.http_request_timeout_s == 240.0
        assert emb_cfg.log_ring_buffer_lines == 350
        assert emb_cfg.default_flash_attn == "off"
        assert emb_cfg.default_batch_size == 1536
        assert emb_cfg.default_ubatch_size == 768
        assert emb_cfg.embedding_ubatch_size == 1536
        assert emb_cfg.embedding_parallel_slots == 3
        assert emb_cfg.default_reasoning_budget == 256
        assert emb_cfg.default_reasoning_budget_message == "Done thinking."
    finally:
        app.shutdown()


def test_indexing_uses_preferred_batch_size_for_fastembed_and_onnx_gemma(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    import numpy as np

    core_cfg = core_config.CoreConfig(paths=core_config.CorePathsConfig.from_root(tmp_path))
    adapters_cfg = adapters_config.AdaptersConfig.from_core(core_cfg)
    probe = _FakeHardwareProbe()
    mgr = lifecycle.DefaultModelLifecycleManager(probe)

    class _NoopDL:
        def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
            return "owner/repo", None

        def list_gguf_files(
            self, repo_id: str, hf_token: str | None = None
        ) -> list[models.HFRepoFile]:
            return []

        def download_model(self, *args: Any, **kwargs: Any) -> Path:
            return tmp_path / "unused.gguf"

    svc = model_manager.ModelManagerService(
        adapters_cfg=adapters_cfg,
        hardware_probe=probe,
        downloader=_NoopDL(),
        lifecycle_mgr=mgr,
    )

    # 1) FastEmbedOnnxProvider uses preferred_batch_size=32 during indexing
    fastembed_calls: list[tuple[int, int]] = []
    fastembed_init_kwargs: list[dict[str, Any]] = []

    class _FakeTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            fastembed_init_kwargs.append(kwargs)

        def embed(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            fastembed_calls.append((len(texts), batch_size))
            return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=_FakeTextEmbedding))
    fastembed_provider = svc.create_embedding_provider(
        svc.get_embedding_profile("multilingual-e5-small")
    )
    assert fastembed_provider.preferred_batch_size == 32  # type: ignore[attr-defined]

    # 2) OnnxMultimodalGemmaEmbedder uses preferred_batch_size=24 during indexing
    onnx_profile = svc.get_embedding_profile("embeddinggemma-2-onnx-multimodal")
    assert onnx_profile.model_profile is not None
    onnx_dir = onnx_profile.model_profile.local_path
    assert onnx_dir is not None
    (onnx_dir / "onnx").mkdir(parents=True, exist_ok=True)
    (onnx_dir / "onnx" / "model_quantized.onnx").write_bytes(b"ONNX")
    (onnx_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    onnx_session_threads: list[int] = []
    onnx_batch_sizes: list[int] = []

    class _FakeTokenizer:
        def encode(self, text: str) -> SimpleNamespace:
            return SimpleNamespace(ids=[2, 10, 11, 1])

    class _FakeTextSession:
        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="sentence_embedding")]

        def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            n = int(feed["input_ids"].shape[0])
            onnx_batch_sizes.append(n)
            out = np.zeros((n, onnx_profile.dimension), dtype=np.float32)
            out[:, 0] = 1.0
            return [out]

    def _fake_session_factory(_p: Path, threads: int, _prov: str) -> _FakeTextSession:
        onnx_session_threads.append(threads)
        return _FakeTextSession()

    monkeypatch.setattr(
        onnx_multimodal_gemma,
        "_default_tokenizer_loader",
        lambda _p: _FakeTokenizer(),
    )
    monkeypatch.setattr(
        onnx_multimodal_gemma,
        "_default_session_factory",
        _fake_session_factory,
    )
    onnx_provider = svc.create_embedding_provider(onnx_profile)
    assert onnx_provider.preferred_batch_size == 24  # type: ignore[attr-defined]

    class _NChunker:
        def __init__(self, count: int) -> None:
            self._count = count

        class _Cfg:
            chunking_version = "v-n"

        config = _Cfg()

        def chunk_blocks(
            self,
            blocks: Sequence[models.ExtractedBlock],
            source_id: str,
            workspace_id: str,
            source_name: str,
            relative_path: str,
        ) -> list[models.SourceChunk]:
            return [
                models.SourceChunk(
                    chunk_id=None,
                    source_id=source_id,
                    workspace_id=workspace_id,
                    chunk_index=idx,
                    text=f"chunk {idx}",
                    span=models.EvidenceSpan(page_number=1, char_start=0, char_end=7),
                    chunking_version="v-n",
                    source_name=source_name,
                    relative_path=relative_path,
                )
                for idx in range(self._count)
            ]

    docs_dir = tmp_path / "docs_pref_batch"
    docs_dir.mkdir()
    (docs_dir / "doc.txt").write_text("hello", encoding="utf-8")

    # IndexingConfig.embedding_batch_size is 16, but providers override it via preferred_batch_size
    ws_fe = models.Workspace(
        workspace_id="ws-fe",
        name="WS FE",
        mode=models.WorkspaceMode.CUSTOM_FOLDER,
        root_path=docs_dir,
        db_path=tmp_path / "ws_fe.db",
        created_at=datetime.now(),
    )
    orch_fe = indexing.IndexingOrchestrator(
        store=_InMemoryStore(),  # type: ignore[arg-type]
        parsers=[_StubTxtParser()],
        lifecycle_mgr=mgr,
        text_chunker=_NChunker(35),  # type: ignore[arg-type]
    )
    orch_fe.index_workspace(ws_fe, fastembed_provider)
    assert fastembed_init_kwargs[0]["threads"] == 6
    assert fastembed_calls == [(32, 32), (3, 32)]

    ws_onnx = models.Workspace(
        workspace_id="ws-onnx",
        name="WS ONNX",
        mode=models.WorkspaceMode.CUSTOM_FOLDER,
        root_path=docs_dir,
        db_path=tmp_path / "ws_onnx.db",
        created_at=datetime.now(),
    )
    orch_onnx = indexing.IndexingOrchestrator(
        store=_InMemoryStore(),  # type: ignore[arg-type]
        parsers=[_StubTxtParser()],
        lifecycle_mgr=mgr,
        text_chunker=_NChunker(28),  # type: ignore[arg-type]
    )
    orch_onnx.index_workspace(ws_onnx, onnx_provider)
    assert onnx_session_threads == [6]
    assert onnx_batch_sizes == [24, 4]
