"""End-to-end integration tests for ApplicationFacade with real SQLite, parsers, and traces."""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

import docx
import openpyxl
import pymupdf
import pytest

from aisearch.adapters import config as adapters_config
from aisearch.adapters.parsers import office_text, pdf_pymupdf
from aisearch.adapters.storage import sqlite_store
from aisearch.adapters.telemetry import trace_logger
from aisearch.application import facade
from aisearch.core import config as core_config
from aisearch.domain import models

_CHUNK_HEADER_RE = re.compile(
    r"\[(\d+)\]\s+Источник:[^\n]*\n(.*?)(?=\n\n---\n\n|\n\nВопрос|\Z)",
    re.S,
)

_TOPIC_KEYWORDS: tuple[tuple[str, ...], ...] = (
    ("бюджет", "1500000", "альфа", "alpha", "политика"),
    ("договор", "поставка", "аванс", "500000", "оборудование"),
    ("смета", "сервер", "450000", "cpu", "график"),
    ("архитектура", "поисковая", "система", "инструкция", "локальн", "architecture", "retrieval"),
)


class _StubEmbeddingProvider:
    """Deterministic L2-normalized embedding stub supporting arbitrary dimensions."""

    def __init__(self, embedding_profile: models.EmbeddingProfile) -> None:
        self._profile = embedding_profile
        self.started = False
        self.stopped = False

    @property
    def profile(self) -> models.EmbeddingProfile:
        return self._profile

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        _ = batch_size
        return [self._encode(text) for text in texts]

    def _encode(self, text: str) -> list[float]:
        dim = self._profile.dimension
        vec = [0.0] * dim
        lowered = text.lower()
        matched_any = False
        for bucket_idx, keywords in enumerate(_TOPIC_KEYWORDS):
            hits = sum(1 for kw in keywords if kw in lowered)
            if hits > 0:
                vec[bucket_idx % dim] += float(hits)
                matched_any = True
        if not matched_any:
            vec[min(4, dim - 1)] = 1.0
        norm = math.sqrt(sum(val * val for val in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [val / norm for val in vec]


class _StubLLMProvider:
    """Deterministic streaming LLM stub that cites the first retrieved chunk ID."""

    def __init__(self, fail_message: str | None = None) -> None:
        self._running = False
        self._active_model_id: str | None = None
        self.start_calls: list[str] = []
        self.stop_calls = 0
        self.fail_message = fail_message

    def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
        _ = runtime_cfg
        self._running = True
        self._active_model_id = model.model_id
        self.start_calls.append(model.model_id)

    def stop(self) -> None:
        self._running = False
        self._active_model_id = None
        self.stop_calls += 1

    def is_running(self) -> bool:
        return self._running

    def active_model_id(self) -> str | None:
        return self._active_model_id

    def stream_generate(
        self,
        messages: Sequence[models.ChatMessage],
        gen_cfg: models.GenerationConfig,
        cancel: models.CancelToken,
    ) -> Iterator[models.TokenDelta]:
        _ = gen_cfg
        cancel.raise_if_cancelled()
        if self.fail_message is not None:
            raise RuntimeError(self.fail_message)

        user_prompt = messages[-1].content
        match = _CHUNK_HEADER_RE.search(user_prompt)
        if match is None:
            yield models.TokenDelta(
                text="Нет данных для ответа.",
                is_finished=True,
                finish_reason="stop",
                completion_tokens=4,
            )
            return

        chunk_id = match.group(1)
        body = match.group(2).strip()
        lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("[")]
        fact_line = (lines[0] if lines else body).rstrip(".")
        answer = f"По данным документа: {fact_line} [{chunk_id}]."
        mid = max(1, len(answer) // 2)
        yield models.TokenDelta(text=answer[:mid], is_finished=False)
        yield models.TokenDelta(
            text=answer[mid:],
            is_finished=True,
            finish_reason="stop",
            prompt_tokens=32,
            completion_tokens=max(1, len(answer.split())),
        )


def _create_sample_documents(folder: Path) -> dict[str, Path]:
    """Create real .txt, .docx, .xlsx, and native .pdf files in folder."""
    txt_path = folder / "policy.txt"
    txt_path.write_text(
        "Бюджет проекта Альфа на 2026 год составляет 1500000 рублей.\n"
        "Срок завершения программы — 2026-12-31.",
        encoding="utf-8",
    )

    doc = docx.Document()
    doc.add_heading("Раздел 1. Финансовые условия", level=1)
    doc.add_paragraph("Поставка оборудования по договору выполняется за 14 дней.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Этап"
    table.cell(0, 1).text = "Сумма"
    table.cell(1, 0).text = "Аванс"
    table.cell(1, 1).text = "500000 руб."
    docx_path = folder / "contract.docx"
    doc.save(str(docx_path))

    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Смета"
    ws.append(["Статья", "Бюджет", "Валюта"])
    ws.append(["Сервер CPU", 450000, "RUB"])
    xlsx_path = folder / "budget.xlsx"
    wb.save(str(xlsx_path))

    pdf_path = folder / "architecture.pdf"
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "Local search system architecture uses hybrid BM25 and vector retrieval "
        "without external cloud calls.",
    )
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    return {
        "txt": txt_path,
        "docx": docx_path,
        "xlsx": xlsx_path,
        "pdf": pdf_path,
    }


def _wire_stub_embedder(
    app: facade.ApplicationFacade,
    monkeypatch: pytest.MonkeyPatch,
) -> list[_StubEmbeddingProvider]:
    """Patch ModelManagerService.create_embedding_provider to return stub embedders."""
    created: list[_StubEmbeddingProvider] = []

    def _factory(
        embedding_profile: models.EmbeddingProfile,
        runtime_cfg: models.LLMRuntimeConfig | None = None,
    ) -> _StubEmbeddingProvider:
        _ = runtime_cfg
        stub = _StubEmbeddingProvider(embedding_profile)
        created.append(stub)
        return stub

    monkeypatch.setattr(app._models, "create_embedding_provider", _factory)
    return created


def test_facade_create_default_wiring_and_workspaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_llm = _StubLLMProvider()
    app = facade.ApplicationFacade.create_default(root_dir=tmp_path, llm_provider=stub_llm)
    _ = _wire_stub_embedder(app, monkeypatch)

    try:
        assert (tmp_path / "data" / "global_docs").is_dir()
        assert (tmp_path / "data" / "workspaces").is_dir()
        assert (tmp_path / "data" / "models" / "llm").is_dir()
        assert (tmp_path / "data" / "models" / "embeddings").is_dir()
        assert (tmp_path / "data" / "models" / "ocr").is_dir()

        assert isinstance(app._store, sqlite_store.SQLiteKnowledgeStore)
        assert isinstance(app._trace_logger, trace_logger.JsonlTraceLogger)
        assert app.lifecycle_manager.current_phase() == models.Phase.IDLE

        parser_types = {type(p) for p in app._indexing._parsers_by_ext.values()}
        assert pdf_pymupdf.PyMuPDFParser in parser_types
        assert office_text.DocxParser in parser_types
        assert office_text.XlsxParser in parser_types
        assert office_text.PlainTextParser in parser_types

        hw = app.get_hardware_info()
        assert hw.total_ram_mb > 0
        assert hw.physical_cores >= 1

        llm_presets = app.list_llm_presets()
        emb_presets = app.list_embedding_presets()
        assert any(p.model_id == "gemma-4-e4b-q4_k_m" for p in llm_presets)
        assert any(p.model_id == "embeddinggemma-2-q8_0" for p in emb_presets)

        rep_llm = app.check_model_compatibility("gemma-4-e2b-q4_k_m", role=models.ModelRole.LLM)
        rep_emb = app.check_model_compatibility(
            "embeddinggemma-2-q8_0",
            role=models.ModelRole.EMBEDDING,
        )
        rep_obj = app.check_model_compatibility(llm_presets[0])
        assert isinstance(rep_llm.is_compatible, bool)
        assert isinstance(rep_emb.is_compatible, bool)
        assert isinstance(rep_obj.is_compatible, bool)

        global_ws = app.init_global_workspace()
        assert global_ws.workspace_id == core_config.DEFAULT_WORKSPACE_ID
        assert app.init_global_workspace().workspace_id == global_ws.workspace_id
        assert app.get_workspace(global_ws.workspace_id) == global_ws
        assert app.list_sources(core_config.DEFAULT_WORKSPACE_ID) == []

        custom_dir = tmp_path / "custom_docs"
        custom_dir.mkdir()
        custom_ws = app.open_custom_workspace(custom_dir, name="Проект Альфа")
        assert custom_ws.mode == models.WorkspaceMode.CUSTOM_FOLDER
        assert custom_ws.name == "Проект Альфа"
        assert app.open_custom_workspace(custom_dir).workspace_id == custom_ws.workspace_id

        all_ws = app.list_workspaces()
        assert {w.workspace_id for w in all_ws} == {
            global_ws.workspace_id,
            custom_ws.workspace_id,
        }

        with pytest.raises(NotADirectoryError):
            app.open_custom_workspace(tmp_path / "missing_folder")

        with pytest.raises(KeyError):
            app.list_sources("ws-nonexistent")
    finally:
        app.shutdown()


def test_facade_e2e_indexing_toggle_rag_traces_and_model_switching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_llm = _StubLLMProvider()
    app = facade.ApplicationFacade.create_default(root_dir=tmp_path, llm_provider=stub_llm)
    embedders = _wire_stub_embedder(app, monkeypatch)

    try:
        docs_dir = tmp_path / "project_docs"
        docs_dir.mkdir()
        _create_sample_documents(docs_dir)

        ws = app.open_custom_workspace(docs_dir, name="E2E Workspace")

        scanned = app.scan_sources(ws.workspace_id)
        assert len(scanned) == 4
        assert all(src.status == models.SourceStatus.NEW for src in scanned)
        assert len(app.list_sources(ws.workspace_id)) == 4

        progress_events: list[models.IndexingProgressEvent] = []
        summary = app.index_workspace(ws.workspace_id, on_progress=progress_events.append)
        assert summary.total_sources == 4
        assert summary.enabled_sources == 4
        assert summary.indexed_enabled_sources == 4
        assert summary.failed_enabled_sources == 0
        assert summary.chat_unlocked is True
        assert summary.is_complete is True
        assert summary.total_chunks >= 4
        assert any(ev.stage == "completed" for ev in progress_events)

        db_summary = app.get_db_summary(ws.workspace_id)
        assert db_summary.indexed_enabled_sources == 4
        assert db_summary.active_embedding_model_id == "embeddinggemma-2-q8_0"

        # Synchronous ask() with verified citation
        resp = app.ask(ws.workspace_id, "Какой бюджет проекта Альфа на 2026 год?")
        assert resp.decision == models.AbstentionDecision.ANSWER
        assert resp.verification is not None
        assert resp.verification.verdict == models.VerificationVerdict.VERIFIED
        assert resp.candidates
        assert "1500000" in resp.answer_text
        assert resp.trace_id
        assert stub_llm.start_calls == ["gemma-4-e4b-q4_k_m"]

        first_cid = resp.candidates[0].chunk.chunk_id
        assert first_cid is not None
        preview = app.get_chunk_preview(first_cid)
        assert preview is not None
        assert preview.chunk_id == first_cid
        assert app.get_chunk_preview(999999) is None

        # Verify trace persisted and readable via facade
        loaded_trace = app.get_trace(resp.trace_id)
        assert loaded_trace is not None
        assert loaded_trace.trace_id == resp.trace_id
        assert loaded_trace.workspace_id == ws.workspace_id
        assert loaded_trace.verification_result is not None
        assert loaded_trace.verification_result.verdict == models.VerificationVerdict.VERIFIED

        # Streaming stream_ask() against XLSX source
        stream_events = list(
            app.stream_ask(ws.workspace_id, "Сколько стоит Сервер CPU в смете?")
        )
        event_types = [ev.event_type for ev in stream_events]
        assert event_types[0] == "status"
        assert "token" in event_types
        assert event_types[-1] == "verification"
        final_ev = stream_events[-1]
        assert final_ev.verification is not None
        assert final_ev.verification.verdict == models.VerificationVerdict.VERIFIED
        assert "450000" in final_ev.text
        assert final_ev.trace_id is not None

        recent_traces = app.list_recent_traces(limit=10)
        assert len(recent_traces) >= 2
        assert recent_traces[0].trace_id == final_ev.trace_id
        assert recent_traces[1].trace_id == resp.trace_id

        # Verify DOCX and PDF parsed chunks are searchable with evidence spans
        docx_resp = app.ask(
            ws.workspace_id,
            "За сколько дней выполняется поставка оборудования по договору?",
        )
        assert docx_resp.decision == models.AbstentionDecision.ANSWER
        assert docx_resp.candidates[0].chunk.source_name == "contract.docx"
        assert docx_resp.candidates[0].chunk.span.section_title == "Раздел 1. Финансовые условия"

        pdf_resp = app.ask(ws.workspace_id, "What does local search architecture use?")
        assert pdf_resp.decision == models.AbstentionDecision.ANSWER
        assert pdf_resp.candidates[0].chunk.source_name == "architecture.pdf"
        assert pdf_resp.candidates[0].chunk.span.page_number == 1

        # toggle_source off/on must immediately affect search results without re-indexing
        policy_src = next(s for s in db_summary.sources if s.file_name == "policy.txt")
        disabled = app.toggle_source(policy_src.source_id, enabled=False)
        assert disabled.enabled is False
        assert app.get_db_summary(ws.workspace_id).enabled_sources == 3

        abstained = app.ask(ws.workspace_id, "Какой бюджет проекта Альфа на 2026 год?")
        assert abstained.decision == models.AbstentionDecision.ABSTAIN
        assert all(c.chunk.source_id != policy_src.source_id for c in abstained.candidates)

        reenabled = app.toggle_source(policy_src.source_id, enabled=True)
        assert reenabled.enabled is True
        restored = app.ask(ws.workspace_id, "Какой бюджет проекта Альфа на 2026 год?")
        assert restored.decision == models.AbstentionDecision.ANSWER
        assert restored.verification is not None
        assert restored.verification.verdict == models.VerificationVerdict.VERIFIED

        with pytest.raises(KeyError):
            app.toggle_source("missing-source-id", enabled=False)

        # Switch LLM model & register custom GGUF
        updated_ws = app.select_llm_model(ws.workspace_id, "gemma-4-e2b-q4_k_m")
        assert updated_ws.active_llm_model_id == "gemma-4-e2b-q4_k_m"

        custom_gguf = tmp_path / "custom-emb-Q8_0.gguf"
        custom_gguf.write_bytes(b"GGUF\x00\x00\x00\x00")
        reg_emb = app.register_custom_gguf(
            custom_gguf,
            role=models.ModelRole.EMBEDDING,
            model_id="custom-emb-q8",
            dimension=384,
        )
        assert reg_emb.model_id == "custom-emb-q8"

        # Switch embedding model -> rebuild warning & immediate abstain until reindexed
        switched_ws, warning = app.select_embedding_model(ws.workspace_id, "multilingual-e5-small")
        assert switched_ws.active_embedding_model_id == "multilingual-e5-small"
        assert warning is not None
        assert "multilingual-e5-small" in warning

        _, repeat_warning = app.select_embedding_model(ws.workspace_id, "multilingual-e5-small")
        assert repeat_warning is None

        needs_rebuild = app.ask(ws.workspace_id, "Какой бюджет проекта Альфа на 2026 год?")
        assert needs_rebuild.decision == models.AbstentionDecision.ABSTAIN
        assert "multilingual-e5-small" in needs_rebuild.answer_text

        # Re-index under new embedding model -> second vector index created and active
        rebuilt_summary = app.index_workspace(ws.workspace_id)
        assert rebuilt_summary.indexed_enabled_sources == 4

        indexes_before_prune = app.list_vector_indexes(ws.workspace_id)
        assert len(indexes_before_prune) == 2
        active_indexes = [idx for idx in indexes_before_prune if idx.is_active]
        assert len(active_indexes) == 1
        assert active_indexes[0].embedding_model_id == "multilingual-e5-small"
        assert active_indexes[0].dimension == 384

        after_reindex = app.ask(ws.workspace_id, "Какой бюджет проекта Альфа на 2026 год?")
        assert after_reindex.decision == models.AbstentionDecision.ANSWER
        assert after_reindex.verification is not None
        assert after_reindex.verification.verdict == models.VerificationVerdict.VERIFIED

        pruned = app.prune_inactive_indexes(ws.workspace_id)
        assert pruned == 1
        indexes_after_prune = app.list_vector_indexes(ws.workspace_id)
        assert len(indexes_after_prune) == 1
        assert indexes_after_prune[0].embedding_model_id == "multilingual-e5-small"

        # Verify shutdown stops managed LLM and embedder cleanly
        app.shutdown()
        assert stub_llm.stop_calls >= 1
        assert any(emb.stopped for emb in embedders)
    finally:
        app.shutdown()


def test_jsonl_trace_logger_rotation_queries_and_redacted_diagnostic_bundle(
    tmp_path: Path,
) -> None:
    traces_dir = tmp_path / "traces"
    cfg = adapters_config.TelemetryConfig(
        traces_dir=traces_dir,
        max_file_bytes=420,
        backup_count=2,
    )
    logger = trace_logger.JsonlTraceLogger(telemetry_cfg=cfg)

    chunk = models.SourceChunk(
        chunk_id=7,
        source_id="src-7",
        workspace_id="global",
        chunk_index=0,
        text="Токен доступа hf_SecretChunkToken123456 должен быть скрыт.",
        span=models.EvidenceSpan(page_number=1, char_start=0, char_end=58),
        chunking_version="v1",
        source_name="secrets.txt",
        relative_path="secrets.txt",
    )
    candidate = models.RetrievalCandidate(
        chunk=chunk,
        dense_score=0.91,
        bm25_score=3.5,
        rrf_score=0.032,
        rank_dense=1,
        rank_bm25=1,
    )
    verification = models.CitationCheckResult(
        verdict=models.VerificationVerdict.VERIFIED,
        sentences=(
            models.SentenceVerification(
                sentence_index=0,
                sentence_text="Ответ подтверждён [7].",
                cited_chunk_ids=(7,),
                is_supported=True,
            ),
        ),
        cited_chunk_ids=(7,),
        verified_count=1,
        total_checked_count=1,
    )

    for idx in range(5):
        trace = models.QueryTrace(
            trace_id=f"tr-{idx}",
            timestamp=datetime(2026, 11, 29, 12, 0, idx),
            workspace_id="global",
            query=f"Query {idx} Bearer super_secret_jwt_987654321 and hf_QueryToken123456789",
            active_source_ids=("src-7",),
            coverage=models.CoverageMetadata(1, 1, True),
            embedding_model_id="embeddinggemma-2-q8_0",
            llm_model_id="gemma-4-e4b-q4_k_m",
            is_calibrated=True,
            abstention_decision=models.AbstentionDecision.ANSWER,
            max_dense_score=0.91,
            hard_reject_threshold=0.34,
            answer_floor_threshold=0.50,
            top_candidates=(candidate,),
            verification_result=verification,
            ttft_ms=42.0,
            total_ms=110.0,
            tokens_per_sec=24.0,
            peak_rss_mb=512.0,
        )
        logger.log_query_trace(trace)

    logger.log_ingestion_audit(
        workspace_id="global",
        source_id="src-7",
        event="download_probe",
        details={
            "hf_token": "hf_AuditSecretToken987654",
            "api_key": "my-secret-api-key",
            "headers": {"Authorization": "Bearer secret_header_token_12345"},
            "tags": ("hf_TupleSecretToken123456", "safe"),
            "empty_token": "",
        },
    )

    # Rotation must have created .jsonl.1 and .jsonl.2 backups
    trace_file = traces_dir / cfg.trace_filename
    assert trace_file.is_file()
    assert Path(f"{trace_file}.1").is_file()
    assert Path(f"{trace_file}.2").is_file()

    # Append a malformed line to ensure resilient parsing
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write("not-valid-json\n")
        fh.write(json.dumps(["not", "a", "dict"]) + "\n")

    assert logger.list_recent_traces(limit=0) == []
    assert [t.trace_id for t in logger.list_recent_traces(limit=2)] == ["tr-4", "tr-3"]
    recent = logger.list_recent_traces(limit=10)
    assert [t.trace_id for t in recent[:3]] == ["tr-4", "tr-3", "tr-2"]

    # Retrieve trace from rotated backup file
    found_rotated = logger.get_query_trace("tr-2")
    assert found_rotated is not None
    assert found_rotated.trace_id == "tr-2"
    assert "hf_QueryToken123456789" not in found_rotated.query
    assert "super_secret_jwt_987654321" not in found_rotated.query
    assert "[REDACTED]" in found_rotated.query
    assert logger.get_query_trace("tr-does-not-exist") is None

    # Export diagnostic ZIP and verify secret redaction across all archive members
    bundle_path = logger.export_diagnostic_bundle(tmp_path / "exports" / "diag.zip")
    assert bundle_path.is_file()

    with zipfile.ZipFile(bundle_path, "r") as zf:
        names = set(zf.namelist())
        assert cfg.trace_filename in names
        assert f"{cfg.trace_filename}.1" in names
        assert cfg.audit_filename in names
        combined = "\n".join(zf.read(name).decode("utf-8") for name in names)

    assert "hf_SecretChunkToken123456" not in combined
    assert "hf_QueryToken123456789" not in combined
    assert "hf_AuditSecretToken987654" not in combined
    assert "hf_TupleSecretToken123456" not in combined
    assert "super_secret_jwt_987654321" not in combined
    assert "secret_header_token_12345" not in combined
    assert "my-secret-api-key" not in combined
    assert "[REDACTED]" in combined
