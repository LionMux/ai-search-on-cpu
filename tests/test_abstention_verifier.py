"""Tests for deterministic CitationVerifier and RagPipeline Abstention Gate."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

from aisearch.application import lifecycle, rag_pipeline
from aisearch.core import citation_verifier
from aisearch.domain import models


def _candidate(chunk_id: int, text: str, *, dense_score: float = 0.8) -> models.RetrievalCandidate:
    chunk = models.SourceChunk(
        chunk_id=chunk_id,
        source_id="src-1",
        workspace_id="ws-1",
        chunk_index=chunk_id,
        text=text,
        span=models.EvidenceSpan(page_number=1, char_start=0, char_end=len(text)),
        chunking_version="v1",
        source_name="report.pdf",
    )
    return models.RetrievalCandidate(chunk=chunk, dense_score=dense_score, rrf_score=0.03)


def test_verifier_passes_verified_russian_answer_with_numbers_dates_and_entities() -> None:
    verifier = citation_verifier.CitationVerifier()
    candidates = [
        _candidate(
            12,
            "Согласно контракту от 15.03.2026 г. компания Северсталь поставит продукцию на сумму "
            "1 500 000 руб. со скидкой 12,5% в г. Череповец.",
        )
    ]
    answer = (
        "По контракту от 15.03.2026 г. компания Северсталь поставит продукцию на 1500000 руб. "
        "с учетом скидки 12.5% [12]."
    )

    result = verifier.verify(answer, candidates)

    assert result.verdict == models.VerificationVerdict.VERIFIED
    assert result.verified_count == 1
    assert result.total_checked_count == 1
    assert result.cited_chunk_ids == (12,)
    assert verifier.apply_verdict(answer, result) == answer


def test_verifier_supports_combined_citations_and_russian_inflection() -> None:
    verifier = citation_verifier.CitationVerifier()
    candidates = [
        _candidate(1, "Проект реализуется в Новосибирске под руководством Сбербанка."),
        _candidate(2, "Выделенный грант составил 42 млн руб. сроком до 31.12.2027."),
    ]
    answer = (
        "Проект в Новосибирске курирует Сбербанк, а бюджет равен 42 млн руб. "
        "до 31.12.2027 [1, 2]."
    )

    result = verifier.verify(answer, candidates)

    assert result.verdict == models.VerificationVerdict.VERIFIED
    assert result.cited_chunk_ids == (1, 2)


def test_verifier_detects_partial_mismatch_and_annotates_only_bad_sentence() -> None:
    verifier = citation_verifier.CitationVerifier()
    candidates = [
        _candidate(5, "Выручка компании Ромашка за 2025 год составила 300 млн руб.")
    ]
    answer = (
        "Выручка компании Ромашка в 2025 году достигла 300 млн руб. [5]. "
        "Чистая прибыль выросла на 99% и составила 85 млн руб. [5]."
    )

    result = verifier.verify(answer, candidates)

    assert result.verdict == models.VerificationVerdict.PARTIAL_MISMATCH
    assert result.verified_count == 1
    assert result.total_checked_count == 2
    assert result.sentences[0].is_supported is True
    assert result.sentences[1].is_supported is False
    assert "99%" in result.sentences[1].unmatched_facts
    assert "85" in result.sentences[1].unmatched_facts

    annotated = verifier.apply_verdict(answer, result)
    assert "[Не подтверждено источником]" in annotated
    assert "300 млн руб. [5]." in annotated


def test_verifier_retracts_when_citations_missing_or_hallucinated_ids() -> None:
    verifier = citation_verifier.CitationVerifier()
    candidates = [_candidate(3, "Температура хранения составляет 4 градуса.")]

    answer_bad_id = "Температура хранения равна 25 градусам [99]."
    res_bad = verifier.verify(answer_bad_id, candidates)
    assert res_bad.verdict == models.VerificationVerdict.UNVERIFIED_RETRACT
    assert res_bad.sentences[0].missing_citations == (99,)
    assert "отклонён" in verifier.apply_verdict(answer_bad_id, res_bad).lower()

    answer_uncited = "Температура хранения составляет 4 градуса."
    res_uncited = verifier.verify(answer_uncited, candidates)
    assert res_uncited.verdict == models.VerificationVerdict.UNVERIFIED_RETRACT
    assert res_uncited.sentences[0].is_supported is False


def test_verifier_handles_empty_answer_and_numeric_boundary_isolation() -> None:
    verifier = citation_verifier.CitationVerifier()
    empty_res = verifier.verify("   ", [_candidate(1, "Текст")])
    assert empty_res.verdict == models.VerificationVerdict.UNVERIFIED_RETRACT

    candidates = [_candidate(1, "Количество серверов равно 500 единицам.")]
    res = verifier.verify("В кластере всего 5 серверов [1].", candidates)
    assert res.verdict == models.VerificationVerdict.UNVERIFIED_RETRACT
    assert "5" in res.sentences[0].unmatched_facts

    spaced_candidates = [
        _candidate(2, "Общая сумма контракта составляет 2 450 000 руб. со скидкой 10%.")
    ]
    spaced_res = verifier.verify(
        "Общая сумма контракта составляет 2 450 000 руб. с учетом скидки 10% [2].",
        spaced_candidates,
    )
    assert spaced_res.verdict == models.VerificationVerdict.VERIFIED
    assert spaced_res.verified_count == 1

    md_candidates = [
        _candidate(
            5,
            "Разработка алгоритма и программного комплекса для определения параметров "
            "аварийных режимов с погрешностью менее 2%.",
        )
    ]
    md_answer = (
        "Основные результаты:\n\n"
        "*   **Целью** работы является разработка алгоритма с погрешностью менее 2% [5].\n"
        "*   *Дополнительно* заявлен рост точности на 99% [5]."
    )
    md_res = verifier.verify(md_answer, md_candidates)
    assert md_res.verdict == models.VerificationVerdict.PARTIAL_MISMATCH
    assert md_res.verified_count == 1
    assert md_res.sentences[0].is_supported is True
    assert md_res.sentences[1].is_supported is False
    annotated_md = verifier.apply_verdict(md_answer, md_res)
    assert "[Не подтверждено источником]" in annotated_md
    assert "*   **Целью** работы является разработка алгоритма с погрешностью менее 2% [5]." in (
        annotated_md
    )


# ---------------------------------------------------------------------------
# RagPipeline Abstention Gate & End-to-End Verification Tests
# ---------------------------------------------------------------------------


class _FakeHardwareProbe:
    def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
        return models.HardwareInfo(
            total_ram_mb=32768,
            available_ram_mb=24000,
            effective_ram_budget_mb=20000,
            physical_cores=6,
            logical_cores=12,
            has_avx=True,
            has_avx2=True,
            has_avx512=False,
            llama_avx2_compatible=True,
            onnx_avx2_compatible=True,
            free_disk_mb=50000,
        )

    def check_compatibility(
        self,
        required_ram_mb: int,
        required_disk_mb: int,
        requires_avx2: bool,
        target_dir: Path | None = None,
    ) -> models.CompatibilityReport:
        return models.CompatibilityReport(True, True, True, True, required_ram_mb, 20000, 0.0)


class _StubStore:
    def __init__(
        self,
        summary: models.DatabaseCoverageSummary,
        candidates: list[models.RetrievalCandidate],
    ) -> None:
        self._summary = summary
        self._candidates = candidates

    def get_coverage_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        return self._summary

    def ensure_vector_index(
        self,
        workspace_id: str,
        embedding_model_id: str,
        chunking_version: str,
        dimension: int,
    ) -> models.VectorIndexInfo:
        return models.VectorIndexInfo(
            index_id="idx_1",
            workspace_id=workspace_id,
            embedding_model_id=embedding_model_id,
            chunking_version=chunking_version,
            dimension=dimension,
            table_name="vec_chunks_idx_1",
            is_active=True,
            created_at=datetime.now(),
        )

    def hybrid_search(
        self,
        workspace_id: str,
        index_id: str,
        query: str,
        query_vec: Sequence[float],
        active_source_ids: Sequence[str],
        top_k: int,
        top_k_dense: int = 20,
        top_k_bm25: int = 20,
        rrf_k: int = 60,
    ) -> list[models.RetrievalCandidate]:
        return list(self._candidates)


class _StubEmbedder:
    def __init__(self, *, is_calibrated: bool = True) -> None:
        self._profile = models.EmbeddingProfile(
            model_id="emb-test",
            display_name="Emb Test",
            dimension=4,
            max_tokens=512,
            abstention_thresholds=models.AbstentionConfig(
                hard_reject_threshold=0.35,
                answer_floor_threshold=0.55,
                is_calibrated=is_calibrated,
            ),
            is_calibrated=is_calibrated,
        )

    @property
    def profile(self) -> models.EmbeddingProfile:
        return self._profile

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _StubLLM:
    def __init__(self, tokens: Sequence[str]) -> None:
        self._tokens = list(tokens)
        self.calls = 0
        self.running = False
        self.model_id: str | None = None

    def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
        self.running = True
        self.model_id = model.model_id

    def stop(self) -> None:
        self.running = False
        self.model_id = None

    def is_running(self) -> bool:
        return self.running

    def active_model_id(self) -> str | None:
        return self.model_id

    def stream_generate(
        self,
        messages: Sequence[models.ChatMessage],
        gen_cfg: models.GenerationConfig,
        cancel: models.CancelToken,
    ) -> Iterator[models.TokenDelta]:
        self.calls += 1
        for tok in self._tokens:
            yield models.TokenDelta(text=tok)
        yield models.TokenDelta(
            text="",
            is_finished=True,
            finish_reason="stop",
            completion_tokens=8,
        )


class _RecordingTraceLogger:
    def __init__(self) -> None:
        self.traces: list[models.QueryTrace] = []

    def log_query_trace(self, trace: models.QueryTrace) -> None:
        self.traces.append(trace)

    def get_query_trace(self, trace_id: str) -> models.QueryTrace | None:
        return next((t for t in self.traces if t.trace_id == trace_id), None)

    def list_recent_traces(self, limit: int = 20) -> list[models.QueryTrace]:
        return self.traces[:limit]


def _make_workspace_and_summary(*, indexed: int = 1, pending: int = 0) -> tuple[
    models.Workspace, models.DatabaseCoverageSummary
]:
    ws = models.Workspace(
        workspace_id="ws-1",
        name="Test WS",
        mode=models.WorkspaceMode.GLOBAL,
        root_path=Path("."),
        db_path=Path("workspace.db"),
        created_at=datetime.now(),
    )
    sources = [
        models.SourceDocument(
            source_id="src-1",
            workspace_id="ws-1",
            file_path=Path("doc1.pdf"),
            relative_path="doc1.pdf",
            file_name="doc1.pdf",
            extension=".pdf",
            size_bytes=100,
            mtime_ns=1,
            file_sha256="a" * 64,
            enabled=True,
            status=models.SourceStatus.INDEXED if indexed else models.SourceStatus.NEW,
        )
    ]
    if pending:
        sources.append(
            models.SourceDocument(
                source_id="src-2",
                workspace_id="ws-1",
                file_path=Path("scan.pdf"),
                relative_path="scan.pdf",
                file_name="scan.pdf",
                extension=".pdf",
                size_bytes=200,
                mtime_ns=2,
                file_sha256="b" * 64,
                enabled=True,
                status=models.SourceStatus.OCR_QUEUED,
            )
        )
    summary = models.DatabaseCoverageSummary(
        workspace_id="ws-1",
        total_sources=len(sources),
        enabled_sources=len(sources),
        indexed_enabled_sources=indexed,
        pending_enabled_sources=pending,
        stale_enabled_sources=0,
        failed_enabled_sources=0,
        total_chunks=3,
        active_embedding_model_id="emb-test",
        active_vector_index_id="idx_1",
        chat_unlocked=indexed > 0,
        is_complete=(pending == 0 and indexed > 0),
        sources=tuple(sources),
    )
    return ws, summary


def _llm_profile() -> models.ModelProfile:
    return models.ModelProfile(
        model_id="gemma-4-e4b",
        display_name="Gemma 4 E4B",
        role=models.ModelRole.LLM,
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filename="gemma-4-E4B-it-Q4_K_M.gguf",
        quantization="Q4_K_M",
        estimated_ram_mb=5000,
        estimated_disk_mb=4800,
    )


def test_rag_pipeline_abstains_below_hard_reject_without_calling_llm() -> None:
    ws, summary = _make_workspace_and_summary(indexed=1, pending=1)
    store = _StubStore(summary, [_candidate(1, "Нерелевантный текст.", dense_score=0.21)])
    llm = _StubLLM(["Не должно вызываться"])
    probe = _FakeHardwareProbe()
    traces = _RecordingTraceLogger()
    pipe = rag_pipeline.RagPipeline(
        store=store,  # type: ignore[arg-type]
        llm_provider=llm,
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe, llm),
        hardware_probe=probe,
        trace_logger=traces,
    )

    resp = pipe.ask(
        ws,
        "Какой бюджет на 2030 год?",
        _StubEmbedder(),
        _llm_profile(),
        models.LLMRuntimeConfig(),
    )

    assert resp.decision == models.AbstentionDecision.ABSTAIN
    assert llm.calls == 0
    assert resp.coverage.indexed_count == 1
    assert resp.coverage.total_enabled_count == 2
    assert resp.coverage.is_complete is False
    assert resp.coverage.pending_files == ("scan.pdf",)
    assert len(traces.traces) == 1
    assert traces.traces[0].abstention_decision == models.AbstentionDecision.ABSTAIN


def test_rag_pipeline_extractive_fallback_in_gray_zone_and_uncalibrated_flag() -> None:
    ws, summary = _make_workspace_and_summary(indexed=1)
    store = _StubStore(
        summary,
        [_candidate(7, "Срок действия лицензии составляет 36 месяцев.", dense_score=0.45)],
    )
    llm = _StubLLM(["Не должно вызываться"])
    probe = _FakeHardwareProbe()
    pipe = rag_pipeline.RagPipeline(
        store=store,  # type: ignore[arg-type]
        llm_provider=llm,
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe, llm),
        hardware_probe=probe,
    )

    resp = pipe.ask(
        ws,
        "Какой срок действия лицензии?",
        _StubEmbedder(is_calibrated=False),
        _llm_profile(),
        models.LLMRuntimeConfig(),
    )

    assert resp.decision == models.AbstentionDecision.EXTRACTIVE_FALLBACK
    assert llm.calls == 0
    assert resp.uncalibrated_warning is True
    assert "[7]" in resp.answer_text
    assert "36 месяцев" in resp.answer_text


def test_rag_pipeline_streams_verifies_and_retracts_hallucinated_llm_output() -> None:
    ws, summary = _make_workspace_and_summary(indexed=1)
    store = _StubStore(
        summary,
        [_candidate(10, "Аренда офиса стоит 120 000 руб. в месяц.", dense_score=0.82)],
    )
    probe = _FakeHardwareProbe()

    # Case 1: valid grounded answer
    llm_ok = _StubLLM(["Стоимость аренды офиса составляет ", "120000 руб. в месяц [10]."])
    pipe_ok = rag_pipeline.RagPipeline(
        store=store,  # type: ignore[arg-type]
        llm_provider=llm_ok,
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe, llm_ok),
        hardware_probe=probe,
    )
    events = list(
        pipe_ok.stream_ask(
            ws,
            "Сколько стоит аренда?",
            _StubEmbedder(),
            _llm_profile(),
            models.LLMRuntimeConfig(),
        )
    )
    assert events[0].event_type == "status"
    assert "Проверка источников" in events[0].status_label
    assert events[-1].event_type == "verification"
    assert events[-1].verification is not None
    assert events[-1].verification.verdict == models.VerificationVerdict.VERIFIED

    # Case 2: hallucinated number -> retracted
    llm_bad = _StubLLM(["Стоимость аренды составляет 999 000 руб. [10]."])
    pipe_bad = rag_pipeline.RagPipeline(
        store=store,  # type: ignore[arg-type]
        llm_provider=llm_bad,
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe, llm_bad),
        hardware_probe=probe,
    )
    resp_bad = pipe_bad.ask(
        ws,
        "Сколько стоит аренда?",
        _StubEmbedder(),
        _llm_profile(),
        models.LLMRuntimeConfig(),
    )
    assert resp_bad.verification is not None
    assert resp_bad.verification.verdict == models.VerificationVerdict.UNVERIFIED_RETRACT
    assert "отклонён" in resp_bad.answer_text.lower()


def test_rag_pipeline_blocks_when_chat_locked() -> None:
    ws, summary = _make_workspace_and_summary(indexed=0, pending=1)
    store = _StubStore(summary, [])
    llm = _StubLLM(["ignored"])
    probe = _FakeHardwareProbe()
    pipe = rag_pipeline.RagPipeline(
        store=store,  # type: ignore[arg-type]
        llm_provider=llm,
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe, llm),
        hardware_probe=probe,
    )

    resp = pipe.ask(ws, "Тест", _StubEmbedder(), _llm_profile(), models.LLMRuntimeConfig())
    assert resp.decision == models.AbstentionDecision.ABSTAIN
    assert "заблокирован" in resp.answer_text.lower()


def test_rag_pipeline_abstains_when_new_embedder_index_not_built_yet() -> None:
    ws, summary = _make_workspace_and_summary(indexed=1, pending=0)

    class _IndexAwareStore(_StubStore):
        def __init__(self) -> None:
            super().__init__(summary, [])
            self.ensure_called = False

        def list_vector_indexes(self, workspace_id: str) -> list[models.VectorIndexInfo]:
            return [
                models.VectorIndexInfo(
                    index_id="idx_old",
                    workspace_id=workspace_id,
                    embedding_model_id="other-emb",
                    chunking_version="v1",
                    dimension=4,
                    table_name="vec_chunks_idx_old",
                    is_active=True,
                    created_at=datetime.now(),
                )
            ]

        def ensure_vector_index(
            self,
            workspace_id: str,
            embedding_model_id: str,
            chunking_version: str,
            dimension: int,
        ) -> models.VectorIndexInfo:
            self.ensure_called = True
            return super().ensure_vector_index(
                workspace_id, embedding_model_id, chunking_version, dimension
            )

    store = _IndexAwareStore()
    llm = _StubLLM(["Не должен вызываться"])
    probe = _FakeHardwareProbe()
    mgr = lifecycle.DefaultModelLifecycleManager(probe, llm)
    pipe = rag_pipeline.RagPipeline(
        store=store,  # type: ignore[arg-type]
        llm_provider=llm,
        lifecycle_mgr=mgr,
        hardware_probe=probe,
    )

    resp = pipe.ask(ws, "Какой бюджет?", _StubEmbedder(), _llm_profile(), models.LLMRuntimeConfig())
    assert resp.decision == models.AbstentionDecision.ABSTAIN
    assert "проиндексировать" in resp.answer_text.lower()
    assert store.ensure_called is False
    assert llm.calls == 0


def test_verifier_respects_parenthesized_abbreviations() -> None:
    """Abbreviations like '(аббр. от англ. ...)' must not split a cited sentence."""
    verifier = citation_verifier.CitationVerifier()
    candidate = _candidate(
        202,
        "Метрика MSE (аббр. от англ. Mean Squared Error) оценивает среднеквадратичную ошибку.",
    )
    answer = "*   $L(y, \\hat{y})$ — MSE (аббр. от англ. Mean Squared Error) [202]."
    result = verifier.verify(answer, [candidate])
    assert result.verdict == models.VerificationVerdict.VERIFIED
    assert result.verified_count == 1


def test_verifier_stems_russian_and_english_entities_and_masks_latex() -> None:
    """Snowball stemming matches inflected entities and LaTeX math vars are ignored."""
    verifier = citation_verifier.CitationVerifier()
    candidates = [
        _candidate(
            10,
            "Компания Северсталь применяет алгоритм Optimization для расчёта режима сети.",
        )
    ]
    answer = (
        "На предприятии Северстали используется метод Optimizing с параметрами $X_i$ и $T_0$, "
        "а также формулой $$E = mc^2$$ для расчёта режима сети [10]."
    )
    result = verifier.verify(answer, candidates)
    assert result.verdict == models.VerificationVerdict.VERIFIED
    assert result.verified_count == 1


def test_verifier_paragraph_citation_fallback_allows_supported_and_rejects_hallucinated() -> None:
    """Uncited sentence in a cited paragraph passes iff facts and stems match cited chunks."""
    verifier = citation_verifier.CitationVerifier()
    candidates = [
        _candidate(
            12,
            "Терминал ТОР 300 выполняет одностороннее определение места повреждения. "
            "Погрешность алгоритма составляет 2% при сопротивлении 100 Ом.",
        )
    ]

    coherent_ok = (
        "Терминал ТОР 300 реализует одностороннее определение места повреждения. "
        "При сопротивлении 100 Ом погрешность алгоритма не превышает 2% [12]."
    )
    res_ok = verifier.verify(coherent_ok, candidates)
    assert res_ok.verdict == models.VerificationVerdict.VERIFIED
    assert res_ok.verified_count == 2
    assert res_ok.total_checked_count == 2

    coherent_hallucinated = (
        "Терминал ТОР 300 работает на частоте 999 Гц. "
        "При сопротивлении 100 Ом погрешность алгоритма не превышает 2% [12]."
    )
    res_bad = verifier.verify(coherent_hallucinated, candidates)
    assert res_bad.verdict == models.VerificationVerdict.PARTIAL_MISMATCH
    assert res_bad.sentences[0].is_supported is False
    assert "999" in res_bad.sentences[0].unmatched_facts
    assert res_bad.sentences[1].is_supported is True

    cross_paragraph = (
        "Терминал ТОР 300 выполняет одностороннее определение места повреждения.\n\n"
        "Погрешность алгоритма не превышает 2% при сопротивлении 100 Ом [12]."
    )
    res_cross = verifier.verify(cross_paragraph, candidates)
    assert res_cross.verdict == models.VerificationVerdict.PARTIAL_MISMATCH
    assert res_cross.sentences[0].is_supported is False
