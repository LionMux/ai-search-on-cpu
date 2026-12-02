"""Integration tests for 4-level elastic thinking budget, thought eviction, and continuation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

import pytest

import aisearch.core.config as core_config
from aisearch.application import config as app_config
from aisearch.application import lifecycle, rag_pipeline
from aisearch.domain import models


class _StubHardwareProbe:
    def __init__(self, total_ram_mb: int = 16384, available_ram_mb: int = 12000) -> None:
        self._total = total_ram_mb
        self._avail = available_ram_mb

    def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
        _ = target_dir
        return models.HardwareInfo(
            total_ram_mb=self._total,
            available_ram_mb=self._avail,
            effective_ram_budget_mb=max(0, min(self._avail - 1500, self._total - 4000)),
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
        _ = (required_disk_mb, requires_avx2, target_dir)
        return models.CompatibilityReport(True, True, True, True, required_ram_mb, 10000, 0.0)


class _StubStore:
    def __init__(
        self,
        summary: models.DatabaseCoverageSummary,
        candidates: list[models.RetrievalCandidate],
    ) -> None:
        self._summary = summary
        self._candidates = candidates

    def get_coverage_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        _ = workspace_id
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
        _ = (workspace_id, index_id, query, query_vec, active_source_ids, top_k)
        _ = (top_k_dense, top_k_bm25, rrf_k)
        return list(self._candidates)


class _StubEmbedder:
    def __init__(self) -> None:
        self._profile = models.EmbeddingProfile(
            model_id="emb-test",
            display_name="Emb Test",
            dimension=4,
            max_tokens=512,
            abstention_thresholds=models.AbstentionConfig(
                hard_reject_threshold=0.35,
                answer_floor_threshold=0.55,
                is_calibrated=True,
            ),
            is_calibrated=True,
        )

    @property
    def profile(self) -> models.EmbeddingProfile:
        return self._profile

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return [1.0, 0.0, 0.0, 0.0]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        _ = batch_size
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _ScriptedLLMProvider:
    """Deterministic multi-pass LLM stub recording calls, gen_cfg, and cancellation."""

    def __init__(self, scripts: Sequence[Sequence[models.TokenDelta]]) -> None:
        self._scripts = [list(script) for script in scripts]
        self.calls: list[tuple[list[models.ChatMessage], models.GenerationConfig]] = []
        self.cancel_tokens: list[models.CancelToken] = []
        self.yielded_per_call: list[int] = []
        self.closed_calls: list[int] = []
        self._running = False
        self._model_id: str | None = None

    def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
        _ = runtime_cfg
        self._running = True
        self._model_id = model.model_id

    def stop(self) -> None:
        self._running = False
        self._model_id = None

    def is_running(self) -> bool:
        return self._running

    def active_model_id(self) -> str | None:
        return self._model_id

    def stream_generate(
        self,
        messages: Sequence[models.ChatMessage],
        gen_cfg: models.GenerationConfig,
        cancel: models.CancelToken,
    ) -> Iterator[models.TokenDelta]:
        cancel.raise_if_cancelled()
        call_idx = len(self.calls)
        self.calls.append((list(messages), gen_cfg))
        self.cancel_tokens.append(cancel)
        self.yielded_per_call.append(0)
        deltas = self._scripts[call_idx] if call_idx < len(self._scripts) else []
        try:
            for delta in deltas:
                cancel.raise_if_cancelled()
                self.yielded_per_call[call_idx] += 1
                yield delta
        finally:
            self.closed_calls.append(call_idx)


def _make_candidate(
    chunk_id: int,
    text: str,
    *,
    source_name: str = "physics.pdf",
    dense_score: float = 0.88,
) -> models.RetrievalCandidate:
    chunk = models.SourceChunk(
        chunk_id=chunk_id,
        source_id=f"src-{chunk_id}",
        workspace_id="ws-1",
        chunk_index=chunk_id,
        text=text,
        span=models.EvidenceSpan(page_number=2, char_start=0, char_end=len(text)),
        chunking_version="v1",
        source_name=source_name,
    )
    return models.RetrievalCandidate(chunk=chunk, dense_score=dense_score, rrf_score=0.04)


def _make_harness(
    candidates: list[models.RetrievalCandidate],
    scripts: Sequence[Sequence[models.TokenDelta]],
    *,
    thinking_guard_cfg: core_config.ThinkingGuardConfig | None = None,
    llm_suppress_thinking: bool = True,
) -> tuple[
    rag_pipeline.RagPipeline,
    _ScriptedLLMProvider,
    lifecycle.DefaultModelLifecycleManager,
    models.Workspace,
    _StubEmbedder,
    models.ModelProfile,
    models.LLMRuntimeConfig,
]:
    ws = models.Workspace(
        workspace_id="ws-1",
        name="Elastic Test WS",
        mode=models.WorkspaceMode.GLOBAL,
        root_path=Path("."),
        db_path=Path("workspace.db"),
        created_at=datetime.now(),
    )
    sources = tuple(
        models.SourceDocument(
            source_id=cand.chunk.source_id,
            workspace_id="ws-1",
            file_path=Path(cand.chunk.source_name or "doc.pdf"),
            relative_path=cand.chunk.source_name or "doc.pdf",
            file_name=cand.chunk.source_name or "doc.pdf",
            extension=".pdf",
            size_bytes=512,
            mtime_ns=1,
            file_sha256="a" * 64,
            enabled=True,
            status=models.SourceStatus.INDEXED,
            chunk_count=1,
        )
        for cand in candidates
    )
    summary = models.DatabaseCoverageSummary(
        workspace_id="ws-1",
        total_sources=len(sources),
        enabled_sources=len(sources),
        indexed_enabled_sources=len(sources),
        pending_enabled_sources=0,
        failed_enabled_sources=0,
        stale_enabled_sources=0,
        total_chunks=len(candidates),
        active_embedding_model_id="emb-test",
        active_vector_index_id="idx_1",
        chat_unlocked=True,
        is_complete=True,
        sources=sources,
    )
    probe = _StubHardwareProbe(total_ram_mb=16384, available_ram_mb=12000)
    llm = _ScriptedLLMProvider(scripts)
    lc = lifecycle.DefaultModelLifecycleManager(
        hardware_probe=probe,
        llm_provider=llm,
    )
    pipeline = rag_pipeline.RagPipeline(
        store=_StubStore(summary, candidates),
        llm_provider=llm,
        lifecycle_mgr=lc,
        hardware_probe=probe,
        rag_cfg=app_config.RagPipelineConfig(),
        thinking_guard_cfg=thinking_guard_cfg,
    )
    llm_profile = models.ModelProfile(
        model_id="gemma-4-e4b-q4_k_m",
        display_name="Gemma 4 E4B",
        role=models.ModelRole.LLM,
        repo_id="ggml-org/gemma-4",
        filename="gemma-4.gguf",
        quantization="Q4_K_M",
        estimated_ram_mb=4200,
        estimated_disk_mb=4500,
        suppress_thinking=llm_suppress_thinking,
    )
    runtime_cfg = models.LLMRuntimeConfig(n_ctx=4096, reasoning_budget=512)
    return pipeline, llm, lc, ws, _StubEmbedder(), llm_profile, runtime_cfg


def test_reasoning_loop_triggers_thought_eviction_and_preserves_prefix() -> None:
    candidate = _make_candidate(
        10,
        "Скорость распространения волны составляет 340 м/с, длина участка L равна 120 м, "
        "координата точки рассчитывается по формуле x = L/2 + v*(t1 - t2)/2.",
    )
    formula = r"$x = \frac{L}{2} + \frac{v^2 (t_1 - t_2)}{2}$"
    pass1_deltas = [
        models.TokenDelta(
            text="",
            reasoning_text="Из фрагмента [10] скорость волны 340 м/с и длина L равна 120 м.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Проверим выражение {formula} по условию задачи.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: перепроверю формулу {formula} ещё раз.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: снова проверяю {formula} на знак.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text="Эта лишняя хвостовая мысль не должна читаться после eviction.\n",
        ),
        models.TokenDelta(
            text="Лишний ответ Прохода 1, до которого поток не должен дойти.",
            is_finished=True,
            finish_reason="stop",
        ),
    ]
    pass2_deltas = [
        models.TokenDelta(text="Скорость распространения волны составляет 340 м/с, "),
        models.TokenDelta(
            text="а длина участка L равна 120 м [10].",
            is_finished=True,
            finish_reason="stop",
            completion_tokens=22,
        ),
    ]
    pipeline, llm, _, ws, embedder, llm_profile, runtime_cfg = _make_harness(
        candidates=[candidate],
        scripts=[pass1_deltas, pass2_deltas],
    )
    user_cancel = models.CancelToken()

    events = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Какая скорость волны и длина участка L?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            cancel=user_cancel,
            enable_thinking=True,
        )
    )

    assert len(llm.calls) == 2
    assert llm.yielded_per_call[0] < len(pass1_deltas)
    assert llm.cancel_tokens[0].is_cancelled() is True
    assert user_cancel.is_cancelled() is False
    assert 0 in llm.closed_calls

    call1_msgs, call1_gen = llm.calls[0]
    call2_msgs, call2_gen = llm.calls[1]
    assert call1_gen.suppress_thinking is False
    assert call1_gen.reasoning_budget == 512
    assert call2_gen.suppress_thinking is True
    assert call2_gen.reasoning_budget is None
    assert call2_msgs[: len(call1_msgs)] == call1_msgs
    assert [m.role for m in call2_msgs[len(call1_msgs) :]] == ["assistant", "user"]

    thinking_events = [ev for ev in events if ev.event_type == "thinking"]
    assert len(thinking_events) >= 3
    token_text = "".join(ev.text for ev in events if ev.event_type == "token")
    assert "340 м/с" in token_text
    assert "120 м [10]" in token_text

    verif_event = events[-1]
    assert verif_event.event_type == "verification"
    assert verif_event.verification is not None
    assert verif_event.verification.verdict == models.VerificationVerdict.VERIFIED
    assert verif_event.text == token_text.strip()
    assert "340 м/с" in verif_event.reasoning_text


def test_length_finish_reason_triggers_seamless_continuation_and_dedup() -> None:
    candidate = _make_candidate(
        10,
        "Проект Альфа имеет бюджет 1500000 рублей и срок завершения 31.12.2026 в Москве.",
    )
    pass1_deltas = [
        models.TokenDelta(text="Проект Альфа утверждён с бюджетом 1500000 рублей "),
        models.TokenDelta(
            text="и сроком завершения",
            is_finished=True,
            finish_reason="length",
            completion_tokens=16,
        ),
    ]
    cont1_deltas = [
        models.TokenDelta(text=" "),
        models.TokenDelta(text="сроком завершения 31.12.2026 "),
        models.TokenDelta(
            text="в Москве [10].",
            is_finished=True,
            finish_reason="stop",
            completion_tokens=10,
        ),
    ]
    pipeline, llm, _, ws, embedder, llm_profile, runtime_cfg = _make_harness(
        candidates=[candidate],
        scripts=[pass1_deltas, cont1_deltas],
    )

    events = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Каковы бюджет и срок завершения проекта Альфа?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            enable_thinking=False,
        )
    )

    assert len(llm.calls) == 2
    call1_msgs, call1_gen = llm.calls[0]
    call2_msgs, call2_gen = llm.calls[1]
    assert call1_gen.suppress_thinking is True
    assert call2_gen.suppress_thinking is True
    assert call2_gen.reasoning_budget is None
    assert call2_msgs[: len(call1_msgs)] == call1_msgs
    assert [m.role for m in call2_msgs[len(call1_msgs) :]] == ["assistant", "user"]

    streamed_text = "".join(ev.text for ev in events if ev.event_type == "token")
    assert streamed_text == (
        "Проект Альфа утверждён с бюджетом 1500000 рублей "
        "и сроком завершения 31.12.2026 в Москве [10]."
    )
    assert streamed_text.count("сроком завершения") == 1

    verif_event = events[-1]
    assert verif_event.event_type == "verification"
    assert verif_event.text == streamed_text
    assert verif_event.verification is not None
    assert verif_event.verification.verdict == models.VerificationVerdict.VERIFIED


def test_clamp_max_tokens_never_exceeds_n_ctx_4096() -> None:
    long_block = "Параметр контроллера K-400 равен 420 В, частота 50 Гц. " * 28
    candidates = [
        _make_candidate(
            1, f"Документ 1: {long_block}", source_name="manual_a.pdf", dense_score=0.9
        ),
        _make_candidate(
            2, f"Документ 2: {long_block}", source_name="manual_b.pdf", dense_score=0.88
        ),
        _make_candidate(
            3, f"Документ 3: {long_block}", source_name="manual_c.pdf", dense_score=0.86
        ),
        _make_candidate(
            4, f"Документ 4: {long_block}", source_name="manual_d.pdf", dense_score=0.84
        ),
    ]
    formula = r"$U = \frac{P \cdot R}{I} + \frac{L}{2}$"
    pass1_deltas = [
        models.TokenDelta(
            text="",
            reasoning_text=(
                "Анализирую фрагменты manual_a.pdf и manual_b.pdf для контроллера K-400.\n"
            ),
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Проверяю основное соотношение {formula} по источнику [1].\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: перепроверю выражение {formula} на единицы.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: снова проверяю формулу {formula} ещё раз.\n",
        ),
    ]
    pass2_deltas = [
        models.TokenDelta(
            text="Напряжение контроллера K-400 составляет 420 В",
            is_finished=True,
            finish_reason="length",
        ),
    ]
    cont1_deltas = [
        models.TokenDelta(
            text=" при частоте 50 Гц [1].",
            is_finished=True,
            finish_reason="stop",
        ),
    ]
    pipeline, llm, _, ws, embedder, llm_profile, runtime_cfg = _make_harness(
        candidates=candidates,
        scripts=[pass1_deltas, pass2_deltas, cont1_deltas],
    )

    events = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Расскажи подробно про алгоритм и параметры контроллера K-400",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            enable_thinking=True,
        )
    )

    assert len(llm.calls) == 3
    for msgs, gen in llm.calls:
        estimated_input = pipeline._estimate_messages_tokens(msgs)
        assert gen.max_tokens >= 1
        assert estimated_input + gen.max_tokens <= 4096

    assert events[-1].event_type == "verification"

    # Also verify explicit oversized gen_cfg is clamped and enable_thinking=False forces suppress.
    done_delta = models.TokenDelta(
        text="Напряжение 420 В [1].",
        is_finished=True,
        finish_reason="stop",
    )
    pipeline2, llm2, _, ws2, emb2, prof2, rt2 = _make_harness(
        candidates=candidates,
        scripts=[[done_delta], [done_delta]],
        llm_suppress_thinking=False,
    )
    list(
        pipeline2.stream_ask(
            workspace=ws2,
            query="Каково напряжение?",
            embedder=emb2,
            llm_profile=prof2,
            runtime_cfg=rt2,
            gen_cfg=models.GenerationConfig(max_tokens=9000, suppress_thinking=False),
            enable_thinking=True,
        )
    )
    msgs_over, gen_over = llm2.calls[0]
    assert pipeline2._estimate_messages_tokens(msgs_over) + gen_over.max_tokens <= 4096

    list(
        pipeline2.stream_ask(
            workspace=ws2,
            query="Каково напряжение?",
            embedder=emb2,
            llm_profile=prof2,
            runtime_cfg=rt2,
            enable_thinking=False,
        )
    )
    _, gen_off = llm2.calls[1]
    assert gen_off.suppress_thinking is True
    assert gen_off.reasoning_budget is None


def test_user_cancel_during_evicted_pass_raises_operation_cancelled() -> None:
    candidate = _make_candidate(10, "Мощность блока питания составляет 750 Вт.")
    formula = r"$P = \frac{U^2}{R} + \frac{I^2 R}{2}$"
    pass1_deltas = [
        models.TokenDelta(
            text="",
            reasoning_text=(
                "Читаю фрагмент [10] про мощность блока питания 750 Вт и его характеристики.\n"
            ),
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Проверяю формулу расчёта мощности {formula} по документу.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: пересчитаю выражение {formula} по условию.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: ещё одна проверка формулы {formula} на точность.\n",
        ),
    ]
    pass2_deltas = [
        models.TokenDelta(text="Мощность блока "),
        models.TokenDelta(
            text="питания составляет 750 Вт [10].",
            is_finished=True,
            finish_reason="stop",
        ),
    ]
    pipeline, llm, lc, ws, embedder, llm_profile, runtime_cfg = _make_harness(
        candidates=[candidate],
        scripts=[pass1_deltas, pass2_deltas],
    )
    cancel = models.CancelToken()
    seen_types: list[str] = []

    with pytest.raises(models.OperationCancelledError):
        for event in pipeline.stream_ask(
            workspace=ws,
            query="Какая мощность блока питания?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            cancel=cancel,
            enable_thinking=True,
        ):
            seen_types.append(event.event_type)
            if event.event_type == "token":
                cancel.cancel()

    assert len(llm.calls) == 2
    assert "verification" not in seen_types
    assert lc.current_phase() == models.Phase.IDLE


def test_user_cancel_during_continuation_raises_operation_cancelled() -> None:
    candidate = _make_candidate(
        10,
        "Температура плавления сплава составляет 1450 градусов Цельсия.",
    )
    pass1_deltas = [
        models.TokenDelta(
            text="Температура плавления сплава",
            is_finished=True,
            finish_reason="length",
        ),
    ]
    cont1_deltas = [
        models.TokenDelta(text=" составляет 1450 "),
        models.TokenDelta(
            text="градусов Цельсия [10].",
            is_finished=True,
            finish_reason="length",
        ),
    ]
    cont2_deltas = [
        models.TokenDelta(text="Дополнительный текст.", is_finished=True, finish_reason="stop"),
    ]
    pipeline, llm, lc, ws, embedder, llm_profile, runtime_cfg = _make_harness(
        candidates=[candidate],
        scripts=[pass1_deltas, cont1_deltas, cont2_deltas],
    )
    cancel = models.CancelToken()
    token_events = 0

    with pytest.raises(models.OperationCancelledError):
        for event in pipeline.stream_ask(
            workspace=ws,
            query="Какая температура плавления сплава?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            cancel=cancel,
            enable_thinking=False,
        ):
            if event.event_type == "token":
                token_events += 1
                if token_events == 2:
                    cancel.cancel()

    assert len(llm.calls) == 2
    assert lc.current_phase() == models.Phase.IDLE


def test_continuation_stops_when_next_pass_is_empty() -> None:
    candidate = _make_candidate(10, "Срок гарантии на устройство составляет 24 месяца.")
    pass1_deltas = [
        models.TokenDelta(
            text="Срок гарантии на устройство составляет 24 месяца [10].",
            is_finished=True,
            finish_reason="length",
        ),
    ]
    cont1_empty = [
        models.TokenDelta(text="   ", is_finished=True, finish_reason="length"),
    ]
    cont2_unused = [
        models.TokenDelta(text="Не должно вызываться.", is_finished=True, finish_reason="stop"),
    ]
    pipeline, llm, _, ws, embedder, llm_profile, runtime_cfg = _make_harness(
        candidates=[candidate],
        scripts=[pass1_deltas, cont1_empty, cont2_unused],
    )

    events = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Какой срок гарантии?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            enable_thinking=False,
        )
    )

    assert len(llm.calls) == 2
    assert events[-1].event_type == "verification"
    assert events[-1].verification is not None
    assert events[-1].verification.verdict == models.VerificationVerdict.VERIFIED


def test_bpe_token_by_token_continuation_dedup_multiword_and_midword() -> None:
    candidate_a = _make_candidate(
        10,
        "Проект Альфа имеет бюджет 1500000 рублей и срок завершения 31.12.2026 в Москве.",
    )
    pass1_a = [
        models.TokenDelta(
            text="Проект Альфа утверждён с бюджетом 1500000 рублей и сроком завершения",
            is_finished=True,
            finish_reason="length",
        ),
    ]
    cont1_bpe_tokens = [" ", "срок", "ом", " заверш", "ения", " 31.12.", "2026", " в Москве [10]."]
    cont1_a = [
        models.TokenDelta(
            text=tok,
            is_finished=(idx == len(cont1_bpe_tokens) - 1),
            finish_reason="stop" if idx == len(cont1_bpe_tokens) - 1 else None,
        )
        for idx, tok in enumerate(cont1_bpe_tokens)
    ]
    pipeline_a, llm_a, _, ws_a, emb_a, prof_a, rt_a = _make_harness(
        candidates=[candidate_a],
        scripts=[pass1_a, cont1_a],
    )
    events_a = list(
        pipeline_a.stream_ask(
            workspace=ws_a,
            query="Каковы бюджет и срок завершения проекта Альфа?",
            embedder=emb_a,
            llm_profile=prof_a,
            runtime_cfg=rt_a,
            enable_thinking=False,
        )
    )
    assert len(llm_a.calls) == 2
    token_events_a = [ev for ev in events_a if ev.event_type == "token"]
    text_a = "".join(ev.text for ev in token_events_a)
    assert text_a == (
        "Проект Альфа утверждён с бюджетом 1500000 рублей "
        "и сроком завершения 31.12.2026 в Москве [10]."
    )
    assert text_a.count("сроком завершения") == 1
    assert any(
        ev.status_label == app_config.RagPipelineConfig().continuation_status_label
        for ev in token_events_a
    )
    assert events_a[-1].verification is not None
    assert events_a[-1].verification.verdict == models.VerificationVerdict.VERIFIED

    # Mid-word truncation streamed 1 BPE token per delta: "...сопро" + ["со", "про", "тив", "ление"]
    candidate_b = _make_candidate(
        10,
        "Удельное сопротивление цепи равно 5 Ом при комнатной температуре.",
    )
    pass1_b = [
        models.TokenDelta(
            text="Удельное сопро",
            is_finished=True,
            finish_reason="length",
        ),
    ]
    midword_tokens = ["со", "про", "тив", "ление", " цепи", " равно 5 Ом [10]."]
    cont1_b = [
        models.TokenDelta(
            text=tok,
            is_finished=(idx == len(midword_tokens) - 1),
            finish_reason="stop" if idx == len(midword_tokens) - 1 else None,
        )
        for idx, tok in enumerate(midword_tokens)
    ]
    pipeline_b, llm_b, _, ws_b, emb_b, prof_b, rt_b = _make_harness(
        candidates=[candidate_b],
        scripts=[pass1_b, cont1_b],
    )
    events_b = list(
        pipeline_b.stream_ask(
            workspace=ws_b,
            query="Чему равно удельное сопротивление цепи?",
            embedder=emb_b,
            llm_profile=prof_b,
            runtime_cfg=rt_b,
            enable_thinking=False,
        )
    )
    assert len(llm_b.calls) == 2
    text_b = "".join(ev.text for ev in events_b if ev.event_type == "token")
    assert text_b == "Удельное сопротивление цепи равно 5 Ом [10]."
    assert events_b[-1].verification is not None
    assert events_b[-1].verification.verdict == models.VerificationVerdict.VERIFIED

    # Short final token present earlier in tail (e.g. ".") is flushed at stream end without loss.
    candidate_c = _make_candidate(10, "Напряжение 220 В, ток 10 А.")
    pipeline_c, _, _, ws_c, emb_c, prof_c, rt_c = _make_harness(
        candidates=[candidate_c],
        scripts=[
            [
                models.TokenDelta(
                    text="Напряжение 220 В. Ток 10 А [10]",
                    is_finished=True,
                    finish_reason="length",
                ),
            ],
            [models.TokenDelta(text=".", is_finished=True, finish_reason="stop")],
        ],
    )
    events_c = list(
        pipeline_c.stream_ask(
            workspace=ws_c,
            query="Какие напряжение и ток?",
            embedder=emb_c,
            llm_profile=prof_c,
            runtime_cfg=rt_c,
            enable_thinking=False,
        )
    )
    text_c = "".join(ev.text for ev in events_c if ev.event_type == "token")
    assert text_c == "Напряжение 220 В. Ток 10 А [10]."


def test_whitespace_delta_does_not_disable_loop_eviction() -> None:
    candidate = _make_candidate(10, "Частота процессора равна 3600 МГц.")
    formula = r"$f = \frac{1}{T} + \frac{\Delta f}{2}$"
    pass1_deltas = [
        models.TokenDelta(
            text="\n",
            reasoning_text="Анализирую фрагмент [10] о частоте 3600 МГц.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Проверяю формулу частоты {formula} по условию документа.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: перепроверю выражение {formula} по тексту.\n",
        ),
        models.TokenDelta(
            text="",
            reasoning_text=f"Self-Correction: ещё раз проверяю формулу {formula} точно.\n",
        ),
        models.TokenDelta(
            text="Недостижимый текст Прохода 1.",
            is_finished=True,
            finish_reason="stop",
        ),
    ]
    pass2_deltas = [
        models.TokenDelta(
            text="Частота процессора равна 3600 МГц [10].",
            is_finished=True,
            finish_reason="stop",
        ),
    ]
    pipeline, llm, _, ws, embedder, llm_profile, runtime_cfg = _make_harness(
        candidates=[candidate],
        scripts=[pass1_deltas, pass2_deltas],
    )

    events = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Какая частота процессора?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            enable_thinking=True,
        )
    )

    assert len(llm.calls) == 2
    assert llm.calls[1][1].suppress_thinking is True
    assert events[-1].event_type == "verification"
    assert events[-1].text == "Частота процессора равна 3600 МГц [10]."
    assert events[-1].verification is not None
    assert events[-1].verification.verdict == models.VerificationVerdict.VERIFIED


def test_max_tokens_override_vs_adaptive_auto_and_thinking_toggle() -> None:
    candidate = _make_candidate(10, "Напряжение сети 220 В, частота 50 Гц.")
    done = models.TokenDelta(
        text="Напряжение сети равно 220 В [10].",
        is_finished=True,
        finish_reason="stop",
    )
    pipeline, llm, _, ws, embedder, llm_profile, _ = _make_harness(
        candidates=[candidate],
        scripts=[[done], [done]],
    )
    rt_8k = models.LLMRuntimeConfig(n_ctx=8192, reasoning_budget=512)

    # Auto mode (max_tokens_override=None) with custom temperature & enable_thinking=True
    events_auto = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Какое напряжение сети?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=rt_8k,
            gen_cfg=models.GenerationConfig(
                temperature=0.15,
                max_tokens_override=None,
                suppress_thinking=True,
                response_style=models.ResponseStyle.COHERENT,
            ),
            enable_thinking=True,
        )
    )
    _, gen_auto = llm.calls[0]
    assert gen_auto.suppress_thinking is False
    assert gen_auto.max_tokens > 1024
    assert events_auto[-1].retrieval_debug is not None
    assert events_auto[-1].retrieval_debug.response_style == "coherent"

    # Explicit max_tokens_override caps output and extractive style is propagated
    events_ext = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Какое напряжение сети?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=rt_8k,
            gen_cfg=models.GenerationConfig(
                temperature=0.05,
                max_tokens=200,
                max_tokens_override=200,
                suppress_thinking=True,
                response_style=models.ResponseStyle.EXTRACTIVE,
            ),
            enable_thinking=False,
        )
    )
    _, gen_ext = llm.calls[1]
    assert gen_ext.suppress_thinking is True
    assert gen_ext.max_tokens == 200
    assert events_ext[-1].retrieval_debug is not None
    assert events_ext[-1].retrieval_debug.response_style == "extractive"


def test_pipeline_normalizes_comma_citations_before_verification() -> None:
    c10 = _make_candidate(10, "Бюджет проекта Альфа составляет 1500000 рублей.")
    c11 = _make_candidate(11, "Срок завершения проекта Альфа — 31.12.2026.")
    done = models.TokenDelta(
        text="Бюджет проекта Альфа составляет 1500000 рублей со сроком до 31.12.2026 [10, 11].",
        is_finished=True,
        finish_reason="stop",
    )
    pipeline, _, _, ws, embedder, llm_profile, rt = _make_harness(
        candidates=[c10, c11],
        scripts=[[done]],
    )
    events = list(
        pipeline.stream_ask(
            workspace=ws,
            query="Каковы бюджет и срок проекта Альфа?",
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=rt,
            enable_thinking=False,
        )
    )
    verif = events[-1]
    assert verif.event_type == "verification"
    assert "[10][11]" in verif.text
    assert verif.verification is not None
    assert verif.verification.verdict == models.VerificationVerdict.VERIFIED
