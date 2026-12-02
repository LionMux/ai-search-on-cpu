"""Unit tests for thinking loop guard, compact planning, overlap dedup, and RAG prompt builders."""

from __future__ import annotations

from aisearch.core import prompts, thinking_guard
from aisearch.domain import models


def _candidate(
    chunk_id: int,
    source_name: str,
    text: str,
    page: int = 1,
) -> models.RetrievalCandidate:
    chunk = models.SourceChunk(
        chunk_id=chunk_id,
        source_id=f"src-{source_name}",
        workspace_id="ws-1",
        chunk_index=chunk_id,
        text=text,
        span=models.EvidenceSpan(page_number=page, char_start=0, char_end=len(text)),
        chunking_version="v1",
        source_name=source_name,
    )
    return models.RetrievalCandidate(chunk=chunk, dense_score=0.85, rrf_score=0.04)


def test_loop_detector_catches_repeated_latex_formula_and_self_correction() -> None:
    """Detector triggers loop_detected on 4x repeated LaTeX formula + Self-Correction."""
    detector = thinking_guard.ThinkingLoopDetector()
    formula = r"$x = \frac{L}{2} + \frac{v^2 (t_1 - t_2)}{2}$"
    chunks = [
        f"Основная формула волнового ОМП из [12]: {formula}.\n",
        f"*Self-Correction*: перепроверим формулу {formula} по фрагменту [12].\n",
        f"Wait, let me re-read the formula {formula} carefully.\n",
        f"*Self-Correction*: снова сверим {formula} и условия применения [15].\n",
    ]

    decision = thinking_guard.ThinkingGuardDecision(False, "", "")
    for chunk in chunks:
        decision = detector.feed(chunk)
        if decision.should_evict:
            break

    assert decision.should_evict is True
    assert decision.reason == "loop_detected"
    assert decision.compact_plan
    max_plan = thinking_guard.DEFAULT_THINKING_GUARD_CONFIG.compact_plan_max_chars
    assert len(decision.compact_plan) <= max_plan
    assert "self-correction" not in decision.compact_plan.lower()
    assert "wait, let me re-read" not in decision.compact_plan.lower()
    assert formula in detector.full_text


def test_loop_detector_catches_repeated_word_ngram_without_latex() -> None:
    """Detector triggers loop_detected when a normalized 6-word n-gram repeats >= 3 times."""
    detector = thinking_guard.ThinkingLoopDetector()
    repeated_phrase = "нужно проверить формулу расчёта сопротивления линии электропередачи "
    intro = "Анализируем фрагмент [7] про односторонний метод определения места повреждения.\n"
    detector.feed(intro)
    d1 = detector.feed(repeated_phrase)
    assert d1.should_evict is False
    d2 = detector.feed(repeated_phrase)
    assert d2.should_evict is False
    d3 = detector.feed(repeated_phrase)
    assert d3.should_evict is True
    assert d3.reason == "loop_detected"


def test_loop_detector_catches_repeated_self_correction_markers_with_varied_text() -> None:
    """Detector catches >=3 *Self-Correction* loops even when surrounding sentences differ."""
    detector = thinking_guard.ThinkingLoopDetector()
    chunks = [
        "Разбираем фрагменты по устройству ТОР 300 и фиксируем основные параметры защиты [3].\n",
        "*Self-Correction*: уточним значение уставки по напряжению в таблице 4 на странице 12.\n",
        "*Self-Correction*: проверим коэффициент трансформации тока по данным раздела 5.2.\n",
        "*Self-Correction*: сверим пределы погрешности измерения сопротивления линии [8].\n",
    ]
    decision = thinking_guard.ThinkingGuardDecision(False, "", "")
    for chunk in chunks:
        decision = detector.feed(chunk)
        if decision.should_evict:
            break
    assert decision.should_evict is True
    assert decision.reason == "loop_detected"
    assert "self-correction" not in decision.compact_plan.lower()


def test_loop_detector_triggers_on_max_reasoning_chars_budget() -> None:
    """Detector triggers budget_exceeded when non-repeating text exceeds max_reasoning_chars."""
    cfg = thinking_guard.ThinkingGuardConfig(max_reasoning_chars=300, min_chars_for_loop_check=240)
    detector = thinking_guard.ThinkingLoopDetector(cfg=cfg)
    lines = [
        f"Шаг {idx}: параметр блока {idx * 17} подтверждён в источнике [{idx}] без повторов.\n"
        for idx in range(1, 12)
    ]

    triggered: thinking_guard.ThinkingGuardDecision | None = None
    for line in lines:
        res = detector.feed(line)
        if res.should_evict:
            triggered = res
            break

    assert triggered is not None
    assert triggered.should_evict is True
    assert triggered.reason == "budget_exceeded"
    assert triggered.compact_plan
    assert len(triggered.compact_plan) <= cfg.compact_plan_max_chars


def test_loop_detector_does_not_false_positive_on_normal_reasoning() -> None:
    """Normal reasoning with repeated short symbols like $U_{\\text{кз}}$ must not evict."""
    detector = thinking_guard.ThinkingLoopDetector()
    normal_thoughts = (
        "1. Во фрагменте [10] описан односторонний ОМП по замеру $U_{\\text{кз}}$ и $I_1$.\n"
        "2. Реактивное сопротивление: $X = \\operatorname{Im}(U_{\\text{кз}} / I_1)$ [10].\n"
        "3. Во фрагменте [11] указано ограничение точности при переходном сопротивлении 100 Ом.\n"
        "4. Также $U_{\\text{кз}}$ измеряется с фильтрацией апериодической составляющей [12].\n"
        "5. Повторное упоминание $U_{\\text{кз}}$ и $U_{\\text{кз}}$ как символа нормально.\n"
        "6. Структурирую ответ: принцип работы, формула, ограничения точности.\n"
    )
    for step in range(0, len(normal_thoughts), 40):
        res = detector.feed(normal_thoughts[step : step + 40])
        assert res.should_evict is False
        assert res.reason == ""
    assert detector.full_text == normal_thoughts


def test_extract_compact_plan_filters_noise_duplicates_and_respects_budget() -> None:
    """Compact plan keeps <=6 unique informative lines, skips self-check noise, and fits budget."""
    raw = "\n".join([
        "Wait, let me re-read the context carefully.",
        "- Метод одностороннего ОМП измеряет ток и напряжение с одного конца линии [10].",
        "*Self-Correction*: check the citation again.",
        "- Метод одностороннего ОМП измеряет ток и напряжение с одного конца линии [10].",
        "Final check: verify units and formulas.",
        "2. Погрешность при переходном сопротивлении 100 Ом не превышает 2% [11].",
        "3. Двухсторонний метод требует синхронизации GPS/ГЛОНАСС по обоим концам [12].",
        "4. Волновой метод фиксирует время прихода фронтов электромагнитной волны [13].",
        "5. Температурный диапазон эксплуатации терминала от -40 до +55 градусов [14].",
        "6. Номинальный ток измерительных трансформаторов составляет 1 А или 5 А [15].",
        "7. Седьмая строка не должна поместиться из-за лимита в 6 тезисов [16].",
    ])
    plan = thinking_guard.extract_compact_plan(raw, max_chars=550)
    lines = plan.splitlines()
    assert 1 <= len(lines) <= 6
    assert len(plan) <= 550
    low = plan.lower()
    assert "wait" not in low
    assert "self-correction" not in low
    assert "final check" not in low
    assert "[10]" in plan and "[11]" in plan
    assert plan.count("[10]") == 1
    assert "[16]" not in plan

    tight = thinking_guard.extract_compact_plan(raw, max_chars=120)
    assert len(tight) <= 120
    assert tight

    noise_only = "Wait...\n*Self-Correction*: double check\nFinal check: ok\nLet me re-read [1]"
    assert thinking_guard.extract_compact_plan(noise_only, max_chars=300) == ""


def test_deduplicate_continuation_overlap_handles_word_mid_word_and_safe_edges() -> None:
    """Overlap deduplication cleans mid-word, multi-word, whitespace, and LaTeX joins safely."""
    # Mid-word truncation
    assert (
        thinking_guard.deduplicate_continuation_overlap(
            "Алгоритм использует реактивное сопротив",
            "сопротивление линии $X_1$ [12].",
        )
        == "ление линии $X_1$ [12]."
    )
    assert (
        thinking_guard.deduplicate_continuation_overlap(
            "Линия электропереда",
            "передачи напряжением 220 кВ [7].",
        )
        == "чи напряжением 220 кВ [7]."
    )
    # Multi-word overlap
    assert (
        thinking_guard.deduplicate_continuation_overlap(
            "Расстояние до места повреждения",
            "до места повреждения вычисляется по формуле [5].",
        )
        == " вычисляется по формуле [5]."
    )
    # Trailing/leading whitespace overlap with clean spacing
    assert (
        thinking_guard.deduplicate_continuation_overlap(
            "Применяется метод расчёта ",
            "метод расчёта ОМП [4].",
        )
        == "ОМП [4]."
    )
    assert (
        thinking_guard.deduplicate_continuation_overlap(
            "Применяется метод расчёта",
            " расчёта ОМП [4].",
        )
        == " ОМП [4]."
    )
    # Short word-boundary overlap (2-3 chars)
    assert (
        thinking_guard.deduplicate_continuation_overlap(
            "Метод ОМП",
            "ОМП позволяет определить зону [1].",
        )
        == " позволяет определить зону [1]."
    )
    # LaTeX overlap across boundary
    assert (
        thinking_guard.deduplicate_continuation_overlap(
            r"Формула $x = \frac{L}{2}",
            r"$x = \frac{L}{2} + \Delta x$ [3].",
        )
        == r" + \Delta x$ [3]."
    )
    # Safe non-overlaps must NOT corrupt words or numbers
    assert (
        thinking_guard.deduplicate_continuation_overlap("Значение равно 10", "100 В")
        == "100 В"
    )
    assert (
        thinking_guard.deduplicate_continuation_overlap("Это система ", "тема урока")
        == "тема урока"
    )
    assert (
        thinking_guard.deduplicate_continuation_overlap("Выбран метод ", "методика расчёта")
        == "методика расчёта"
    )
    assert (
        thinking_guard.deduplicate_continuation_overlap("Ток в цепи", " возрастает при КЗ [2].")
        == " возрастает при КЗ [2]."
    )


def test_build_rag_messages_groups_multiple_documents_and_keeps_single_compact() -> None:
    """Multi-document candidates get grouped headers; single-document format stays compact."""
    single_cands = [
        _candidate(10, "TOR300.pdf", "Односторонний ОМП в ТОР 300.", page=1),
        _candidate(11, "TOR300.pdf", "Формула реактивного сопротивления.", page=2),
    ]
    single_msgs = prompts.build_rag_messages("Как работает ОМП?", single_cands, language="ru")
    assert "=== Документ:" not in single_msgs[-1].content
    assert "[10]" in single_msgs[-1].content and "[11]" in single_msgs[-1].content
    assert "НЕ смешивай" in single_msgs[0].content

    multi_cands = [
        _candidate(10, "TOR300.pdf", "Первый фрагмент ТОР 300.", page=1),
        _candidate(20, "Bresler.pdf", "Фрагмент Бреслер.", page=5),
        _candidate(11, "TOR300.pdf", "Второй фрагмент ТОР 300.", page=3),
    ]
    multi_msgs = prompts.build_rag_messages("Сравни ОМП", multi_cands, language="ru")
    user_text = multi_msgs[-1].content
    tor_pos = user_text.index("=== Документ: TOR300.pdf ===")
    bresler_pos = user_text.index("=== Документ: Bresler.pdf ===")
    pos_10 = user_text.index("[10]")
    pos_11 = user_text.index("[11]")
    pos_20 = user_text.index("[20]")
    assert tor_pos < pos_10 < pos_11 < bresler_pos < pos_20

    en_msgs = prompts.build_rag_messages("Compare methods", multi_cands, language="en")
    assert "=== Document: TOR300.pdf ===" in en_msgs[-1].content
    assert "=== Document: Bresler.pdf ===" in en_msgs[-1].content
    assert "DO NOT merge" in en_msgs[0].content


def test_evicted_and_continuation_messages_preserve_prefix_and_gemma_role_alternation() -> None:
    """Pass-2 eviction and continuation preserve base_messages byte-for-byte and alternate roles."""
    cands = [_candidate(12, "TOR300.pdf", "Точность ОМП 2%.", page=4)]
    history = [
        models.ChatMessage(role="user", content="Какие функции есть в ТОР 300?"),
        models.ChatMessage(role="assistant", content="ОМП и защита линии [12]."),
    ]
    base = prompts.build_rag_messages(
        query="Какая точность ОМП?",
        candidates=cands,
        language="ru",
        history=history,
    )

    evicted = prompts.build_evicted_answer_messages(
        base_messages=base,
        compact_plan="Точность ОМП составляет 2% по [12].",
        language="ru",
    )
    assert evicted[: len(base)] == base
    assert [m.role for m in evicted] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "2%" in evicted[-2].content
    assert "[chunk_id]" in evicted[-1].content

    evicted_empty = prompts.build_evicted_answer_messages(
        base_messages=base,
        compact_plan="   ",
        language="en",
    )
    assert evicted_empty[: len(base)] == base
    assert evicted_empty[-2].role == "assistant" and evicted_empty[-2].content.strip()
    assert evicted_empty[-1].role == "user"

    long_partial = "Первая часть ответа " * 60 + "обрыв на полусло"
    continued = prompts.build_continuation_messages(
        base_messages=base,
        partial_answer=long_partial,
        language="ru",
        tail_chars=120,
    )
    assert continued[: len(base)] == base
    assert [m.role for m in continued] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert len(continued[-2].content) <= 120
    assert long_partial.endswith(continued[-2].content)
    assert "места обрыва" in continued[-1].content
