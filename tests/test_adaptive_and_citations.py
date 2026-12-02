"""Tests for adaptive context selection, follow-up enrichment, and citation renumbering."""

from __future__ import annotations

from aisearch.core import adaptive_context, citation_verifier
from aisearch.domain import models


def _cand(cid: int, text: str, score: float) -> models.RetrievalCandidate:
    chunk = models.SourceChunk(
        chunk_id=cid,
        source_id="src-1",
        workspace_id="global",
        chunk_index=cid,
        text=text,
        span=models.EvidenceSpan(page_number=cid, char_start=0, char_end=len(text)),
        chunking_version="v1",
        token_estimate=180,
        source_name="TOR300.pdf",
    )
    return models.RetrievalCandidate(chunk=chunk, dense_score=score, rrf_score=0.03)


def test_adaptive_context_selects_diverse_chunks_and_scales_budget() -> None:
    """Knee detection drops low-relevance tail and MMR prefers distinct content over duplicates."""
    candidates = [
        _cand(10, "Алгоритм одностороннего ОМП использует замеры тока и напряжения.", 0.82),
        _cand(11, "Алгоритм одностороннего ОМП использует замеры тока и напряжения.", 0.81),
        _cand(
            12,
            "Формула реактивного сопротивления линии X1 учитывает переходное сопротивление.",
            0.79,
        ),
        _cand(
            13,
            "Уставка срабатывания и ограничения точности при переходном сопротивлении 100 Ом.",
            0.78,
        ),
        _cand(14, "Нерелевантный фрагмент про историю создания завода.", 0.55),
    ]
    res = adaptive_context.select_adaptive_context(
        candidates=candidates,
        query="Расскажи подробно про алгоритм одностороннего ОМП и формулы",
        answer_floor_threshold=0.67,
        token_budget=2500,
    )
    ids = [c.chunk.chunk_id for c in res.selected]
    assert 14 not in ids
    assert 10 in ids and 12 in ids and 13 in ids
    assert res.detail_mode == "detailed"
    assert res.target_max_tokens > 900


def test_enrich_followup_query_appends_salient_terms() -> None:
    """Anaphoric follow-up ('в этом устройстве') pulls key entities from prior user turn."""
    history = [
        models.ChatMessage(role="user", content="какие виды ОМП есть у ТОР 300"),
        models.ChatMessage(role="assistant", content="Односторонний и двухсторонний ОМП."),
    ]
    enriched = adaptive_context.enrich_followup_query(
        "расскажи про алгоритм одностороннего ОМП в этом устройстве",
        history,
    )
    assert "ТОР" in enriched and "300" in enriched


def test_renumber_citations_creates_sequential_numbers_in_order() -> None:
    """Raw [chunk_id] citations remap cleanly to sequential [1], [2] matching cited sources."""
    cands = [
        _cand(722, "Односторонний ОМП в ТОР 300.", 0.80),
        _cand(187, "Уравнение одностороннего ОМП.", 0.78),
        _cand(999, "Неиспользованный фрагмент.", 0.75),
    ]
    text = "Сначала описан метод [187], затем особенности ТОР 300 [722] и снова [187]."
    remapped, ordered = citation_verifier.renumber_citations(text, cands)
    assert remapped == "Сначала описан метод [1], затем особенности ТОР 300 [2] и снова [1]."
    assert [(n, c.chunk.chunk_id) for n, c in ordered] == [(1, 187), (2, 722)]
