"""Mathematical adaptive context selection (score-drop + knee + MMR) and follow-up enrichment."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from aisearch.domain import models

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё-]{2,}")

_FOLLOWUP_MARKERS = frozenset({
    "этом", "этого", "этой", "этих", "этот", "эта", "это", "эти",
    "нем", "нём", "него", "нее", "неё", "них", "ним", "ней",
    "он", "она", "оно", "они", "его", "ее", "её", "их",
    "там", "тут", "здесь", "подробнее", "детальнее", "дальше",
    "данный", "данного", "данном", "указанный", "указанном",
    "this", "that", "these", "those", "it", "its", "they", "more", "details",
})

_STOP_WORDS = frozenset({
    "какие", "какой", "какая", "какое", "каких", "что", "как", "где", "когда",
    "почему", "зачем", "кто", "есть", "был", "была", "были", "будет", "для",
    "при", "про", "над", "под", "без", "или", "если", "чем", "так", "уже",
    "еще", "ещё", "расскажи", "опиши", "объясни", "покажи", "напиши", "скажи",
    "what", "which", "how", "where", "when", "why", "who", "are", "the", "and",
    "for", "with", "about", "explain", "describe", "tell",
})

_DETAILED_QUERY_MARKERS = (
    "расскажи", "подробн", "детальн", "алгоритм", "принцип", "метод", "как работа",
    "сравни", "отличи", "формул", "уравнен", "этап", "шаг", "структур", "архитектур",
    "explain", "describe", "algorithm", "detailed", "compare", "formula", "how does",
)


@dataclass(frozen=True)
class AdaptiveContextConfig:
    """Hyperparameters for adaptive score-drop, knee detection, MMR, and answer budget."""

    min_chunks: int = 3
    max_chunks: int = 10
    score_drop_delta: float = 0.09
    knee_min_gap: float = 0.045
    knee_sigma_factor: float = 1.4
    mmr_lambda: float = 0.72
    max_context_tokens_16gb: int = 2000
    max_context_tokens_32gb: int = 2800
    base_answer_tokens: int = 420
    tokens_per_chunk: int = 130
    detailed_multiplier: float = 1.35
    max_answer_tokens: int = 1800
    coherent_multiplier: float = 1.25
    coherent_max_answer_tokens: int = 2400
    thinking_bonus_tokens: int = 1024


@dataclass(frozen=True)
class AdaptiveSelectionResult:
    """Selected context candidates plus computed answer token budget and diagnostics."""

    selected: tuple[models.RetrievalCandidate, ...]
    target_max_tokens: int
    score_cutoff: float
    knee_index: int | None
    detail_mode: str


DEFAULT_ADAPTIVE_CONFIG = AdaptiveContextConfig()


def _tokenize_set(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text)}


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def is_detailed_query(query: str) -> bool:
    """Return True when the user asks for an algorithm, explanation, comparison, or formulas."""
    lowered = query.lower()
    return any(marker in lowered for marker in _DETAILED_QUERY_MARKERS)


def enrich_followup_query(
    query: str,
    history: Sequence[models.ChatMessage],
) -> str:
    """Enrich anaphoric or short follow-up queries with salient terms from the prior user turn."""
    clean = query.strip()
    if not clean or not history:
        return clean

    prior_user_texts = [
        m.content.strip() for m in history if m.role == "user" and m.content.strip()
    ]
    if not prior_user_texts:
        return clean

    cur_tokens = [t.lower() for t in _TOKEN_RE.findall(clean)]
    needs_context = len(cur_tokens) <= 5 or any(tok in _FOLLOWUP_MARKERS for tok in cur_tokens)
    if not needs_context:
        return clean

    cur_set = set(cur_tokens)
    prev_text = prior_user_texts[-1]
    salient: list[str] = []
    for raw_tok in _TOKEN_RE.findall(prev_text):
        low = raw_tok.lower()
        if low in _STOP_WORDS or low in _FOLLOWUP_MARKERS or low in cur_set:
            continue
        if len(raw_tok) < 2:
            continue
        if raw_tok not in salient:
            salient.append(raw_tok)
        if len(salient) >= 5:
            break

    if not salient:
        return clean
    return f"{clean} ({' '.join(salient)})"


def select_adaptive_context(
    candidates: Sequence[models.RetrievalCandidate],
    query: str,
    answer_floor_threshold: float,
    token_budget: int,
    cfg: AdaptiveContextConfig = DEFAULT_ADAPTIVE_CONFIG,
    response_style: models.ResponseStyle | str = models.ResponseStyle.COHERENT,
) -> AdaptiveSelectionResult:
    """Select context chunks via score-drop, knee detection, and MMR; compute max_tokens."""
    if not candidates:
        return AdaptiveSelectionResult(
            selected=(),
            target_max_tokens=cfg.base_answer_tokens,
            score_cutoff=answer_floor_threshold,
            knee_index=None,
            detail_mode="concise",
        )

    ordered = sorted(
        candidates,
        key=lambda c: (c.dense_score, c.rrf_score),
        reverse=True,
    )
    peak = ordered[0].dense_score
    score_cutoff = max(answer_floor_threshold, peak - cfg.score_drop_delta)

    # Detect sharp relevance drop ("knee") among candidates after min_chunks
    gaps = [
        max(0.0, ordered[i].dense_score - ordered[i + 1].dense_score)
        for i in range(len(ordered) - 1)
    ]
    knee_index: int | None = None
    if len(gaps) >= cfg.min_chunks:
        mean_gap = sum(gaps) / len(gaps)
        variance = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
        sigma = math.sqrt(variance)
        knee_threshold = max(cfg.knee_min_gap, mean_gap + cfg.knee_sigma_factor * sigma)
        for idx in range(cfg.min_chunks - 1, len(gaps)):
            if gaps[idx] >= knee_threshold:
                knee_index = idx + 1
                break

    # Build eligible pool respecting score_cutoff and knee_index, keeping at least min_chunks
    pool: list[models.RetrievalCandidate] = []
    for idx, cand in enumerate(ordered):
        if idx < cfg.min_chunks:
            pool.append(cand)
            continue
        if knee_index is not None and idx >= knee_index:
            break
        if cand.dense_score < score_cutoff:
            break
        pool.append(cand)
        if len(pool) >= cfg.max_chunks * 2:
            break

    # MMR selection over eligible pool within token_budget and [min_chunks, max_chunks]
    token_sets = [_tokenize_set(c.chunk.text) for c in pool]
    min_score = min(c.dense_score for c in pool)
    score_span = max(1e-6, peak - min_score)

    selected_indices: list[int] = []
    used_tokens = 0
    remaining = list(range(len(pool)))

    while remaining and len(selected_indices) < cfg.max_chunks:
        best_pos = 0
        best_mmr = -1e9
        for pos, idx in enumerate(remaining):
            rel = (pool[idx].dense_score - min_score) / score_span if len(pool) > 1 else 1.0
            if not selected_indices:
                mmr_val = rel
            else:
                max_sim = max(
                    _jaccard_similarity(token_sets[idx], token_sets[s_idx])
                    for s_idx in selected_indices
                )
                mmr_val = cfg.mmr_lambda * rel - (1.0 - cfg.mmr_lambda) * max_sim
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_pos = pos

        chosen_idx = remaining.pop(best_pos)
        chosen = pool[chosen_idx]
        # Cyrillic & technical PDFs tokenize at ~1.9 chars/token; guard against under-estimation.
        est_tokens = max(
            chosen.chunk.token_estimate,
            int(len(chosen.chunk.text) / 1.9) + 24,
        )
        if selected_indices and len(selected_indices) >= cfg.min_chunks and (
            used_tokens + est_tokens > token_budget
        ):
            continue
        selected_indices.append(chosen_idx)
        used_tokens += est_tokens

    selected = tuple(pool[i] for i in selected_indices)
    detailed = is_detailed_query(query) or len(selected) >= 5
    raw_budget = cfg.base_answer_tokens + len(selected) * cfg.tokens_per_chunk
    if detailed:
        raw_budget = int(raw_budget * cfg.detailed_multiplier)
    style = models.ResponseStyle.normalize(response_style)
    if style == models.ResponseStyle.COHERENT:
        raw_budget = int(raw_budget * cfg.coherent_multiplier)
        cap = min(cfg.coherent_max_answer_tokens, max(256, token_budget // 2))
        target_max_tokens = max(cfg.base_answer_tokens, min(cap, raw_budget))
    else:
        target_max_tokens = max(cfg.base_answer_tokens, min(cfg.max_answer_tokens, raw_budget))

    return AdaptiveSelectionResult(
        selected=selected,
        target_max_tokens=target_max_tokens,
        score_cutoff=round(score_cutoff, 4),
        knee_index=knee_index,
        detail_mode="detailed" if detailed else "concise",
    )
