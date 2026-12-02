"""Pure-stdlib thinking loop detector, thought-eviction planner, and overlap deduplicator."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from aisearch.core.config import DEFAULT_CORE_CONFIG, ThinkingGuardConfig

DEFAULT_THINKING_GUARD_CONFIG: ThinkingGuardConfig = DEFAULT_CORE_CONFIG.thinking_guard

_WORD_RE = re.compile(r"[0-9a-zа-яё]+(?:-[0-9a-zа-яё]+)*", re.IGNORECASE)
_LATEX_BLOCK_RE = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$"
    r"|(?<!\\)\$(?!\$)(.+?)(?<!\\)\$"
    r"|\\\((.+?)\\\)"
    r"|\\\[(.+?)\\\]",
    re.DOTALL,
)
_WHITESPACE_RE = re.compile(r"\s+")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•—–]+|\d+[.)])\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9$*\[-])")
_PREFIX_DELIM_CHARS = frozenset(" \t,:;.!?-–—*_`\"'()[]")


@dataclass(frozen=True)
class ThinkingGuardDecision:
    """Decision emitted after feeding a reasoning delta into ThinkingLoopDetector."""

    should_evict: bool
    reason: str
    compact_plan: str


def _normalize_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _normalize_latex_key(raw_inner: str) -> str:
    return _WHITESPACE_RE.sub("", raw_inner).lower()


def _is_significant_latex(key: str, cfg: ThinkingGuardConfig) -> bool:
    if len(key) >= cfg.long_latex_block_chars:
        return True
    if len(key) < cfg.min_latex_block_chars:
        return False
    return any(marker in key for marker in cfg.latex_formula_markers)


def _extract_latex_keys(text: str, cfg: ThinkingGuardConfig) -> list[str]:
    keys: list[str] = []
    for match in _LATEX_BLOCK_RE.finditer(text):
        raw = next((grp for grp in match.groups() if grp is not None), "")
        key = _normalize_latex_key(raw)
        if _is_significant_latex(key, cfg):
            keys.append(key)
    return keys


def _has_repeated_ngram(text: str, cfg: ThinkingGuardConfig) -> bool:
    words = [tok.lower() for tok in _WORD_RE.findall(text)]
    n = cfg.ngram_words
    if n <= 0 or len(words) < n:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    for idx in range(len(words) - n + 1):
        gram = tuple(words[idx : idx + n])
        counts[gram] += 1
        if counts[gram] >= cfg.max_ngram_repeats:
            return True
    return False


def _has_repeated_latex(text: str, cfg: ThinkingGuardConfig) -> bool:
    keys = _extract_latex_keys(text, cfg)
    if len(keys) < cfg.max_ngram_repeats:
        return False
    counts = Counter(keys)
    return any(count >= cfg.max_ngram_repeats for count in counts.values())


def _has_repeated_self_correction(text: str, cfg: ThinkingGuardConfig) -> bool:
    lowered = text.lower()
    for marker in cfg.self_correction_markers:
        if lowered.count(marker) >= cfg.max_ngram_repeats:
            return True
    return False


class ThinkingLoopDetector:
    """Incremental detector for reasoning loops and soft reasoning-budget exhaustion."""

    def __init__(
        self,
        cfg: ThinkingGuardConfig = DEFAULT_THINKING_GUARD_CONFIG,
    ) -> None:
        self._cfg = cfg
        self._chunks: list[str] = []
        self._total_chars: int = 0
        self._triggered: ThinkingGuardDecision | None = None

    @property
    def full_text(self) -> str:
        """Return all accumulated reasoning text fed so far."""
        return "".join(self._chunks)

    def feed(self, delta_text: str) -> ThinkingGuardDecision:
        """Append a reasoning delta and evaluate loop or soft-budget eviction criteria."""
        if delta_text:
            self._chunks.append(delta_text)
            self._total_chars += len(delta_text)

        if self._triggered is not None:
            return self._triggered

        if not delta_text:
            return ThinkingGuardDecision(
                should_evict=False,
                reason=self._cfg.reason_none,
                compact_plan="",
            )

        if self._total_chars >= self._cfg.min_chars_for_loop_check:
            accumulated = self.full_text
            if (
                _has_repeated_latex(accumulated, self._cfg)
                or _has_repeated_ngram(accumulated, self._cfg)
                or _has_repeated_self_correction(accumulated, self._cfg)
            ):
                plan = extract_compact_plan(
                    accumulated,
                    max_chars=self._cfg.compact_plan_max_chars,
                    cfg=self._cfg,
                )
                self._triggered = ThinkingGuardDecision(
                    should_evict=True,
                    reason=self._cfg.reason_loop_detected,
                    compact_plan=plan,
                )
                return self._triggered

        if self._total_chars > self._cfg.max_reasoning_chars:
            accumulated = self.full_text
            plan = extract_compact_plan(
                accumulated,
                max_chars=self._cfg.compact_plan_max_chars,
                cfg=self._cfg,
            )
            self._triggered = ThinkingGuardDecision(
                should_evict=True,
                reason=self._cfg.reason_budget_exceeded,
                compact_plan=plan,
            )
            return self._triggered

        return ThinkingGuardDecision(
            should_evict=False,
            reason=self._cfg.reason_none,
            compact_plan="",
        )


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _has_left_boundary(text: str, match_len: int) -> bool:
    if match_len >= len(text):
        return True
    return not _is_word_char(text[len(text) - match_len - 1])


def _has_right_boundary(text: str, match_len: int) -> bool:
    if match_len >= len(text):
        return True
    return not _is_word_char(text[match_len])


def _is_noise_line(cleaned: str, cfg: ThinkingGuardConfig) -> bool:
    probe = cleaned.lstrip(cfg.markdown_strip_chars).lower()
    if not probe:
        return True
    for prefix in cfg.noise_line_prefixes:
        if probe == prefix:
            return True
        if probe.startswith(prefix) and probe[len(prefix)] in _PREFIX_DELIM_CHARS:
            return True
    return any(sub in probe for sub in cfg.noise_substrings)


def _jaccard_words(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def _truncate_to_budget(text: str, max_chars: int, ellipsis: str) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= len(ellipsis):
        return text[:max_chars]
    limit = max_chars - len(ellipsis)
    cut = text[:limit]
    last_space = cut.rfind(" ")
    if last_space > limit // 2:
        cut = cut[:last_space]
    return f"{cut.rstrip()}{ellipsis}"


def extract_compact_plan(
    reasoning_text: str,
    max_chars: int = DEFAULT_THINKING_GUARD_CONFIG.compact_plan_max_chars,
    cfg: ThinkingGuardConfig = DEFAULT_THINKING_GUARD_CONFIG,
) -> str:
    """Deterministically extract up to 6 unique informative lines within max_chars."""
    if not reasoning_text or not reasoning_text.strip() or max_chars <= 0:
        return ""

    raw_lines = [line.strip() for line in reasoning_text.splitlines() if line.strip()]
    if len(raw_lines) == 1 and len(raw_lines[0]) > max_chars:
        raw_lines = [
            part.strip()
            for part in _SENTENCE_SPLIT_RE.split(raw_lines[0])
            if part.strip()
        ]

    selected: list[str] = []
    seen_keys: set[str] = set()
    seen_word_sets: list[set[str]] = []
    total_len = 0

    for raw in raw_lines:
        cleaned = _normalize_whitespace(_LIST_PREFIX_RE.sub("", raw))
        if len(cleaned) < cfg.min_plan_line_chars or _is_noise_line(cleaned, cfg):
            continue

        norm_key = cleaned.strip(cfg.markdown_strip_chars).lower()
        if not norm_key or norm_key in seen_keys:
            continue

        word_set = {tok.lower() for tok in _WORD_RE.findall(cleaned)}
        if word_set and any(
            _jaccard_words(word_set, prev) >= cfg.plan_jaccard_dedup_threshold
            for prev in seen_word_sets
        ):
            continue

        sep_len = 1 if selected else 0
        if total_len + sep_len + len(cleaned) > max_chars:
            if not selected:
                truncated = _truncate_to_budget(cleaned, max_chars, cfg.ellipsis)
                if truncated:
                    selected.append(truncated)
            break

        selected.append(cleaned)
        seen_keys.add(norm_key)
        if word_set:
            seen_word_sets.append(word_set)
        total_len += sep_len + len(cleaned)
        if len(selected) >= cfg.max_plan_lines:
            break

    return "\n".join(selected)


def deduplicate_continuation_overlap(
    existing_text: str,
    continuation_chunk: str,
    max_probe_chars: int = DEFAULT_THINKING_GUARD_CONFIG.overlap_probe_chars,
    cfg: ThinkingGuardConfig = DEFAULT_THINKING_GUARD_CONFIG,
) -> str:
    """Remove overlapping suffix/prefix between existing answer text and a continuation chunk."""
    if not existing_text or not continuation_chunk or max_probe_chars <= 0:
        return continuation_chunk

    tail = existing_text[-max_probe_chars:]
    max_k = min(len(tail), len(continuation_chunk), max_probe_chars)
    for k in range(max_k, 0, -1):
        if tail.endswith(continuation_chunk[:k]):
            left_ok = _has_left_boundary(tail, k)
            right_ok = _has_right_boundary(continuation_chunk, k)
            if k >= cfg.min_overlap_chars and (
                left_ok or (not tail[-1].isspace() and not right_ok)
            ):
                return continuation_chunk[k:]
            if k >= cfg.min_word_boundary_overlap_chars and left_ok and right_ok:
                return continuation_chunk[k:]

    existing_trimmed = existing_text.rstrip(" \t\r\n")
    cont_trimmed = continuation_chunk.lstrip(" \t\r\n")
    if (
        not existing_trimmed
        or not cont_trimmed
        or (existing_trimmed == existing_text and cont_trimmed == continuation_chunk)
    ):
        return continuation_chunk

    tail_trimmed = existing_trimmed[-max_probe_chars:]
    max_k2 = min(len(tail_trimmed), len(cont_trimmed), max_probe_chars)
    for k in range(max_k2, cfg.min_word_boundary_overlap_chars - 1, -1):
        if (
            tail_trimmed.endswith(cont_trimmed[:k])
            and _has_left_boundary(tail_trimmed, k)
            and _has_right_boundary(cont_trimmed, k)
        ):
            remainder = cont_trimmed[k:]
            has_dup_sep = (
                (existing_text.endswith("\n") and remainder.startswith("\n"))
                or (existing_text.endswith((" ", "\t")) and remainder.startswith((" ", "\t")))
            )
            if has_dup_sep:
                remainder = remainder[1:]
            return remainder

    return continuation_chunk
