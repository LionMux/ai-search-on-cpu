"""Deterministic post-generation citation and factual consistency verifier."""

from __future__ import annotations

import re
from collections.abc import Sequence

from markdown_it import MarkdownIt

from aisearch.core import config
from aisearch.domain import models

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_NUMBER_RE = re.compile(r"(?<![A-Za-zА-Яа-яЁё_])\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?%?")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})\b"
)
_ENTITY_RE = re.compile(
    r"\b(?:[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9-]{1,}|[A-ZА-ЯЁ0-9]{2,}(?:-[A-ZА-ЯЁ0-9]+)*)\b"
)
_WHITESPACE_RE = re.compile(r"\s+")


class CitationVerifier:
    """Verifies [chunk_id] citations and factual markers against retrieved chunks without LLM."""

    def __init__(
        self,
        verifier_cfg: config.CitationVerifierConfig = config.DEFAULT_CORE_CONFIG.verifier,
    ) -> None:
        self._cfg = verifier_cfg
        self._md = MarkdownIt("commonmark")

    def verify(
        self,
        answer_text: str,
        candidates: Sequence[models.RetrievalCandidate],
    ) -> models.CitationCheckResult:
        """Split answer into sentences and deterministically verify citations and facts."""
        chunk_map: dict[int, str] = {}
        for idx, candidate in enumerate(candidates):
            chunk = candidate.chunk
            cid = chunk.chunk_id if chunk.chunk_id is not None else chunk.chunk_index
            enriched_source = f"{chunk.source_name} {chunk.relative_path} {chunk.text}"
            chunk_map[cid] = self._normalize_text(enriched_source)
            if chunk.chunk_id is None:
                chunk_map[idx] = self._normalize_text(enriched_source)

        sentences = self._split_sentences(answer_text)
        if not sentences:
            return models.CitationCheckResult(
                verdict=models.VerificationVerdict.UNVERIFIED_RETRACT,
                sentences=(),
                cited_chunk_ids=(),
                verified_count=0,
                total_checked_count=0,
                warning_message=self._cfg.unverified_retract_message_ru,
            )

        results: list[models.SentenceVerification] = []
        all_cited: list[int] = []
        verified_count = 0
        checked_count = 0

        for idx, sentence in enumerate(sentences):
            stripped_s = sentence.strip()
            cited_ids = self._extract_citation_ids(sentence)
            # Skip structural section headers and list lead-ins ending with ':' (no factual claim)
            if stripped_s.endswith(":") and not cited_ids:
                continue
            for cid in cited_ids:
                if cid not in all_cited:
                    all_cited.append(cid)

            facts = self._extract_factual_markers(sentence)
            has_claims = bool(cited_ids or facts)
            if not has_claims:
                continue

            checked_count += 1
            missing = tuple(cid for cid in cited_ids if cid not in chunk_map)
            valid_cids = [cid for cid in cited_ids if cid in chunk_map]

            if not valid_cids:
                reason = (
                    f"Отсутствуют в контексте: {missing}"
                    if missing
                    else "Отсутствует ссылка [chunk_id] для фактического утверждения"
                )
                results.append(
                    models.SentenceVerification(
                        sentence_index=idx,
                        sentence_text=sentence,
                        cited_chunk_ids=cited_ids,
                        is_supported=False,
                        missing_citations=missing,
                        unmatched_facts=facts,
                        reason=reason,
                    )
                )
                continue

            combined_source = " ".join(chunk_map[cid] for cid in valid_cids)
            unmatched = self._find_unmatched_facts(facts, combined_source)
            is_supported = (not missing) and (not unmatched)
            if is_supported:
                verified_count += 1
                reason = ""
            else:
                parts: list[str] = []
                if missing:
                    parts.append(f"неизвестные ссылки {missing}")
                if unmatched:
                    parts.append(f"не найдены факты: {', '.join(unmatched)}")
                reason = "; ".join(parts)

            results.append(
                models.SentenceVerification(
                    sentence_index=idx,
                    sentence_text=sentence,
                    cited_chunk_ids=cited_ids,
                    is_supported=is_supported,
                    missing_citations=missing,
                    unmatched_facts=unmatched,
                    reason=reason,
                )
            )

        if checked_count == 0:
            verdict = (
                models.VerificationVerdict.VERIFIED
                if all_cited
                else models.VerificationVerdict.UNVERIFIED_RETRACT
            )
            warning = "" if verdict == models.VerificationVerdict.VERIFIED else (
                self._cfg.unverified_retract_message_ru
            )
        elif verified_count == checked_count:
            verdict = models.VerificationVerdict.VERIFIED
            warning = self._cfg.verified_message_ru
        elif verified_count > 0:
            verdict = models.VerificationVerdict.PARTIAL_MISMATCH
            warning = self._cfg.partial_mismatch_message_ru
        else:
            verdict = models.VerificationVerdict.UNVERIFIED_RETRACT
            warning = self._cfg.unverified_retract_message_ru

        return models.CitationCheckResult(
            verdict=verdict,
            sentences=tuple(results),
            cited_chunk_ids=tuple(all_cited),
            verified_count=verified_count,
            total_checked_count=checked_count,
            warning_message=warning,
        )

    def apply_verdict(
        self,
        answer_text: str,
        check_result: models.CitationCheckResult,
        retract_message: str | None = None,
    ) -> str:
        """Annotate unsupported sentences on partial mismatch or retract entirely if unverified."""
        if check_result.verdict == models.VerificationVerdict.VERIFIED:
            return answer_text
        if check_result.verdict == models.VerificationVerdict.UNVERIFIED_RETRACT:
            return retract_message or self._cfg.unverified_retract_message_ru

        bad_texts = {
            item.sentence_text: item.reason
            for item in check_result.sentences
            if not item.is_supported
        }
        updated = answer_text
        for bad_sentence, reason in bad_texts.items():
            suffix = self._cfg.unverified_inline_warning_ru
            if reason:
                suffix = f"{suffix} ({reason})"
            if bad_sentence in updated:
                updated = updated.replace(bad_sentence, f"{bad_sentence} {suffix}", 1)
                continue
            # Markdown-formatted line fallback (e.g. "*   **Text** [5].")
            lines = updated.splitlines()
            replaced = False
            for idx, line in enumerate(lines):
                plain_line = " ".join(self._extract_plain_blocks(line))
                if bad_sentence in plain_line and suffix not in line:
                    lines[idx] = f"{line} {suffix}"
                    replaced = True
                    break
            if replaced:
                updated = "\n".join(lines)
        return updated

    def _extract_plain_blocks(self, markdown_text: str) -> list[str]:
        """Parse Markdown via markdown-it-py and return plain text blocks without markup."""
        tokens = self._md.parse(markdown_text)
        blocks: list[str] = []
        for token in tokens:
            if token.type == "inline":
                parts: list[str] = []
                if token.children:
                    for child in token.children:
                        if child.type in ("text", "code_inline"):
                            parts.append(child.content)
                        elif child.type == "softbreak":
                            parts.append(" ")
                        elif child.type == "hardbreak":
                            parts.append("\n")
                else:
                    parts.append(token.content)
                plain = "".join(parts).strip()
                if plain:
                    blocks.append(plain)
            elif token.type in ("fence", "code_block"):
                plain = token.content.strip()
                if plain:
                    blocks.append(plain)
        return blocks

    def _split_sentences(self, text: str) -> list[str]:
        """Split Markdown text into plain sentences respecting abbreviations and decimals."""
        cleaned = text.strip()
        if not cleaned:
            return []

        blocks = self._extract_plain_blocks(cleaned)
        if not blocks:
            blocks = [cleaned]

        sentences: list[str] = []
        for block in blocks:
            sentences.extend(self._split_plain_block(block))
        return sentences

    def _split_plain_block(self, cleaned: str) -> list[str]:
        """Split a plain block into sentences respecting abbreviations and decimal/date dots."""
        sentences: list[str] = []
        buf: list[str] = []
        n = len(cleaned)
        i = 0

        while i < n:
            ch = cleaned[i]
            buf.append(ch)
            if ch in ".!?\n":
                current = "".join(buf).strip()
                if ch == "\n":
                    if len(current) >= self._cfg.min_sentence_length:
                        sentences.append(current)
                    buf.clear()
                elif ch in "!?":
                    next_ch = cleaned[i + 1] if i + 1 < n else " "
                    if next_ch.isspace() or i + 1 == n:
                        if len(current) >= self._cfg.min_sentence_length:
                            sentences.append(current)
                        buf.clear()
                else:
                    # Period: check it is not inside a number/date or known abbreviation
                    prev_ch = cleaned[i - 1] if i > 0 else ""
                    next_ch = cleaned[i + 1] if i + 1 < n else ""
                    is_numeric_dot = prev_ch.isdigit() and next_ch.isdigit()
                    lower_tail = (
                        current.lower().split()[-1].lstrip("([{\"'«")
                        if current.split()
                        else ""
                    )
                    is_abbrev = lower_tail in self._cfg.abbreviations
                    if not is_numeric_dot and not is_abbrev and (next_ch.isspace() or i + 1 == n):
                        if len(current) >= self._cfg.min_sentence_length:
                            sentences.append(current)
                        buf.clear()
            i += 1

        tail = "".join(buf).strip()
        if len(tail) >= self._cfg.min_sentence_length:
            sentences.append(tail)
        return sentences

    @staticmethod
    def _extract_citation_ids(sentence: str) -> tuple[int, ...]:
        """Extract all integer [chunk_id] references in order of appearance."""
        found: list[int] = []
        for match in _CITATION_GROUP_RE.finditer(sentence):
            raw_group = match.group(1)
            for token in raw_group.split(","):
                stripped = token.strip()
                if stripped.isdigit():
                    cid = int(stripped)
                    if cid not in found:
                        found.append(cid)
        return tuple(found)

    def _extract_factual_markers(self, sentence: str) -> tuple[str, ...]:
        """Extract normalized dates, numbers, percentages, and capitalized entities."""
        without_cites = _CITATION_GROUP_RE.sub(" ", sentence)
        markers: list[str] = []

        for date_match in _DATE_RE.finditer(without_cites):
            norm_date = self._normalize_number_or_date(date_match.group(0))
            if norm_date and norm_date not in markers:
                markers.append(norm_date)

        # Remove dates before scanning standalone numbers so date components aren't duplicated
        no_dates = _DATE_RE.sub(" ", without_cites)
        for num_match in _NUMBER_RE.finditer(no_dates):
            norm_num = self._normalize_number_or_date(num_match.group(0))
            if norm_num and norm_num not in markers:
                markers.append(norm_num)

        for idx, ent_match in enumerate(_ENTITY_RE.finditer(no_dates)):
            token = ent_match.group(0)
            if len(token) < self._cfg.min_entity_length:
                continue
            if not any(ch.isalpha() for ch in token):
                continue
            if token in self._cfg.ignore_capitalized_words:
                continue
            # Ignore a plain Title-cased word at the very start of the sentence unless all-caps/code
            if (
                idx == 0
                and ent_match.start() <= 2
                and not token.isupper()
                and "-" not in token
                and not any(c.isdigit() for c in token)
            ):
                continue
            norm_ent = token.lower()
            if norm_ent not in markers:
                markers.append(norm_ent)

        return tuple(markers)

    @staticmethod
    def _find_unmatched_facts(facts: Sequence[str], normalized_source: str) -> tuple[str, ...]:
        """Return facts not present in the normalized combined text of cited chunks."""
        unmatched: list[str] = []
        for fact in facts:
            if any(ch.isdigit() for ch in fact):
                variants = [fact]
                if fact.endswith("%"):
                    variants.append(fact[:-1])
                matched = False
                for variant in variants:
                    if not variant:
                        continue
                    pattern = rf"(?<![0-9a-zа-яё]){re.escape(variant)}(?![0-9a-zа-яё])"
                    if re.search(pattern, normalized_source):
                        matched = True
                        break
                if not matched:
                    unmatched.append(fact)
                continue

            if fact in normalized_source:
                continue
            # Handle Russian inflection stems for capitalized names/organizations (prefix match >=5)
            if len(fact) >= 6 and fact.isalpha() and fact[:5] in normalized_source:
                continue
            unmatched.append(fact)
        return tuple(unmatched)

    @staticmethod
    def _normalize_number_or_date(raw: str) -> str:
        """Normalize thousands separators and decimal commas."""
        cleaned = raw.replace("\u00a0", "").replace(" ", "").replace(",", ".").lower()
        return cleaned

    @classmethod
    def _normalize_text(cls, text: str) -> str:
        """Normalize source chunk text for deterministic substring verification."""
        # Collapse spaces inside large numbers such as '1 500 000' -> '1500000'
        collapsed_nums = re.sub(r"(?<=\d)[ \u00a0](?=\d{3}\b)", "", text)
        collapsed_nums = re.sub(r"(?<=\d),(?=\d)", ".", collapsed_nums)
        return _WHITESPACE_RE.sub(" ", collapsed_nums).strip().lower()


def renumber_citations(
    answer_text: str,
    candidates: Sequence[models.RetrievalCandidate],
) -> tuple[str, list[tuple[int, models.RetrievalCandidate]]]:
    """Remap raw [chunk_id] references in answer_text to sequential [1], [2], ... citations."""
    cand_by_id: dict[int, models.RetrievalCandidate] = {}
    for cand in candidates:
        cid = cand.chunk.chunk_id if cand.chunk.chunk_id is not None else cand.chunk.chunk_index
        if cid not in cand_by_id:
            cand_by_id[cid] = cand

    order_map: dict[int, int] = {}
    ordered_cited: list[tuple[int, models.RetrievalCandidate]] = []

    def _replace_group(match: re.Match[str]) -> str:
        raw_ids = [tok.strip() for tok in match.group(1).split(",") if tok.strip().isdigit()]
        if not raw_ids:
            return match.group(0)
        mapped_tokens: list[str] = []
        for raw in raw_ids:
            cid = int(raw)
            if cid not in cand_by_id:
                mapped_tokens.append(f"[{cid}]")
                continue
            if cid not in order_map:
                num = len(ordered_cited) + 1
                order_map[cid] = num
                ordered_cited.append((num, cand_by_id[cid]))
            mapped_tokens.append(f"[{order_map[cid]}]")
        return "".join(mapped_tokens)

    remapped_text = _CITATION_GROUP_RE.sub(_replace_group, answer_text)
    return remapped_text, ordered_cited
