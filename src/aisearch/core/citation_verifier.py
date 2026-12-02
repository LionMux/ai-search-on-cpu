"""Deterministic post-generation citation and factual consistency verifier."""

from __future__ import annotations

import re
from collections.abc import Sequence

import snowballstemmer
from markdown_it import MarkdownIt

from aisearch.core import config
from aisearch.domain import models

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_MULTI_CITATION_BRACKET_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)+)\s*\]")
_LATEX_DISPLAY_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_LATEX_INLINE_RE = re.compile(r"\$(?!\s)([^$\n]+?)(?<!\s)\$")
_NUMBER_RE = re.compile(r"(?<![A-Za-zА-Яа-яЁё_])\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?%?")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})\b"
)
_ENTITY_RE = re.compile(
    r"\b(?:[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9-]{1,}|[A-ZА-ЯЁ0-9]{2,}(?:-[A-ZА-ЯЁ0-9]+)*)\b"
)
_CYRILLIC_CHAR_RE = re.compile(r"[А-Яа-яЁё]")
_WORD_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_citation_brackets(text: str) -> str:
    """Expand comma-separated citation brackets like [12, 15] into [12][15]."""
    def _expand(match: re.Match[str]) -> str:
        ids = [tok.strip() for tok in match.group(1).split(",") if tok.strip().isdigit()]
        return "".join(f"[{cid}]" for cid in ids) if ids else match.group(0)

    return _MULTI_CITATION_BRACKET_RE.sub(_expand, text)


class CitationVerifier:
    """Verifies [chunk_id] citations and factual markers against retrieved chunks without LLM."""

    def __init__(
        self,
        verifier_cfg: config.CitationVerifierConfig = config.DEFAULT_CORE_CONFIG.verifier,
    ) -> None:
        self._cfg = verifier_cfg
        self._md = MarkdownIt("commonmark")
        self._ru_stemmer = snowballstemmer.stemmer(self._cfg.stemmer_ru_lang)
        self._en_stemmer = snowballstemmer.stemmer(self._cfg.stemmer_en_lang)

    def verify(
        self,
        answer_text: str,
        candidates: Sequence[models.RetrievalCandidate],
    ) -> models.CitationCheckResult:
        """Split answer into paragraphs/sentences and deterministically verify citations."""
        chunk_map: dict[int, str] = {}
        chunk_stems_map: dict[int, set[str]] = {}
        for idx, candidate in enumerate(candidates):
            chunk = candidate.chunk
            cid = chunk.chunk_id if chunk.chunk_id is not None else chunk.chunk_index
            enriched_source = f"{chunk.source_name} {chunk.relative_path} {chunk.text}"
            norm_source = self._normalize_text(enriched_source)
            stems = self._extract_stem_set(norm_source)
            chunk_map[cid] = norm_source
            chunk_stems_map[cid] = stems
            if chunk.chunk_id is None:
                chunk_map[idx] = norm_source
                chunk_stems_map[idx] = stems

        paragraphs = self._split_paragraphs_and_sentences(answer_text)
        if not paragraphs:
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
        sentence_idx = 0

        for para_sentences in paragraphs:
            para_cited_ids: list[int] = []
            for s in para_sentences:
                for cid in self._extract_citation_ids(s):
                    if cid in chunk_map and cid not in para_cited_ids:
                        para_cited_ids.append(cid)

            for sentence in para_sentences:
                idx = sentence_idx
                sentence_idx += 1
                stripped_s = sentence.strip()
                cited_ids = self._extract_citation_ids(sentence)
                # Skip structural headers and list lead-ins ending with ':' (no factual claim)
                if stripped_s.endswith(":") and not cited_ids:
                    continue
                for cid in cited_ids:
                    if cid not in all_cited:
                        all_cited.append(cid)

                facts = self._extract_factual_markers(sentence)
                if not (cited_ids or facts):
                    continue

                checked_count += 1
                missing = tuple(cid for cid in cited_ids if cid not in chunk_map)
                valid_cids = [cid for cid in cited_ids if cid in chunk_map]

                if valid_cids:
                    combined_source = " ".join(chunk_map[cid] for cid in valid_cids)
                    combined_stems = set().union(*(chunk_stems_map[cid] for cid in valid_cids))
                    unmatched = self._find_unmatched_facts(facts, combined_source, combined_stems)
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
                    continue

                if not missing and self._cfg.inherit_paragraph_citations and para_cited_ids:
                    para_source = " ".join(chunk_map[cid] for cid in para_cited_ids)
                    para_stems = set().union(*(chunk_stems_map[cid] for cid in para_cited_ids))
                    unmatched = self._find_unmatched_facts(facts, para_source, para_stems)
                    sent_stems = self._extract_stem_set(self._mask_math_if_enabled(sentence))
                    overlap_ok = (
                        True
                        if not sent_stems
                        else (len(sent_stems & para_stems) / len(sent_stems))
                        >= self._cfg.min_paraphrase_stem_overlap
                    )
                    if not unmatched and overlap_ok:
                        verified_count += 1
                        results.append(
                            models.SentenceVerification(
                                sentence_index=idx,
                                sentence_text=sentence,
                                cited_chunk_ids=(),
                                is_supported=True,
                                missing_citations=(),
                                unmatched_facts=(),
                                reason="",
                            )
                        )
                        continue
                    unmatched_out = unmatched if unmatched else facts
                else:
                    unmatched_out = facts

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
                        unmatched_facts=unmatched_out,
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

    def _split_paragraphs_and_sentences(self, text: str) -> list[list[str]]:
        """Split Markdown text into paragraph-grouped plain sentences."""
        cleaned = text.strip()
        if not cleaned:
            return []

        blocks = self._extract_plain_blocks(cleaned)
        if not blocks:
            blocks = [cleaned]

        paragraphs: list[list[str]] = []
        for block in blocks:
            sents = self._split_plain_block(block)
            if sents:
                paragraphs.append(sents)
        return paragraphs

    def _split_sentences(self, text: str) -> list[str]:
        """Split Markdown text into plain sentences respecting abbreviations and decimals."""
        return [s for para in self._split_paragraphs_and_sentences(text) for s in para]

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

    def _stem_word(self, word: str) -> str:
        """Stem a single Russian or English token via Snowball."""
        token = word.strip().lower()
        if not token:
            return ""
        if _CYRILLIC_CHAR_RE.search(token):
            return str(self._ru_stemmer.stemWord(token))
        return str(self._en_stemmer.stemWord(token))

    def _mask_math_if_enabled(self, text: str) -> str:
        """Mask LaTeX math spans so algebraic variables do not trigger false entity errors."""
        if not self._cfg.mask_latex_math:
            return text
        masked = _LATEX_DISPLAY_RE.sub(" ", text)
        return _LATEX_INLINE_RE.sub(" ", masked)

    def _extract_stem_set(self, text: str) -> set[str]:
        """Extract content-word stems excluding stopwords and pure numbers."""
        cleaned = _CITATION_GROUP_RE.sub(" ", normalize_citation_brackets(text))
        stems: set[str] = set()
        for raw_tok in _WORD_TOKEN_RE.findall(cleaned.lower()):
            if raw_tok in self._cfg.ignore_stem_stopwords:
                continue
            if not any(ch.isalpha() for ch in raw_tok):
                continue
            stem = self._stem_word(raw_tok)
            if stem:
                stems.add(stem)
        return stems

    @staticmethod
    def _extract_citation_ids(sentence: str) -> tuple[int, ...]:
        """Extract all integer [chunk_id] references in order of appearance."""
        normalized = normalize_citation_brackets(sentence)
        found: list[int] = []
        for match in _CITATION_GROUP_RE.finditer(normalized):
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
        without_cites = _CITATION_GROUP_RE.sub(" ", normalize_citation_brackets(sentence))
        without_cites = self._mask_math_if_enabled(without_cites)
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

    def _find_unmatched_facts(
        self,
        facts: Sequence[str],
        normalized_source: str,
        combined_stems: set[str] | None = None,
    ) -> tuple[str, ...]:
        """Return facts not present in the normalized combined text or stems of cited chunks."""
        stems = (
            combined_stems
            if combined_stems is not None
            else self._extract_stem_set(normalized_source)
        )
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
            if "-" in fact:
                parts = [p for p in fact.split("-") if p]
                if parts and all(
                    (p in normalized_source)
                    if len(p) < self._cfg.stem_min_length or not any(c.isalpha() for c in p)
                    else (p in normalized_source or self._stem_word(p) in stems)
                    for p in parts
                ):
                    continue
            if (
                len(fact) >= self._cfg.stem_min_length
                and any(ch.isalpha() for ch in fact)
            ):
                stem = self._stem_word(fact)
                if stem in stems:
                    continue
                if len(stem) >= 5 and re.search(
                    rf"(?<![0-9a-zа-яё]){re.escape(stem)}",
                    normalized_source,
                ):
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
