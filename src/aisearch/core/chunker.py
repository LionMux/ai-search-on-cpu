"""Deterministic text chunker preserving EvidenceSpan coordinates and XLSX headers."""

from __future__ import annotations

import math
from collections.abc import Sequence

from aisearch.core import config
from aisearch.domain import models


class TextChunker:
    """Splits canonical ExtractedBlock objects into deterministic SourceChunk units."""

    def __init__(
        self,
        chunking_cfg: config.ChunkingConfig = config.DEFAULT_CORE_CONFIG.chunking,
    ) -> None:
        self._cfg = chunking_cfg

    @property
    def config(self) -> config.ChunkingConfig:
        """Return active chunking configuration."""
        return self._cfg

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count conservatively for CPU context budget enforcement."""
        if not text:
            return 0
        ratio = max(self._cfg.chars_per_token_estimate, 1.0)
        return max(1, math.ceil(len(text) / ratio))

    def chunk_blocks(
        self,
        blocks: Sequence[models.ExtractedBlock],
        source_id: str,
        workspace_id: str,
        source_name: str = "",
        relative_path: str = "",
    ) -> list[models.SourceChunk]:
        """Chunk canonical blocks while preserving page/sheet coordinates and table headers."""
        chunks: list[models.SourceChunk] = []
        next_index = 0

        for block in blocks:
            is_visual = self._is_visual_block(block)
            raw_text = block.text.strip()
            if not raw_text and is_visual:
                raw_text = (block.span.visual_caption or "").strip()
            if not raw_text:
                continue

            if is_visual:
                char_end = max(block.span.char_end, block.span.char_start + len(raw_text))
                span = self._clone_span(block.span, block.span.char_start, char_end)
                chunks.append(
                    self._make_chunk(
                        source_id=source_id,
                        workspace_id=workspace_id,
                        chunk_index=next_index,
                        text=raw_text,
                        span=span,
                        source_name=source_name,
                        relative_path=relative_path,
                    )
                )
                next_index += 1
                continue

            prefix = (block.table_header_prefix or "").strip()
            if prefix and raw_text.startswith(prefix):
                body = raw_text[len(prefix):].lstrip("\r\n ")
            else:
                body = raw_text

            if not body and prefix:
                body = prefix
                prefix = ""

            effective_max = self._cfg.chunk_size_chars
            if prefix:
                effective_max = max(200, self._cfg.chunk_size_chars - len(prefix) - 1)

            slices = self._slice_with_offsets(body, effective_max, self._cfg.chunk_overlap_chars)
            for local_start, local_end, slice_text in slices:
                full_text = f"{prefix}\n{slice_text}" if prefix else slice_text
                if (
                    len(full_text) < self._cfg.min_chunk_chars
                    and len(slices) > 1
                    and chunks
                    and not self._is_visual_span(chunks[-1].span)
                    and chunks[-1].span.page_number == block.span.page_number
                    and chunks[-1].span.sheet_name == block.span.sheet_name
                ):
                    # Merge trailing tiny fragment into the previous chunk of the same block
                    prev = chunks[-1]
                    merged_text = f"{prev.text}\n{slice_text}"
                    merged_span = self._clone_span(
                        prev.span,
                        prev.span.char_start,
                        block.span.char_start + local_end,
                    )
                    chunks[-1] = self._make_chunk(
                        source_id=source_id,
                        workspace_id=workspace_id,
                        chunk_index=prev.chunk_index,
                        text=merged_text,
                        span=merged_span,
                        source_name=source_name,
                        relative_path=relative_path,
                    )
                    continue

                span = self._clone_span(
                    block.span,
                    block.span.char_start + local_start,
                    block.span.char_start + local_end,
                )
                chunks.append(
                    self._make_chunk(
                        source_id=source_id,
                        workspace_id=workspace_id,
                        chunk_index=next_index,
                        text=full_text,
                        span=span,
                        source_name=source_name,
                        relative_path=relative_path,
                    )
                )
                next_index += 1

        return chunks

    @staticmethod
    def _is_visual_span(span: models.EvidenceSpan) -> bool:
        return (
            span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
            or bool(span.media_path)
        )

    @classmethod
    def _is_visual_block(cls, block: models.ExtractedBlock) -> bool:
        return cls._is_visual_span(block.span)

    @staticmethod
    def _clone_span(
        span: models.EvidenceSpan,
        char_start: int,
        char_end: int,
    ) -> models.EvidenceSpan:
        return models.EvidenceSpan(
            page_number=span.page_number,
            sheet_name=span.sheet_name,
            section_title=span.section_title,
            char_start=char_start,
            char_end=char_end,
            extraction_method=span.extraction_method,
            ocr_confidence=span.ocr_confidence,
            bbox=span.bbox,
            media_path=span.media_path,
            visual_caption=span.visual_caption,
        )

    def _make_chunk(
        self,
        *,
        source_id: str,
        workspace_id: str,
        chunk_index: int,
        text: str,
        span: models.EvidenceSpan,
        source_name: str,
        relative_path: str,
    ) -> models.SourceChunk:
        return models.SourceChunk(
            chunk_id=None,
            source_id=source_id,
            workspace_id=workspace_id,
            chunk_index=chunk_index,
            text=text,
            span=span,
            chunking_version=self._cfg.chunking_version,
            token_estimate=self.estimate_tokens(text),
            source_name=source_name,
            relative_path=relative_path,
        )

    def _slice_with_offsets(
        self,
        text: str,
        max_chars: int,
        overlap_chars: int,
    ) -> list[tuple[int, int, str]]:
        """Split text into overlapping slices anchored on sentence/whitespace boundaries."""
        n = len(text)
        if n <= max_chars:
            return [(0, n, text)]

        safe_overlap = min(max(0, overlap_chars), max_chars // 2)
        result: list[tuple[int, int, str]] = []
        start = 0

        while start < n:
            raw_end = min(n, start + max_chars)
            end = raw_end
            if raw_end < n:
                end = self._find_split_boundary(text, start, raw_end)

            segment = text[start:end].strip()
            if segment:
                lead_trim = len(text[start:end]) - len(text[start:end].lstrip())
                trail_trim = len(text[start:end]) - len(text[start:end].rstrip())
                result.append((start + lead_trim, end - trail_trim, segment))

            if end >= n:
                break

            next_start = max(start + 1, end - safe_overlap)
            if next_start < n and next_start > 0 and not text[next_start - 1].isspace():
                ws_forward = text.find(" ", next_start, end)
                if ws_forward != -1:
                    next_start = ws_forward + 1
            start = next_start

        return result

    @staticmethod
    def _find_split_boundary(text: str, start: int, raw_end: int) -> int:
        """Prefer paragraph, newline, sentence, or whitespace boundary near raw_end."""
        min_search = start + max(1, (raw_end - start) // 2)

        for sep in ("\n\n", "\n", ". ", "! ", "? ", "; "):
            idx = text.rfind(sep, min_search, raw_end)
            if idx != -1:
                return idx + len(sep)

        ws_idx = text.rfind(" ", min_search, raw_end)
        if ws_idx != -1:
            return ws_idx + 1

        return raw_end
