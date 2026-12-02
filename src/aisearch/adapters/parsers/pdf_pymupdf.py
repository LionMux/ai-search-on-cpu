"""PyMuPDF PDF parser with per-page text density and garbage-glyph OCR fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

from aisearch.adapters import config
from aisearch.adapters.parsers import config as parsers_config
from aisearch.adapters.parsers import visual_harvester
from aisearch.domain import models
from aisearch.ports import interfaces


class PyMuPDFParser:
    """Implements DocumentParser for PDF files using PyMuPDF and optional OCR fallback."""

    _SUPPORTED_EXTENSIONS = frozenset({".pdf"})

    def __init__(
        self,
        parser_cfg: config.ParserConfig = config.DEFAULT_ADAPTERS_CONFIG.parsers,
        harvester_cfg: parsers_config.VisualHarvesterConfig = (
            parsers_config.DEFAULT_VISUAL_HARVESTER_CONFIG
        ),
        crops_dir: Path | None = None,
        enable_visual_harvester: bool = True,
    ) -> None:
        self._cfg = parser_cfg
        self._enable_visual = enable_visual_harvester
        self._harvester = visual_harvester.VisualHarvester(
            harvester_cfg=harvester_cfg,
            crops_dir=crops_dir,
        )

    @property
    def parser_version(self) -> str:
        """Return stable parser version key for canonical block cache lookups."""
        return self._cfg.pdf_parser_version

    def supported_extensions(self) -> frozenset[str]:
        """Return lowercase extensions handled by this parser."""
        return self._SUPPORTED_EXTENSIONS

    def parse(
        self,
        path: Path,
        ocr: interfaces.OCRProvider | None,
        on_page: interfaces.PageProgressCb | None,
        cancel: models.CancelToken,
    ) -> models.ParsedDocument:
        """Extract canonical text and visual figure blocks, routing scans to OCR."""
        blocks: list[models.ExtractedBlock] = []
        mixed_pages: set[int] = set()
        ocr_pages_processed = 0

        doc: Any = self._open_pdf(path)
        try:
            total_pages = len(doc)
            for page_idx in range(total_pages):
                cancel.raise_if_cancelled()
                page_number = page_idx + 1
                page = doc.load_page(page_idx)
                raw_text = str(page.get_text("text") or "")
                has_visual = bool(page.get_images(full=True)) or bool(page.get_drawings())
                needs_ocr = self.page_needs_ocr(raw_text, has_visual=has_visual)

                if needs_ocr and ocr is not None:
                    pixmap = page.get_pixmap(dpi=self._cfg.ocr_render_dpi)
                    png_bytes = pixmap.tobytes("png")
                    ocr_res = ocr.recognize(png_bytes)
                    ocr_pages_processed += 1
                    cleaned_ocr = ocr_res.text.strip()
                    if cleaned_ocr:
                        blocks.append(
                            models.ExtractedBlock(
                                block_index=0,
                                text=cleaned_ocr,
                                span=models.EvidenceSpan(
                                    page_number=page_number,
                                    char_start=0,
                                    char_end=len(cleaned_ocr),
                                    extraction_method=models.ExtractionMethod.OCR,
                                    ocr_confidence=ocr_res.confidence,
                                ),
                            )
                        )
                else:
                    cleaned_native = self._normalize_page_text(raw_text)
                    if cleaned_native:
                        blocks.append(
                            models.ExtractedBlock(
                                block_index=0,
                                text=cleaned_native,
                                span=models.EvidenceSpan(
                                    page_number=page_number,
                                    char_start=0,
                                    char_end=len(cleaned_native),
                                    extraction_method=models.ExtractionMethod.NATIVE,
                                ),
                            )
                        )
                    if not needs_ocr and has_visual:
                        mixed_pages.add(page_number)

                if on_page is not None:
                    on_page(page_number, total_pages)

            if self._enable_visual and mixed_pages:
                visual_by_page = self._harvester.extract_pdf_visual_blocks(
                    doc=doc,
                    source_path=path,
                    mixed_page_numbers=mixed_pages,
                    ocr=ocr,
                    cancel=cancel,
                )
                blocks = self._interleave_visual_blocks(blocks, visual_by_page)
        finally:
            doc.close()

        normalized = self._renumber_blocks(blocks)
        has_ocr_visual = any(
            blk.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
            and blk.span.ocr_confidence is not None
            for blk in normalized
        )
        ocr_ver = (
            ocr.version()
            if ocr is not None and (ocr_pages_processed > 0 or has_ocr_visual)
            else None
        )
        return models.ParsedDocument(
            source_path=path,
            blocks=tuple(normalized),
            total_pages=total_pages,
            ocr_pages_processed=ocr_pages_processed,
            parser_version=self._cfg.pdf_parser_version,
            ocr_version=ocr_ver,
        )

    def inspect_pages(
        self,
        path: Path,
        cancel: models.CancelToken,
        on_page: interfaces.PageProgressCb | None = None,
    ) -> tuple[list[models.ExtractedBlock], list[int], int]:
        """Extract native and visual figure blocks fast, returning pages needing OCR."""
        native_blocks: list[models.ExtractedBlock] = []
        ocr_pages: list[int] = []
        mixed_pages: set[int] = set()

        doc: Any = self._open_pdf(path)
        try:
            total_pages = len(doc)
            for page_idx in range(total_pages):
                cancel.raise_if_cancelled()
                page_number = page_idx + 1
                page = doc.load_page(page_idx)
                raw_text = str(page.get_text("text") or "")
                has_visual = bool(page.get_images(full=True)) or bool(page.get_drawings())

                if self.page_needs_ocr(raw_text, has_visual=has_visual):
                    ocr_pages.append(page_number)
                else:
                    cleaned = self._normalize_page_text(raw_text)
                    if cleaned:
                        native_blocks.append(
                            models.ExtractedBlock(
                                block_index=0,
                                text=cleaned,
                                span=models.EvidenceSpan(
                                    page_number=page_number,
                                    char_start=0,
                                    char_end=len(cleaned),
                                    extraction_method=models.ExtractionMethod.NATIVE,
                                ),
                            )
                        )
                    if has_visual:
                        mixed_pages.add(page_number)

                if on_page is not None:
                    on_page(page_number, total_pages)

            if self._enable_visual and mixed_pages:
                visual_by_page = self._harvester.extract_pdf_visual_blocks(
                    doc=doc,
                    source_path=path,
                    mixed_page_numbers=mixed_pages,
                    ocr=None,
                    cancel=cancel,
                )
                native_blocks = self._interleave_visual_blocks(native_blocks, visual_by_page)
        finally:
            doc.close()

        return self._renumber_blocks(native_blocks), ocr_pages, total_pages

    @staticmethod
    def _interleave_visual_blocks(
        page_blocks: list[models.ExtractedBlock],
        visual_by_page: dict[int, list[models.ExtractedBlock]],
    ) -> list[models.ExtractedBlock]:
        """Insert extracted VISUAL_FIGURE blocks after the text blocks of each page."""
        if not visual_by_page:
            return page_blocks
        grouped: dict[int, list[models.ExtractedBlock]] = {}
        for blk in page_blocks:
            grouped.setdefault(blk.span.page_number or 0, []).append(blk)
        all_pages = sorted(set(grouped) | set(visual_by_page))
        merged: list[models.ExtractedBlock] = []
        for page_num in all_pages:
            merged.extend(grouped.get(page_num, ()))
            merged.extend(visual_by_page.get(page_num, ()))
        return merged

    @staticmethod
    def _renumber_blocks(blocks: list[models.ExtractedBlock]) -> list[models.ExtractedBlock]:
        """Assign contiguous block_index and character offsets while preserving span fields."""
        normalized: list[models.ExtractedBlock] = []
        offset = 0
        for idx, blk in enumerate(blocks):
            span = models.EvidenceSpan(
                page_number=blk.span.page_number,
                sheet_name=blk.span.sheet_name,
                section_title=blk.span.section_title,
                char_start=offset,
                char_end=offset + len(blk.text),
                extraction_method=blk.span.extraction_method,
                ocr_confidence=blk.span.ocr_confidence,
                bbox=blk.span.bbox,
                media_path=blk.span.media_path,
                visual_caption=blk.span.visual_caption,
            )
            normalized.append(
                models.ExtractedBlock(
                    block_index=idx,
                    text=blk.text,
                    span=span,
                    table_header_prefix=blk.table_header_prefix,
                )
            )
            offset += len(blk.text) + 1
        return normalized

    def page_needs_ocr(self, raw_text: str, has_visual: bool = True) -> bool:
        """Return True if extracted page text is too sparse or has >15% garbage glyphs."""
        garbage_ratio = self.compute_garbage_ratio(raw_text)
        if garbage_ratio > self._cfg.max_garbage_ratio:
            return True
        clean_len = len(self._normalize_page_text(raw_text))
        return clean_len < self._cfg.min_chars_per_page and has_visual

    @staticmethod
    def compute_garbage_ratio(raw_text: str) -> float:
        """Compute fraction of replacement or non-printable control glyphs in raw text."""
        if not raw_text:
            return 0.0
        non_ws = [ch for ch in raw_text if ch not in ("\n", "\r", "\t", " ")]
        if not non_ws:
            return 0.0
        bad = sum(
            1
            for ch in non_ws
            if ch == "\ufffd" or (ord(ch) < 32) or (0xE000 <= ord(ch) <= 0xF8FF)
        )
        return bad / len(non_ws)

    @staticmethod
    def _normalize_page_text(raw_text: str) -> str:
        """Normalize line endings and strip leading/trailing whitespace."""
        lines = [line.rstrip() for line in raw_text.replace("\r\n", "\n").splitlines()]
        return "\n".join(lines).strip()

    @staticmethod
    def _open_pdf(path: Path) -> Any:
        """Open a PDF file and reject encrypted documents that require a password."""
        doc: Any = pymupdf.open(str(path))  # type: ignore[no-untyped-call]
        if doc.needs_pass and not doc.authenticate(""):
            doc.close()
            raise ValueError(f"PDF file '{path.name}' is encrypted and requires a password.")
        return doc
