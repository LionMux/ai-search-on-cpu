"""DocumentParser adapters for DOCX, XLSX, plain text/Markdown, and image files."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import docx
import openpyxl
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from markdown_it import MarkdownIt

from aisearch.adapters import config
from aisearch.adapters.parsers import config as parsers_config
from aisearch.adapters.parsers import visual_harvester
from aisearch.domain import models
from aisearch.ports import interfaces


class DocxParser:
    """Implements DocumentParser for .docx files (paragraphs, tables, and embedded media)."""

    _SUPPORTED_EXTENSIONS = frozenset({".docx"})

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
        self._harvester_cfg = harvester_cfg
        self._enable_visual = enable_visual_harvester
        self._harvester = visual_harvester.VisualHarvester(
            harvester_cfg=harvester_cfg,
            crops_dir=crops_dir,
        )

    @property
    def parser_version(self) -> str:
        """Return stable parser version key for canonical block cache lookups."""
        return self._cfg.office_parser_version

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
        """Extract ordered paragraphs, tables, and embedded media with heading tracking."""
        doc = docx.Document(str(path))
        blocks: list[models.ExtractedBlock] = []
        current_section: str | None = None
        paragraph_buffer: list[str] = []
        offset = 0
        block_index = 0
        seen_hashes: set[str] = set()
        fig_counter = 0
        ocr_images_used = 0
        source_hash = self._harvester.compute_source_hash(path) if self._enable_visual else ""
        crops_dir = self._harvester.resolve_crops_dir() if self._enable_visual else path.parent

        def flush_paragraphs() -> None:
            nonlocal offset, block_index
            if not paragraph_buffer:
                return
            combined = "\n".join(paragraph_buffer).strip()
            paragraph_buffer.clear()
            if not combined:
                return
            blocks.append(
                models.ExtractedBlock(
                    block_index=block_index,
                    text=combined,
                    span=models.EvidenceSpan(
                        section_title=current_section,
                        char_start=offset,
                        char_end=offset + len(combined),
                        extraction_method=models.ExtractionMethod.NATIVE,
                    ),
                )
            )
            offset += len(combined) + 1
            block_index += 1

        items = list(self._iter_body_items(doc))
        total_items = max(1, len(items))
        for idx, item in enumerate(items, start=1):
            cancel.raise_if_cancelled()
            if isinstance(item, Paragraph):
                text = item.text.strip()
                if text:
                    style_name = (item.style.name if item.style is not None else "") or ""
                    if style_name.lower().startswith("heading"):
                        flush_paragraphs()
                        current_section = text
                    paragraph_buffer.append(text)
                if self._enable_visual:
                    media_items = self._extract_paragraph_images(item)
                    if media_items:
                        flush_paragraphs()
                        caption_raw, ctx_texts = self._resolve_docx_neighbor_context(
                            items,
                            idx - 1,
                        )
                        for partname, img_bytes in media_items:
                            built = self._harvester.build_docx_visual_block(
                                image_bytes=img_bytes,
                                filename_hint=partname,
                                source_hash=source_hash,
                                fig_idx=fig_counter + 1,
                                crops_dir=crops_dir,
                                caption_raw=caption_raw,
                                context_texts=ctx_texts,
                                section_title=current_section,
                                seen_hashes=seen_hashes,
                                ocr=ocr,
                            )
                            if built is None:
                                continue
                            fig_block, used_ocr = built
                            fig_counter += 1
                            if used_ocr:
                                ocr_images_used += 1
                            fig_span = models.EvidenceSpan(
                                page_number=fig_block.span.page_number,
                                section_title=current_section,
                                char_start=offset,
                                char_end=offset + len(fig_block.text),
                                extraction_method=fig_block.span.extraction_method,
                                ocr_confidence=fig_block.span.ocr_confidence,
                                media_path=fig_block.span.media_path,
                                visual_caption=fig_block.span.visual_caption,
                            )
                            blocks.append(
                                models.ExtractedBlock(
                                    block_index=block_index,
                                    text=fig_block.text,
                                    span=fig_span,
                                )
                            )
                            offset = fig_span.char_end + 1
                            block_index += 1
            else:
                flush_paragraphs()
                table_block = self._extract_table_block(item, current_section, block_index, offset)
                if table_block is not None:
                    blocks.append(table_block)
                    offset = table_block.span.char_end + 1
                    block_index += 1
            if on_page is not None:
                on_page(idx, total_items)

        flush_paragraphs()
        ocr_ver = ocr.version() if ocr is not None and ocr_images_used > 0 else None
        return models.ParsedDocument(
            source_path=path,
            blocks=tuple(blocks),
            total_pages=1,
            ocr_pages_processed=ocr_images_used,
            parser_version=self._cfg.office_parser_version,
            ocr_version=ocr_ver,
        )

    def _extract_paragraph_images(self, paragraph: Paragraph) -> list[tuple[str, bytes]]:
        """Extract embedded image blobs and part names from a DOCX paragraph."""
        rel_ids: list[str] = []
        for elem in paragraph._element.xpath(self._harvester_cfg.docx_blip_xpath):
            rid = elem.get(self._harvester_cfg.docx_rel_embed_attr)
            if rid:
                rel_ids.append(str(rid))
        for elem in paragraph._element.xpath(self._harvester_cfg.docx_imagedata_xpath):
            rid = elem.get(self._harvester_cfg.docx_rel_id_attr)
            if rid:
                rel_ids.append(str(rid))
        if not rel_ids:
            return []

        related_parts: dict[str, Any] = getattr(paragraph.part, "related_parts", {})
        extracted: list[tuple[str, bytes]] = []
        for rid in rel_ids:
            part = related_parts.get(rid)
            if part is None:
                continue
            partname = str(getattr(part, "partname", "") or "")
            content_type = str(getattr(part, "content_type", "") or "")
            if (
                self._harvester_cfg.docx_media_hint not in partname
                and not content_type.startswith(self._harvester_cfg.docx_image_mime_prefix)
            ):
                continue
            blob = getattr(part, "blob", b"")
            if blob:
                extracted.append((Path(partname).name or rid, bytes(blob)))
        return extracted

    def _resolve_docx_neighbor_context(
        self,
        items: list[Paragraph | Table],
        cur_idx: int,
    ) -> tuple[str | None, list[str]]:
        """Find adjacent caption and surrounding context paragraphs around a DOCX image."""
        neighbors: list[str] = []
        for delta in (1, -1, 0, 2, -2):
            pos = cur_idx + delta
            if 0 <= pos < len(items):
                neighbor = items[pos]
                if isinstance(neighbor, Paragraph):
                    txt = neighbor.text.strip()
                    if txt and txt not in neighbors:
                        neighbors.append(txt)

        caption_raw: str | None = None
        for cand in neighbors:
            if self._harvester.extract_caption(cand) is not None:
                caption_raw = cand
                break
        context_texts = [txt for txt in neighbors if txt != caption_raw][:2]
        return caption_raw, context_texts

    @staticmethod
    def _iter_body_items(doc: Any) -> Iterator[Paragraph | Table]:
        """Yield Paragraph and Table instances in document body order."""
        body = doc.element.body
        for child in body.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, doc)
            elif isinstance(child, CT_Tbl):
                yield Table(child, doc)

    @staticmethod
    def _extract_table_block(
        table: Table,
        section_title: str | None,
        block_index: int,
        offset: int,
    ) -> models.ExtractedBlock | None:
        """Convert a DOCX table into an ExtractedBlock preserving the header row prefix."""
        rows_text: list[str] = []
        headers: list[str] = []
        for row_idx, row in enumerate(table.rows):
            cells = [" ".join(cell.text.split()) for cell in row.cells]
            if not any(cells):
                continue
            if row_idx == 0 and not headers:
                headers = [cell for cell in cells if cell]
            rows_text.append(" | ".join(cells))

        if not rows_text:
            return None

        header_prefix = f"[Таблица: {'; '.join(headers)}]" if headers else None
        full_text = "\n".join(rows_text)
        return models.ExtractedBlock(
            block_index=block_index,
            text=full_text,
            span=models.EvidenceSpan(
                section_title=section_title,
                char_start=offset,
                char_end=offset + len(full_text),
                extraction_method=models.ExtractionMethod.NATIVE,
            ),
            table_header_prefix=header_prefix,
        )


class XlsxParser:
    """Implements DocumentParser for .xlsx workbooks with sheet and column header prefixes."""

    _SUPPORTED_EXTENSIONS = frozenset({".xlsx"})

    def __init__(
        self,
        parser_cfg: config.ParserConfig = config.DEFAULT_ADAPTERS_CONFIG.parsers,
    ) -> None:
        self._cfg = parser_cfg

    @property
    def parser_version(self) -> str:
        """Return stable parser version key for canonical block cache lookups."""
        return self._cfg.office_parser_version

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
        """Extract XLSX sheets into blocks carrying sheet+column headers for every chunk."""
        del ocr
        workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        blocks: list[models.ExtractedBlock] = []
        offset = 0
        block_index = 0

        try:
            sheet_names = list(workbook.sheetnames)
            total_sheets = max(1, len(sheet_names))
            for sheet_idx, sheet_name in enumerate(sheet_names, start=1):
                cancel.raise_if_cancelled()
                sheet = workbook[sheet_name]
                headers: list[str] = []
                data_lines: list[str] = []

                for row in sheet.iter_rows(values_only=True):
                    cancel.raise_if_cancelled()
                    cells = [self._format_cell(val) for val in row]
                    while cells and not cells[-1]:
                        cells.pop()
                    if not any(cells):
                        continue
                    if not headers:
                        headers = [cell or f"col_{idx + 1}" for idx, cell in enumerate(cells)]
                        continue
                    paired = [
                        f"{headers[idx] if idx < len(headers) else f'col_{idx + 1}'}: {val}"
                        for idx, val in enumerate(cells)
                        if val
                    ]
                    if paired:
                        data_lines.append(" | ".join(paired))

                if not headers and not data_lines:
                    if on_page is not None:
                        on_page(sheet_idx, total_sheets)
                    continue

                header_cols = "; ".join(headers)
                prefix = self._cfg.xlsx_prefix_template.format(
                    sheet_name=sheet_name,
                    columns=header_cols,
                )

                if not data_lines:
                    blocks.append(
                        models.ExtractedBlock(
                            block_index=block_index,
                            text=prefix,
                            span=models.EvidenceSpan(
                                sheet_name=sheet_name,
                                char_start=offset,
                                char_end=offset + len(prefix),
                                extraction_method=models.ExtractionMethod.NATIVE,
                            ),
                            table_header_prefix=prefix,
                        )
                    )
                    offset += len(prefix) + 1
                    block_index += 1
                else:
                    step = max(1, self._cfg.xlsx_max_rows_per_block)
                    for start in range(0, len(data_lines), step):
                        slice_rows = data_lines[start : start + step]
                        block_body = "\n".join(slice_rows)
                        full_text = f"{prefix}\n{block_body}"
                        blocks.append(
                            models.ExtractedBlock(
                                block_index=block_index,
                                text=full_text,
                                span=models.EvidenceSpan(
                                    sheet_name=sheet_name,
                                    char_start=offset,
                                    char_end=offset + len(full_text),
                                    extraction_method=models.ExtractionMethod.NATIVE,
                                ),
                                table_header_prefix=prefix,
                            )
                        )
                        offset += len(full_text) + 1
                        block_index += 1

                if on_page is not None:
                    on_page(sheet_idx, total_sheets)
        finally:
            workbook.close()

        return models.ParsedDocument(
            source_path=path,
            blocks=tuple(blocks),
            total_pages=len(sheet_names),
            ocr_pages_processed=0,
            parser_version=self._cfg.office_parser_version,
            ocr_version=None,
        )

    @staticmethod
    def _format_cell(value: Any) -> str:
        """Normalize cell value into a compact single-line string."""
        if value is None:
            return ""
        return " ".join(str(value).split())


class PlainTextParser:
    """Implements DocumentParser for .md, .txt, .csv, and .log with UTF-8/CP1251 detection."""

    def __init__(
        self,
        parser_cfg: config.ParserConfig = config.DEFAULT_ADAPTERS_CONFIG.parsers,
    ) -> None:
        self._cfg = parser_cfg

    @property
    def parser_version(self) -> str:
        """Return stable parser version key for canonical block cache lookups."""
        return self._cfg.office_parser_version

    def supported_extensions(self) -> frozenset[str]:
        """Return lowercase extensions handled by this parser."""
        return self._cfg.text_extensions

    def parse(
        self,
        path: Path,
        ocr: interfaces.OCRProvider | None,
        on_page: interfaces.PageProgressCb | None,
        cancel: models.CancelToken,
    ) -> models.ParsedDocument:
        """Decode plain text/Markdown using configured encodings and split Markdown headings."""
        del ocr
        cancel.raise_if_cancelled()
        raw_bytes = path.read_bytes()
        text = self._decode_bytes(raw_bytes)
        blocks: list[models.ExtractedBlock] = []

        if path.suffix.lower() == ".md":
            blocks = self._parse_markdown_sections(text)
        else:
            cleaned = text.strip()
            if cleaned:
                blocks.append(
                    models.ExtractedBlock(
                        block_index=0,
                        text=cleaned,
                        span=models.EvidenceSpan(
                            char_start=0,
                            char_end=len(cleaned),
                            extraction_method=models.ExtractionMethod.NATIVE,
                        ),
                    )
                )

        if on_page is not None:
            on_page(1, 1)

        return models.ParsedDocument(
            source_path=path,
            blocks=tuple(blocks),
            total_pages=1,
            ocr_pages_processed=0,
            parser_version=self._cfg.office_parser_version,
            ocr_version=None,
        )

    def _decode_bytes(self, raw_bytes: bytes) -> str:
        """Decode bytes trying utf-8-sig, utf-8, cp1251, then latin-1 fallback."""
        if not raw_bytes:
            return ""
        for encoding in self._cfg.text_encodings:
            try:
                return raw_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw_bytes.decode("utf-8", errors="replace")

    @staticmethod
    def _parse_markdown_sections(text: str) -> list[models.ExtractedBlock]:
        """Split Markdown text into heading-scoped canonical blocks using markdown-it-py."""
        normalized = text.replace("\r\n", "\n")
        lines = normalized.splitlines()
        tokens = MarkdownIt("commonmark").parse(normalized)

        heading_starts: dict[int, str | None] = {}
        for idx, token in enumerate(tokens):
            if token.type == "heading_open" and token.map:
                start_line = token.map[0]
                title_text: str | None = None
                if idx + 1 < len(tokens) and tokens[idx + 1].type == "inline":
                    inline_tok = tokens[idx + 1]
                    if inline_tok.children:
                        title_text = "".join(
                            c.content
                            for c in inline_tok.children
                            if c.type in ("text", "code_inline")
                        ).strip() or None
                    else:
                        title_text = inline_tok.content.strip() or None
                heading_starts[start_line] = title_text

        blocks: list[models.ExtractedBlock] = []
        current_title: str | None = None
        buf: list[str] = []
        offset = 0
        block_index = 0

        def flush() -> None:
            nonlocal offset, block_index
            content = "\n".join(buf).strip()
            buf.clear()
            if not content:
                return
            blocks.append(
                models.ExtractedBlock(
                    block_index=block_index,
                    text=content,
                    span=models.EvidenceSpan(
                        section_title=current_title,
                        char_start=offset,
                        char_end=offset + len(content),
                        extraction_method=models.ExtractionMethod.NATIVE,
                    ),
                )
            )
            offset += len(content) + 1
            block_index += 1

        for line_idx, line in enumerate(lines):
            if line_idx in heading_starts:
                flush()
                current_title = heading_starts[line_idx]
            buf.append(line)

        flush()
        return blocks


class ImageParser:
    """Implements DocumentParser for standalone image formats via OCRProvider."""

    def __init__(
        self,
        parser_cfg: config.ParserConfig = config.DEFAULT_ADAPTERS_CONFIG.parsers,
    ) -> None:
        self._cfg = parser_cfg

    @property
    def parser_version(self) -> str:
        """Return stable parser version key for canonical block cache lookups."""
        return self._cfg.office_parser_version

    def supported_extensions(self) -> frozenset[str]:
        """Return lowercase image extensions handled by this parser."""
        return self._cfg.image_extensions

    def parse(
        self,
        path: Path,
        ocr: interfaces.OCRProvider | None,
        on_page: interfaces.PageProgressCb | None,
        cancel: models.CancelToken,
    ) -> models.ParsedDocument:
        """Run OCR on an image file and emit a single OCR canonical block."""
        cancel.raise_if_cancelled()
        if ocr is None:
            raise ValueError(f"OCRProvider is required to parse image file '{path.name}'.")

        image_bytes = path.read_bytes()
        ocr_res = ocr.recognize(image_bytes)
        cleaned = ocr_res.text.strip()
        blocks: tuple[models.ExtractedBlock, ...] = ()
        if cleaned:
            blocks = (
                models.ExtractedBlock(
                    block_index=0,
                    text=cleaned,
                    span=models.EvidenceSpan(
                        page_number=1,
                        char_start=0,
                        char_end=len(cleaned),
                        extraction_method=models.ExtractionMethod.OCR,
                        ocr_confidence=ocr_res.confidence,
                    ),
                ),
            )

        if on_page is not None:
            on_page(1, 1)

        return models.ParsedDocument(
            source_path=path,
            blocks=blocks,
            total_pages=1,
            ocr_pages_processed=1,
            parser_version=self._cfg.office_parser_version,
            ocr_version=ocr.version(),
        )
