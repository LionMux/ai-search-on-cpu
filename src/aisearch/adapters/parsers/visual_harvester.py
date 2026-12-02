"""Layout-aware visual region harvester for PDF mixed pages and DOCX embedded media."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from aisearch.adapters.parsers import config as parsers_config
from aisearch.core import config as core_config
from aisearch.domain import models
from aisearch.ports import interfaces


@dataclass(frozen=True)
class _PageTextBlock:
    """Normalized text block extracted from a PDF page for caption and ref anchoring."""

    rect: pymupdf.Rect
    text: str


@dataclass(frozen=True)
class _CaptionMatch:
    """Parsed figure caption found near a visual region."""

    full_caption: str
    fig_num: str
    block_idx: int
    rect: pymupdf.Rect


@dataclass(frozen=True)
class _PdfRegionCandidate:
    """Candidate visual region on a PDF page before cross-page SHA deduplication."""

    page_number: int
    rect: pymupdf.Rect
    kind: str
    xref: int | None = None
    image_sha256: str | None = None


class VisualHarvester:
    """Extracts meaningful figures/diagrams from PDF and DOCX with anti-spam filtering."""

    def __init__(
        self,
        harvester_cfg: parsers_config.VisualHarvesterConfig = (
            parsers_config.DEFAULT_VISUAL_HARVESTER_CONFIG
        ),
        crops_dir: Path | None = None,
    ) -> None:
        self._cfg = harvester_cfg
        self._crops_dir = crops_dir
        self._caption_re = re.compile(harvester_cfg.caption_pattern)
        self._table_re = re.compile(harvester_cfg.table_caption_pattern)
        self._page_num_re = re.compile(harvester_cfg.page_number_only_pattern)

    def resolve_crops_dir(self) -> Path:
        """Return target directory for PNG figure crops, creating it lazily on write."""
        if self._crops_dir is not None:
            return self._crops_dir
        return core_config.DEFAULT_CORE_CONFIG.paths.data_dir / self._cfg.default_crops_subdir

    def compute_source_hash(self, path: Path) -> str:
        """Return short SHA-256 hex digest of a source file for deterministic crop names."""
        digest = hashlib.sha256()
        if path.is_file():
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    digest.update(chunk)
        else:
            digest.update(str(path).encode("utf-8", errors="ignore"))
        return digest.hexdigest()[: self._cfg.source_hash_prefix_len]

    def extract_caption(self, text: str) -> tuple[str, str] | None:
        """Extract (clean_caption, figure_number) from text if a figure caption is present."""
        single_line = " ".join(text.split())
        match = self._caption_re.search(single_line)
        if match is None:
            return None
        full_caption = match.group(1).strip()
        fig_num = match.group(2).strip()
        return full_caption, fig_num

    def build_passport(
        self,
        caption: str,
        ref_contexts: Sequence[str],
        ocr_or_embedded_text: str,
    ) -> str:
        """Build rich searchable text passport combining caption, references, and OCR text."""
        parts = [self._cfg.passport_caption_template.format(caption=caption)]
        if ref_contexts:
            joined_refs = " ".join(ref_contexts).strip()
            if joined_refs:
                parts.append(f"{self._cfg.passport_context_label} {joined_refs}")
        cleaned_ocr = " ".join(ocr_or_embedded_text.split())
        if cleaned_ocr:
            trimmed = cleaned_ocr[: self._cfg.max_ocr_chars].strip()
            parts.append(f"{self._cfg.passport_ocr_label} {trimmed}")
        return "\n".join(parts)

    def save_png_bytes(self, raw_image_bytes: bytes, target_path: Path) -> tuple[int, int]:
        """Resize image to max_side_px if needed and save as PNG, returning (w, h)."""
        with Image.open(io.BytesIO(raw_image_bytes)) as img:
            rgb_img = img.convert("RGB") if img.mode not in ("RGB", "RGBA") else img
            width, height = rgb_img.size
            max_side = max(width, height)
            if max_side > self._cfg.max_side_px and max_side > 0:
                scale = self._cfg.max_side_px / float(max_side)
                new_size = (
                    max(1, int(round(width * scale))),
                    max(1, int(round(height * scale))),
                )
                rgb_img = rgb_img.resize(new_size, Image.Resampling.LANCZOS)
                width, height = rgb_img.size
            target_path.parent.mkdir(parents=True, exist_ok=True)
            rgb_img.save(str(target_path), format="PNG")
            return width, height

    def extract_pdf_visual_blocks(
        self,
        doc: Any,
        source_path: Path,
        mixed_page_numbers: set[int],
        ocr: interfaces.OCRProvider | None,
        cancel: models.CancelToken,
    ) -> dict[int, list[models.ExtractedBlock]]:
        """Extract VISUAL_FIGURE blocks for mixed PDF pages with cross-page anti-spam."""
        if not mixed_page_numbers:
            return {}

        xref_pages, page_text_blocks = self._scan_document_metadata(doc, cancel)
        spam_xrefs = {
            xref
            for xref, pages in xref_pages.items()
            if len(pages) >= self._cfg.repeated_page_threshold
        }

        raw_candidates: list[_PdfRegionCandidate] = []
        sha_pages: dict[str, set[int]] = {}
        for page_num in sorted(mixed_page_numbers):
            cancel.raise_if_cancelled()
            page = doc.load_page(page_num - 1)
            text_blocks = page_text_blocks.get(page_num, ())
            page_cands = self._collect_page_candidates(
                doc=doc,
                page=page,
                page_number=page_num,
                text_blocks=text_blocks,
                spam_xrefs=spam_xrefs,
            )
            for cand in page_cands:
                raw_candidates.append(cand)
                if cand.image_sha256 is not None:
                    sha_pages.setdefault(cand.image_sha256, set()).add(page_num)

        spam_shas = {
            sha
            for sha, pages in sha_pages.items()
            if len(pages) >= self._cfg.repeated_page_threshold
        }

        by_page: dict[int, list[_PdfRegionCandidate]] = {}
        for cand in raw_candidates:
            if cand.image_sha256 is not None and cand.image_sha256 in spam_shas:
                continue
            by_page.setdefault(cand.page_number, []).append(cand)

        source_hash = self.compute_source_hash(source_path)
        crops_dir = self.resolve_crops_dir()
        result: dict[int, list[models.ExtractedBlock]] = {}
        for page_num in sorted(by_page):
            cancel.raise_if_cancelled()
            page = doc.load_page(page_num - 1)
            blocks = self._finalize_page_regions(
                page=page,
                page_number=page_num,
                candidates=by_page[page_num],
                page_text_blocks=page_text_blocks,
                source_hash=source_hash,
                crops_dir=crops_dir,
                ocr=ocr,
            )
            if blocks:
                result[page_num] = blocks
        return result

    def _scan_document_metadata(
        self,
        doc: Any,
        cancel: models.CancelToken,
    ) -> tuple[dict[int, set[int]], dict[int, tuple[_PageTextBlock, ...]]]:
        """Collect per-xref page coverage and text blocks across all document pages."""
        xref_pages: dict[int, set[int]] = {}
        page_text_blocks: dict[int, tuple[_PageTextBlock, ...]] = {}
        total_pages = len(doc)
        for page_idx in range(total_pages):
            cancel.raise_if_cancelled()
            page_num = page_idx + 1
            page = doc.load_page(page_idx)
            for img_info in page.get_images(full=True):
                xref = int(img_info[0])
                xref_pages.setdefault(xref, set()).add(page_num)

            raw_blocks = page.get_text("blocks")
            parsed_blocks: list[_PageTextBlock] = []
            for blk in raw_blocks:
                if len(blk) < 5:
                    continue
                txt = " ".join(str(blk[4]).split())
                if not txt:
                    continue
                parsed_blocks.append(
                    _PageTextBlock(
                        rect=self._make_rect(blk[0], blk[1], blk[2], blk[3]),
                        text=txt,
                    )
                )
            page_text_blocks[page_num] = tuple(parsed_blocks)
        return xref_pages, page_text_blocks

    def _collect_page_candidates(
        self,
        doc: Any,
        page: Any,
        page_number: int,
        text_blocks: Sequence[_PageTextBlock],
        spam_xrefs: set[int],
    ) -> list[_PdfRegionCandidate]:
        """Extract raster and non-table vector region candidates on a single PDF page."""
        page_rect: pymupdf.Rect = page.rect
        candidates: list[_PdfRegionCandidate] = []

        for img_info in page.get_images(full=True):
            xref = int(img_info[0])
            if xref in spam_xrefs:
                continue
            rects = page.get_image_rects(xref)
            valid_rects = [r for r in rects if self._passes_geometry_filter(r, page_rect)]
            if not valid_rects:
                continue
            sha_hex = self._extract_xref_sha256(doc, xref)
            for rect in valid_rects:
                candidates.append(
                    _PdfRegionCandidate(
                        page_number=page_number,
                        rect=rect,
                        kind="raster",
                        xref=xref,
                        image_sha256=sha_hex,
                    )
                )

        vector_rects = self._extract_vector_clusters(page, page_rect, text_blocks)
        for rect in vector_rects:
            candidates.append(
                _PdfRegionCandidate(
                    page_number=page_number,
                    rect=rect,
                    kind="vector",
                )
            )
        return candidates

    def _extract_xref_sha256(self, doc: Any, xref: int) -> str | None:
        """Compute SHA-256 of raw embedded image bytes for cross-page logo deduplication."""
        try:
            extracted = doc.extract_image(xref)
        except Exception:
            return None
        if not extracted or not extracted.get("image"):
            return None
        return hashlib.sha256(bytes(extracted["image"])).hexdigest()

    def _extract_vector_clusters(
        self,
        page: Any,
        page_rect: pymupdf.Rect,
        text_blocks: Sequence[_PageTextBlock],
    ) -> list[pymupdf.Rect]:
        """Cluster vector drawings, merge adjacent regions, and filter out tables."""
        drawings = page.get_drawings()
        if not drawings:
            return []

        if hasattr(page, "cluster_drawings"):
            raw_clusters: list[pymupdf.Rect] = list(
                page.cluster_drawings(
                    x_tolerance=self._cfg.cluster_x_tolerance,
                    y_tolerance=self._cfg.cluster_y_tolerance,
                )
            )
        else:
            raw_clusters = [
                self._make_rect(d["rect"]) for d in drawings if d.get("rect") is not None
            ]

        merged = self._merge_close_rects(raw_clusters, gap=self._cfg.merge_gap_pt)
        filtered: list[pymupdf.Rect] = []
        cached_tables: list[pymupdf.Rect] | None = None

        for rect in merged:
            if not self._passes_geometry_filter(rect, page_rect):
                continue
            is_table, cached_tables = self._is_table_region(
                page=page,
                rect=rect,
                text_blocks=text_blocks,
                cached_tables=cached_tables,
            )
            if not is_table:
                filtered.append(rect)
        return filtered

    def _passes_geometry_filter(self, rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> bool:
        """Filter out tiny artifacts, full-page frames, and extreme aspect-ratio strips."""
        width = float(rect.width)
        height = float(rect.height)
        if width < self._cfg.min_region_pt or height < self._cfg.min_region_pt:
            return False
        page_area = float(page_rect.width) * float(page_rect.height)
        if page_area <= 0.0:
            return False
        area_frac = (width * height) / page_area
        if area_frac < self._cfg.min_area_fraction or area_frac > self._cfg.max_area_fraction:
            return False
        aspect = width / height
        return self._cfg.min_aspect_ratio <= aspect <= self._cfg.max_aspect_ratio

    def _merge_close_rects(self, rects: Sequence[pymupdf.Rect], gap: float) -> list[pymupdf.Rect]:
        """Merge overlapping or nearby rectangles within gap points iteratively."""
        working = [self._make_rect(r) for r in rects if not r.is_empty]
        changed = True
        while changed:
            changed = False
            next_list: list[pymupdf.Rect] = []
            while working:
                cur = working.pop(0)
                rest: list[pymupdf.Rect] = []
                for other in working:
                    if self._rects_close_or_overlap(cur, other, gap):
                        cur = cur | other
                        changed = True
                    else:
                        rest.append(other)
                working = rest
                next_list.append(cur)
            working = next_list
        return working

    @staticmethod
    def _make_rect(*args: Any) -> pymupdf.Rect:
        """Construct a PyMuPDF Rect in one typed helper."""
        return pymupdf.Rect(*args)  # type: ignore[no-untyped-call]

    @staticmethod
    def _rects_close_or_overlap(a: pymupdf.Rect, b: pymupdf.Rect, gap: float) -> bool:
        """Return True when two rectangles overlap or lie within gap points."""
        return not (
            float(a.x1) + gap < float(b.x0)
            or float(b.x1) + gap < float(a.x0)
            or float(a.y1) + gap < float(b.y0)
            or float(b.y1) + gap < float(a.y0)
        )

    @staticmethod
    def _rect_contains(outer: pymupdf.Rect, inner: pymupdf.Rect) -> bool:
        """Return True when outer rectangle fully encloses inner rectangle."""
        return (
            float(outer.x0) <= float(inner.x0)
            and float(outer.y0) <= float(inner.y0)
            and float(outer.x1) >= float(inner.x1)
            and float(outer.y1) >= float(inner.y1)
        )

    def _is_table_region(
        self,
        page: Any,
        rect: pymupdf.Rect,
        text_blocks: Sequence[_PageTextBlock],
        cached_tables: list[pymupdf.Rect] | None,
    ) -> tuple[bool, list[pymupdf.Rect] | None]:
        """Distinguish vector tables from diagrams using captions and selective find_tables."""
        has_fig_caption_below = False
        has_fig_caption_above = False
        has_table_caption = False
        for blk in text_blocks:
            if not self._x_aligned(rect, blk.rect):
                continue
            below_gap = float(blk.rect.y0) - float(rect.y1)
            above_gap = float(rect.y0) - float(blk.rect.y1)
            if (
                -15.0 <= below_gap <= self._cfg.caption_search_below_pt
                and self.extract_caption(blk.text) is not None
            ):
                has_fig_caption_below = True
            if (
                0.0 <= above_gap <= self._cfg.caption_search_above_pt
                and self.extract_caption(blk.text) is not None
            ):
                has_fig_caption_above = True
            if (
                -15.0 <= above_gap <= self._cfg.table_header_search_above_pt
                and self._table_re.search(blk.text) is not None
            ):
                has_table_caption = True

        if has_table_caption and not has_fig_caption_below:
            return True, cached_tables
        if has_fig_caption_below or (has_fig_caption_above and not has_table_caption):
            return False, cached_tables

        if cached_tables is None:
            try:
                finder = page.find_tables()
                cached_tables = [self._make_rect(tbl.bbox) for tbl in finder.tables]
            except Exception:
                cached_tables = []

        rect_area = float(rect.width) * float(rect.height)
        if rect_area <= 0.0:
            return False, cached_tables
        for tbl_rect in cached_tables:
            inter = rect & tbl_rect
            if not inter.is_empty:
                overlap_frac = (float(inter.width) * float(inter.height)) / rect_area
                if overlap_frac > self._cfg.table_overlap_threshold:
                    return True, cached_tables
        return False, cached_tables

    def _x_aligned(self, region: pymupdf.Rect, text_rect: pymupdf.Rect) -> bool:
        """Return True if a text block overlaps or sits within slack horizontally."""
        return (
            float(text_rect.x1) >= float(region.x0) - self._cfg.caption_x_slack_pt
            and float(text_rect.x0) <= float(region.x1) + self._cfg.caption_x_slack_pt
        )

    def _finalize_page_regions(
        self,
        page: Any,
        page_number: int,
        candidates: Sequence[_PdfRegionCandidate],
        page_text_blocks: dict[int, tuple[_PageTextBlock, ...]],
        source_hash: str,
        crops_dir: Path,
        ocr: interfaces.OCRProvider | None,
    ) -> list[models.ExtractedBlock]:
        """Anchor captions/references, merge split parts, render crops, and build blocks."""
        page_rect: pymupdf.Rect = page.rect
        text_blocks = page_text_blocks.get(page_number, ())
        ordered_rects = sorted(
            [cand.rect for cand in candidates],
            key=lambda r: (round(float(r.y0), 1), round(float(r.x0), 1)),
        )
        # Merge overlapping cross-kind regions (e.g. raster + nearby vector callouts)
        merged_rects = self._merge_close_rects(ordered_rects, gap=self._cfg.merge_gap_pt)
        valid_rects = [r for r in merged_rects if self._passes_geometry_filter(r, page_rect)]
        if not valid_rects:
            return []

        anchored = self._pair_regions_with_captions(valid_rects, text_blocks)
        results: list[models.ExtractedBlock] = []
        for fig_idx, (rect, cap_match) in enumerate(anchored, start=1):
            norm_bbox = self._normalize_bbox(rect, page_rect)
            clip_rect = self._expand_clip_rect(rect, page_rect)
            pixmap = page.get_pixmap(dpi=self._cfg.render_dpi, clip=clip_rect)
            png_bytes = pixmap.tobytes("png")
            crop_name = self._cfg.crop_filename_template.format(
                source_hash=source_hash,
                page=page_number,
                idx=fig_idx,
            )
            crop_path = crops_dir / crop_name
            self.save_png_bytes(png_bytes, crop_path)

            embedded_text = self._extract_embedded_region_text(
                page=page,
                clip_rect=rect,
                caption_text=cap_match.full_caption if cap_match is not None else None,
            )
            ocr_text = embedded_text
            ocr_conf: float | None = None
            if len(embedded_text) < self._cfg.min_embedded_text_chars and ocr is not None:
                ocr_res = ocr.recognize(png_bytes)
                recognized = ocr_res.text.strip()
                if recognized:
                    ocr_text = (
                        f"{embedded_text} {recognized}".strip()
                        if embedded_text
                        else recognized
                    )
                    ocr_conf = ocr_res.confidence

            if cap_match is not None:
                caption_label = cap_match.full_caption
                visual_caption: str | None = cap_match.full_caption
                ref_contexts = self._find_reference_contexts(
                    fig_num=cap_match.fig_num,
                    caption_page=page_number,
                    caption_block_idx=cap_match.block_idx,
                    page_text_blocks=page_text_blocks,
                )
            else:
                caption_label = self._cfg.passport_default_caption_template.format(
                    idx=fig_idx,
                    page=page_number,
                )
                visual_caption = None
                ref_contexts = self._find_nearby_page_context(rect, text_blocks)

            passport = self.build_passport(
                caption=caption_label,
                ref_contexts=ref_contexts,
                ocr_or_embedded_text=ocr_text,
            )
            results.append(
                models.ExtractedBlock(
                    block_index=0,
                    text=passport,
                    span=models.EvidenceSpan(
                        page_number=page_number,
                        char_start=0,
                        char_end=len(passport),
                        extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
                        ocr_confidence=ocr_conf,
                        bbox=norm_bbox,
                        media_path=str(crop_path),
                        visual_caption=visual_caption,
                    ),
                )
            )
        return results

    def _pair_regions_with_captions(
        self,
        rects: Sequence[pymupdf.Rect],
        text_blocks: Sequence[_PageTextBlock],
    ) -> list[tuple[pymupdf.Rect, _CaptionMatch | None]]:
        """Match regions with nearest figure captions and merge parts sharing one caption."""
        caption_blocks: list[tuple[int, _PageTextBlock, str, str]] = []
        for idx, blk in enumerate(text_blocks):
            extracted = self.extract_caption(blk.text)
            if extracted is not None:
                caption_blocks.append((idx, blk, extracted[0], extracted[1]))

        preliminary: list[tuple[pymupdf.Rect, _CaptionMatch | None]] = []
        for rect in rects:
            best_match: _CaptionMatch | None = None
            best_score = float("inf")
            for blk_idx, blk, full_cap, fig_num in caption_blocks:
                if not self._x_aligned(rect, blk.rect):
                    continue
                below_gap = float(blk.rect.y0) - float(rect.y1)
                above_gap = float(rect.y0) - float(blk.rect.y1)
                if -15.0 <= below_gap <= self._cfg.caption_search_below_pt:
                    dist = abs(below_gap)
                elif 0.0 <= above_gap <= self._cfg.caption_search_above_pt:
                    dist = abs(above_gap) + 25.0
                else:
                    continue
                if dist < best_score:
                    best_score = dist
                    best_match = _CaptionMatch(
                        full_caption=full_cap,
                        fig_num=fig_num,
                        block_idx=blk_idx,
                        rect=blk.rect,
                    )
            preliminary.append((rect, best_match))

        grouped: dict[int, list[tuple[pymupdf.Rect, _CaptionMatch]]] = {}
        unmatched: list[tuple[pymupdf.Rect, _CaptionMatch | None]] = []
        for rect, cap in preliminary:
            if cap is None:
                unmatched.append((rect, None))
            else:
                grouped.setdefault(cap.block_idx, []).append((rect, cap))

        merged_results: list[tuple[pymupdf.Rect, _CaptionMatch | None]] = list(unmatched)
        for items in grouped.values():
            cap = items[0][1]
            above_items = [r for r, _ in items if float(r.y1) <= float(cap.rect.y0) + 15.0]
            if above_items:
                combined_rect = self._make_rect(above_items[0])
                for r in above_items[1:]:
                    combined_rect = combined_rect | r
                merged_results.append((combined_rect, cap))
            else:
                for r, _ in items:
                    merged_results.append((r, cap))

        merged_results.sort(
            key=lambda pair: (round(float(pair[0].y0), 1), round(float(pair[0].x0), 1))
        )
        return merged_results

    def _find_reference_contexts(
        self,
        fig_num: str,
        caption_page: int,
        caption_block_idx: int,
        page_text_blocks: dict[int, tuple[_PageTextBlock, ...]],
    ) -> list[str]:
        """Find document paragraphs referencing fig_num, prioritizing the figure page."""
        ref_regex = self._cfg.reference_pattern_template.format(fig_num=re.escape(fig_num))
        pattern = re.compile(ref_regex)
        candidates: list[tuple[int, str]] = []
        for page_num, blocks in page_text_blocks.items():
            priority = 0 if page_num == caption_page else abs(page_num - caption_page)
            for idx, blk in enumerate(blocks):
                if page_num == caption_page and idx == caption_block_idx:
                    continue
                if pattern.search(blk.text) is not None:
                    candidates.append((priority, blk.text[: self._cfg.max_ref_context_chars]))

        candidates.sort(key=lambda item: item[0])
        seen: set[str] = set()
        selected: list[str] = []
        for _, text in candidates:
            if text in seen:
                continue
            seen.add(text)
            selected.append(text)
            if len(selected) >= self._cfg.max_ref_contexts:
                break
        return selected

    def _find_nearby_page_context(
        self,
        rect: pymupdf.Rect,
        text_blocks: Sequence[_PageTextBlock],
    ) -> list[str]:
        """Fallback context paragraphs closest to an uncaptioned visual region."""
        scored: list[tuple[float, str]] = []
        for blk in text_blocks:
            if self._page_num_re.match(blk.text):
                continue
            if self._rect_contains(rect, blk.rect):
                continue
            above_gap = float(rect.y0) - float(blk.rect.y1)
            below_gap = float(blk.rect.y0) - float(rect.y1)
            if 0.0 <= above_gap <= self._cfg.context_search_dist_pt:
                scored.append((above_gap, blk.text))
            elif 0.0 <= below_gap <= self._cfg.context_search_dist_pt:
                scored.append((below_gap + 10.0, blk.text))
        scored.sort(key=lambda item: item[0])
        return [txt[: self._cfg.max_ref_context_chars] for _, txt in scored[:2]]

    def _extract_embedded_region_text(
        self,
        page: Any,
        clip_rect: pymupdf.Rect,
        caption_text: str | None,
    ) -> str:
        """Extract native vector labels located inside the figure bounding box."""
        raw = str(page.get_text("text", clip=clip_rect) or "")
        cleaned = " ".join(raw.split())
        if caption_text and caption_text in cleaned:
            cleaned = " ".join(cleaned.replace(caption_text, "").split())
        return cleaned

    def _normalize_bbox(
        self,
        rect: pymupdf.Rect,
        page_rect: pymupdf.Rect,
    ) -> tuple[float, float, float, float]:
        """Normalize PyMuPDF rectangle coordinates into [0.0..1.0] page fractions."""
        pw = max(1.0, float(page_rect.width))
        ph = max(1.0, float(page_rect.height))
        x0 = round(max(0.0, min(1.0, float(rect.x0) / pw)), 5)
        y0 = round(max(0.0, min(1.0, float(rect.y0) / ph)), 5)
        x1 = round(max(0.0, min(1.0, float(rect.x1) / pw)), 5)
        y1 = round(max(0.0, min(1.0, float(rect.y1) / ph)), 5)
        return (x0, y0, max(x0, x1), max(y0, y1))

    def _expand_clip_rect(self, rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> pymupdf.Rect:
        """Pad figure rect slightly for crop readability while clamping to page bounds."""
        pad = self._cfg.crop_padding_pt
        padded = self._make_rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad)
        clipped = padded & page_rect
        return rect if clipped.is_empty else clipped

    def build_docx_visual_block(
        self,
        image_bytes: bytes,
        filename_hint: str,
        source_hash: str,
        fig_idx: int,
        crops_dir: Path,
        caption_raw: str | None,
        context_texts: Sequence[str],
        section_title: str | None,
        seen_hashes: set[str],
        ocr: interfaces.OCRProvider | None,
    ) -> tuple[models.ExtractedBlock, bool] | None:
        """Filter icon/duplicate DOCX media, save PNG crop, run OCR, and return block."""
        if not image_bytes:
            return None
        sha_hex = hashlib.sha256(image_bytes).hexdigest()
        if sha_hex in seen_hashes:
            return None

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                width, height = img.size
        except Exception:
            return None

        if (
            width < self._cfg.docx_min_image_width_px
            or height < self._cfg.docx_min_image_height_px
        ):
            return None

        seen_hashes.add(sha_hex)
        crop_name = self._cfg.crop_filename_template.format(
            source_hash=source_hash,
            page=1,
            idx=fig_idx,
        )
        crop_path = crops_dir / crop_name
        self.save_png_bytes(image_bytes, crop_path)

        ocr_text = ""
        ocr_conf: float | None = None
        ocr_used = False
        if ocr is not None:
            png_bytes = crop_path.read_bytes()
            ocr_res = ocr.recognize(png_bytes)
            ocr_text = ocr_res.text.strip()
            ocr_conf = ocr_res.confidence
            ocr_used = True

        parsed_cap = self.extract_caption(caption_raw) if caption_raw else None
        if parsed_cap is not None:
            visual_caption: str | None = parsed_cap[0]
            caption_label = parsed_cap[0]
        else:
            visual_caption = caption_raw.strip() if caption_raw and caption_raw.strip() else None
            default_cap = self._cfg.passport_docx_default_caption_template.format(
                idx=fig_idx,
                filename=filename_hint,
            )
            caption_label = visual_caption or default_cap

        trimmed_ctx = [
            " ".join(ctx.split())[: self._cfg.docx_context_chars]
            for ctx in context_texts
            if ctx and ctx.strip()
        ]
        passport = self.build_passport(
            caption=caption_label,
            ref_contexts=trimmed_ctx,
            ocr_or_embedded_text=ocr_text,
        )
        block = models.ExtractedBlock(
            block_index=0,
            text=passport,
            span=models.EvidenceSpan(
                page_number=1,
                section_title=section_title,
                char_start=0,
                char_end=len(passport),
                extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
                ocr_confidence=ocr_conf,
                media_path=str(crop_path),
                visual_caption=visual_caption,
            ),
        )
        return block, ocr_used
