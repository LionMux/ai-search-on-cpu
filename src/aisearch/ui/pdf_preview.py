"""PyMuPDF-powered PDF page rendering and citation fragment highlight locator."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz

_WHITESPACE_RE = re.compile(r"\s+")
_MAX_SEARCH_SNIPPETS = 45
_MIN_SNIPPET_CHARS = 6


def get_pdf_metadata(pdf_path: Path) -> dict[str, Any]:
    """Return page count and normalized dimensions for all pages of a PDF."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF-файл не найден: {pdf_path}")
    with fitz.open(str(pdf_path)) as doc:
        pages = [
            {
                "page": idx + 1,
                "width": round(float(page.rect.width), 2),
                "height": round(float(page.rect.height), 2),
            }
            for idx, page in enumerate(doc)
        ]
        return {"total_pages": len(pages), "pages": pages}


def render_pdf_page_png(pdf_path: Path, page_number: int, dpi: int = 144) -> bytes:
    """Render a 1-based PDF page into PNG bytes at the requested DPI."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF-файл не найден: {pdf_path}")
    safe_dpi = max(72, min(220, int(dpi)))
    with fitz.open(str(pdf_path)) as doc:
        if page_number < 1 or page_number > len(doc):
            raise IndexError(f"Страница {page_number} вне диапазона (1..{len(doc)}).")
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=safe_dpi, alpha=False)
        return bytes(pix.tobytes("png"))


def _build_search_snippets(chunk_text: str) -> list[str]:
    """Split chunk text into clean lines/phrases suitable for PyMuPDF search_for."""
    snippets: list[str] = []
    seen: set[str] = set()
    for raw_line in chunk_text.splitlines():
        line = _WHITESPACE_RE.sub(" ", raw_line).strip()
        if len(line) < _MIN_SNIPPET_CHARS:
            continue
        if len(line) <= 90:
            if line not in seen:
                seen.add(line)
                snippets.append(line)
        else:
            words = line.split()
            for idx in range(0, len(words), 6):
                part = " ".join(words[idx : idx + 6]).strip()
                if len(part) >= _MIN_SNIPPET_CHARS and part not in seen:
                    seen.add(part)
                    snippets.append(part)
        if len(snippets) >= _MAX_SEARCH_SNIPPETS:
            break
    return snippets[:_MAX_SEARCH_SNIPPETS]


def find_chunk_highlights(
    pdf_path: Path,
    page_number: int,
    chunk_text: str,
) -> list[dict[str, float]]:
    """Locate bounding boxes of chunk_text on a 1-based PDF page as percentage rects."""
    if not pdf_path.is_file() or not chunk_text.strip():
        return []
    snippets = _build_search_snippets(chunk_text)
    if not snippets:
        return []

    with fitz.open(str(pdf_path)) as doc:
        if page_number < 1 or page_number > len(doc):
            return []
        page = doc[page_number - 1]
        page_w = float(page.rect.width) or 1.0
        page_h = float(page.rect.height) or 1.0

        raw_rects: list[fitz.Rect] = []
        for snippet in snippets:
            hits = page.search_for(snippet, quads=False)
            if not hits and len(snippet) > 24:
                hits = page.search_for(snippet[:24], quads=False)
            raw_rects.extend(hits[:3])

        merged = _merge_line_rects(raw_rects)
        return [
            {
                "x": round(max(0.0, (r.x0 / page_w) * 100.0), 3),
                "y": round(max(0.0, (r.y0 / page_h) * 100.0), 3),
                "w": round(min(100.0, ((r.x1 - r.x0) / page_w) * 100.0), 3),
                "h": round(min(100.0, ((r.y1 - r.y0) / page_h) * 100.0), 3),
            }
            for r in merged
            if r.width > 0.5 and r.height > 0.5
        ]


def bbox_to_highlight_rect(
    bbox: tuple[float, float, float, float],
) -> dict[str, float] | None:
    """Convert normalized [0..1] (x0, y0, x1, y1) bbox into percentage highlight rect."""
    x0, y0, x1, y1 = bbox
    cx0 = max(0.0, min(1.0, float(x0)))
    cy0 = max(0.0, min(1.0, float(y0)))
    cx1 = max(0.0, min(1.0, float(x1)))
    cy1 = max(0.0, min(1.0, float(y1)))
    w = cx1 - cx0
    h = cy1 - cy0
    if w <= 0.0 or h <= 0.0:
        return None
    return {
        "x": round(cx0 * 100.0, 3),
        "y": round(cy0 * 100.0, 3),
        "w": round(w * 100.0, 3),
        "h": round(h * 100.0, 3),
    }


def _merge_line_rects(rects: list[fitz.Rect]) -> list[fitz.Rect]:
    """Merge overlapping or same-line adjacent rectangles for clean highlight bands."""
    if not rects:
        return []
    ordered = sorted(rects, key=lambda r: (round(r.y0 / 4.0), r.x0))
    merged: list[fitz.Rect] = [fitz.Rect(ordered[0])]
    for rect in ordered[1:]:
        prev = merged[-1]
        same_line = abs(rect.y0 - prev.y0) <= max(3.0, prev.height * 0.45)
        close_x = rect.x0 <= prev.x1 + 14.0
        if same_line and close_x:
            merged[-1] = fitz.Rect(
                min(prev.x0, rect.x0),
                min(prev.y0, rect.y0),
                max(prev.x1, rect.x1),
                max(prev.y1, rect.y1),
            )
        else:
            merged.append(fitz.Rect(rect))
    return merged
