"""Tests for Layout-Aware VisualHarvester across PDF mixed pages and DOCX media."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import pymupdf
from PIL import Image

from aisearch.adapters.parsers import office_text, pdf_pymupdf
from aisearch.domain import models


class _FakeOCR:
    def __init__(self, text: str = "BLOCK-A -> BLOCK-B", confidence: float = 0.93) -> None:
        self.text = text
        self.confidence = confidence
        self.calls = 0

    def recognize(self, image_bytes: bytes) -> models.OCRPageResult:
        self.calls += 1
        assert image_bytes.startswith(b"\x89PNG")
        return models.OCRPageResult(text=self.text, confidence=self.confidence, lines_count=1)

    def version(self) -> str:
        return "fake-ocr-v1"


def _make_png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_pdf_visual_harvester_vector_diagram_antispam_and_cross_ref(tmp_path: Path) -> None:
    """Extract vector diagram with caption/ref, filtering logos, tiny shapes, strips, tables."""
    logo_png = _make_png_bytes(160, 120, (180, 40, 40))
    pdf_path = tmp_path / "manual.pdf"
    crops_dir = tmp_path / "crops"

    doc = pymupdf.open()
    arial_font = Path("C:/Windows/Fonts/arial.ttf")
    font_kw: dict[str, str] = {}
    if arial_font.is_file():
        font_kw = {"fontname": "arial"}

    # Page 1: vector diagram + caption + logo + tiny rect + thin horizontal strip
    p1 = doc.new_page(width=595, height=842)
    if arial_font.is_file():
        p1.insert_font(fontname="arial", fontfile=str(arial_font))
    p1.insert_image(pymupdf.Rect(40, 20, 200, 140), stream=logo_png)
    p1.insert_text(
        (50, 165),
        "Общее описание системы приведено ниже на схеме и в разделе характеристик.",
        fontsize=11,
        **font_kw,
    )
    # Vector diagram: two connected boxes
    shape = p1.new_shape()
    shape.draw_rect(pymupdf.Rect(100, 220, 240, 340))
    shape.draw_rect(pymupdf.Rect(300, 220, 440, 340))
    shape.draw_line(pymupdf.Point(240, 280), pymupdf.Point(300, 280))
    shape.finish(color=(0, 0, 0), width=1.5)
    shape.commit()

    # Tiny artifact (< 2.5% area) as an independent drawing
    tiny_shape = p1.new_shape()
    tiny_shape.draw_rect(pymupdf.Rect(50, 500, 90, 540))
    tiny_shape.finish(color=(0, 0, 0), width=1.5)
    tiny_shape.commit()

    # Extreme aspect ratio strip (> 12:1) as an independent drawing
    strip_shape = p1.new_shape()
    strip_shape.draw_rect(pymupdf.Rect(50, 580, 530, 595))
    strip_shape.finish(color=(0, 0, 0), width=1.5)
    strip_shape.commit()

    p1.insert_text((130, 285), "Блок ДЗЛ", fontsize=11, **font_kw)
    p1.insert_text((330, 285), "Канал связи", fontsize=11, **font_kw)
    p1.insert_text(
        (110, 370),
        "Рисунок 1 – Схема подключения терминала",
        fontsize=11,
        **font_kw,
    )

    # Pages 2..4: same logo repeated (>= 3 pages) + cross-reference on page 2 + vector table on p.3
    for page_idx in range(2, 5):
        pg = doc.new_page(width=595, height=842)
        if arial_font.is_file():
            pg.insert_font(fontname="arial", fontfile=str(arial_font))
        pg.insert_image(pymupdf.Rect(40, 20, 200, 140), stream=logo_png)
        if page_idx == 2:
            pg.insert_text(
                (50, 200),
                "Как показано на рисунке 1, терминал подключается по оптическому каналу.",
                fontsize=11,
                **font_kw,
            )
        elif page_idx == 3:
            pg.insert_text(
                (50, 180),
                "Таблица 1 – Основные параметры устройства",
                fontsize=11,
                **font_kw,
            )
            t_shape = pg.new_shape()
            for row_i in range(4):
                y = 200 + row_i * 40
                t_shape.draw_rect(pymupdf.Rect(50, y, 520, y + 40))
            t_shape.draw_line(pymupdf.Point(250, 200), pymupdf.Point(250, 360))
            t_shape.finish(color=(0, 0, 0), width=1.0)
            t_shape.commit()
            pg.insert_text((60, 225), "Параметр", fontsize=10, **font_kw)
            pg.insert_text((260, 225), "Значение", fontsize=10, **font_kw)
        else:
            pg.insert_text(
                (50, 200),
                "Заключительный раздел содержит общие требования к эксплуатации.",
                fontsize=11,
                **font_kw,
            )

    doc.save(str(pdf_path))
    doc.close()

    parser = pdf_pymupdf.PyMuPDFParser(crops_dir=crops_dir)
    parsed = parser.parse(pdf_path, ocr=None, on_page=None, cancel=models.CancelToken())

    visual_blocks = [
        blk
        for blk in parsed.blocks
        if blk.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
    ]
    assert len(visual_blocks) == 1
    fig = visual_blocks[0]
    assert fig.span.page_number == 1
    assert fig.span.visual_caption == "Рисунок 1 – Схема подключения терминала"
    assert fig.span.media_path is not None
    crop_file = Path(fig.span.media_path)
    assert crop_file.is_file()
    with Image.open(crop_file) as crop_img:
        assert max(crop_img.size) <= 1024

    assert fig.span.bbox is not None
    x0, y0, x1, y1 = fig.span.bbox
    assert 0.0 <= x0 < x1 <= 1.0
    assert 0.0 <= y0 < y1 <= 1.0
    assert "Рисунок 1 – Схема подключения терминала" in fig.text
    assert "оптическому каналу" in fig.text
    assert "Блок ДЗЛ" in fig.text

    # inspect_pages used by two-stage PDF indexing must also return the visual figure block
    native_blocks, ocr_pages, total_pages = parser.inspect_pages(
        pdf_path,
        cancel=models.CancelToken(),
    )
    assert total_pages == 4
    assert ocr_pages == []
    inspected_visuals = [
        b
        for b in native_blocks
        if b.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
    ]
    assert len(inspected_visuals) == 1
    assert inspected_visuals[0].span.bbox == fig.span.bbox


def test_pdf_visual_harvester_raster_ocr_and_crop_max_side(tmp_path: Path) -> None:
    """Raster figure with minimal embedded text invokes OCR and caps crop side at 1024px."""
    big_raster = _make_png_bytes(1600, 1200, (30, 90, 170))
    pdf_path = tmp_path / "raster_fig.pdf"
    crops_dir = tmp_path / "crops"

    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text(
        (50, 70),
        "Detailed architecture overview shown below in the structural diagram.",
        fontsize=11,
    )
    pg.insert_image(pymupdf.Rect(60, 120, 540, 480), stream=big_raster)
    pg.insert_text((100, 505), "Figure 2 - System Architecture", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    fake_ocr = _FakeOCR("NODE-1 -> NODE-2")
    parser = pdf_pymupdf.PyMuPDFParser(crops_dir=crops_dir)
    parsed = parser.parse(pdf_path, ocr=fake_ocr, on_page=None, cancel=models.CancelToken())

    visuals = [
        b
        for b in parsed.blocks
        if b.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
    ]
    assert len(visuals) == 1
    assert fake_ocr.calls == 1
    fig = visuals[0]
    assert fig.span.visual_caption == "Figure 2 - System Architecture"
    assert "NODE-1 -> NODE-2" in fig.text
    assert fig.span.ocr_confidence == 0.93
    assert fig.span.media_path is not None
    with Image.open(fig.span.media_path) as crop_img:
        assert max(crop_img.size) <= 1024


def test_docx_parser_extracts_media_filters_icons_and_dedupes_with_ocr(tmp_path: Path) -> None:
    """DocxParser extracts word/media/* figures, skips <64px icons and SHA duplicates."""
    icon_path = tmp_path / "icon.png"
    main_fig_path = tmp_path / "diagram.png"
    dup_fig_path = tmp_path / "diagram_dup.png"
    crops_dir = tmp_path / "docx_crops"

    icon_path.write_bytes(_make_png_bytes(32, 32, (200, 200, 0)))
    main_bytes = _make_png_bytes(1400, 700, (40, 140, 90))
    main_fig_path.write_bytes(main_bytes)
    dup_fig_path.write_bytes(main_bytes)

    doc = docx.Document()
    doc.add_heading("Раздел 2. Архитектура", level=1)
    doc.add_paragraph("Мелкая иконка не должна попасть в индекс:")
    doc.add_picture(str(icon_path))
    doc.add_paragraph("Основная структурная схема модуля представлена далее:")
    doc.add_picture(str(main_fig_path))
    doc.add_paragraph("Рисунок 2 – Структурная схема модуля")
    doc.add_paragraph("Повторная вставка той же картинки должна быть пропущена:")
    doc.add_picture(str(dup_fig_path))

    docx_path = tmp_path / "spec.docx"
    doc.save(str(docx_path))

    fake_ocr = _FakeOCR("MODBUS TCP GATEWAY")
    parser = office_text.DocxParser(crops_dir=crops_dir)
    parsed = parser.parse(docx_path, ocr=fake_ocr, on_page=None, cancel=models.CancelToken())

    visuals = [
        b
        for b in parsed.blocks
        if b.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
    ]
    assert len(visuals) == 1
    assert fake_ocr.calls == 1
    fig = visuals[0]
    assert fig.span.section_title == "Раздел 2. Архитектура"
    assert fig.span.visual_caption == "Рисунок 2 – Структурная схема модуля"
    assert "MODBUS TCP GATEWAY" in fig.text
    assert "Основная структурная схема модуля" in fig.text
    assert fig.span.media_path is not None
    crop_file = Path(fig.span.media_path)
    assert crop_file.is_file()
    with Image.open(crop_file) as crop_img:
        assert max(crop_img.size) <= 1024
