"""Tests for PDF, DOCX, XLSX, PlainText, Image parsers and real RapidOCR Cyrillic."""

from __future__ import annotations

from pathlib import Path

import docx
import openpyxl
import pymupdf
import pytest

from aisearch.adapters import config as adapters_config
from aisearch.adapters.ocr import rapidocr_cyrillic
from aisearch.adapters.parsers import office_text, pdf_pymupdf
from aisearch.domain import models


class _FakeOCR:
    def __init__(self, text: str = "Распознанный текст со скана", confidence: float = 0.91) -> None:
        self.text = text
        self.confidence = confidence
        self.calls = 0

    def recognize(self, image_bytes: bytes) -> models.OCRPageResult:
        self.calls += 1
        assert image_bytes.startswith(b"\x89PNG")
        return models.OCRPageResult(text=self.text, confidence=self.confidence, lines_count=1)

    def version(self) -> str:
        return "fake-ocr-v1"


def _get_pdf_parser_cls() -> type:
    cls = getattr(pdf_pymupdf, "PyMuPDFParser", None) or getattr(
        pdf_pymupdf, "PdfPyMuPdfParser", None
    )
    assert cls is not None
    return cls


def test_pdf_parser_exports_expected_facade_class_name() -> None:
    """ApplicationFacade.create_default imports PyMuPDFParser from pdf_pymupdf."""
    assert hasattr(pdf_pymupdf, "PyMuPDFParser")


def test_docx_parser_extracts_sections_and_tables(tmp_path: Path) -> None:
    doc = docx.Document()
    doc.add_heading("Раздел 1. Условия", level=1)
    doc.add_paragraph("Оплата производится в течение 10 рабочих дней.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Этап"
    tbl.cell(0, 1).text = "Сумма"
    tbl.cell(1, 0).text = "Аванс"
    tbl.cell(1, 1).text = "500 000 руб."
    file_path = tmp_path / "contract.docx"
    doc.save(str(file_path))

    parser = office_text.DocxParser()
    parsed = parser.parse(file_path, ocr=None, on_page=None, cancel=models.CancelToken())

    assert len(parsed.blocks) == 2
    assert parsed.blocks[0].span.section_title == "Раздел 1. Условия"
    assert "10 рабочих дней" in parsed.blocks[0].text
    assert parsed.blocks[1].table_header_prefix == "[Таблица: Этап; Сумма]"
    assert "Аванс | 500 000 руб." in parsed.blocks[1].text


def test_xlsx_parser_includes_sheet_and_column_header_prefix(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "Смета"
    ws1.append(["Статья", "Бюджет", "Валюта"])
    ws1.append(["Сервер CPU", 450000, "RUB"])
    ws2 = wb.create_sheet("График")
    ws2.append(["Месяц", "План"])
    ws2.append(["Июнь", "Запуск"])
    file_path = tmp_path / "budget.xlsx"
    wb.save(str(file_path))

    parser = office_text.XlsxParser()
    parsed = parser.parse(file_path, ocr=None, on_page=None, cancel=models.CancelToken())

    assert len(parsed.blocks) == 2
    assert parsed.blocks[0].span.sheet_name == "Смета"
    assert parsed.blocks[0].table_header_prefix == "[Лист: Смета | Столбцы: Статья; Бюджет; Валюта]"
    assert parsed.blocks[0].text.startswith("[Лист: Смета | Столбцы: Статья; Бюджет; Валюта]")
    assert "Сервер CPU" in parsed.blocks[0].text
    assert parsed.blocks[1].span.sheet_name == "График"


def test_plain_text_parser_handles_cp1251_and_markdown_sections(tmp_path: Path) -> None:
    cp_file = tmp_path / "legacy_win.txt"
    cp_file.write_bytes("Отчёт по продажам за квартал 2026".encode("cp1251"))

    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "# Введение\nПервый абзац.\n```python\n# комментарий внутри кода\nx = 1\n```\n"
        "## **Детали**\nВторой абзац.",
        encoding="utf-8",
    )

    parser = office_text.PlainTextParser()
    cp_parsed = parser.parse(cp_file, ocr=None, on_page=None, cancel=models.CancelToken())
    md_parsed = parser.parse(md_file, ocr=None, on_page=None, cancel=models.CancelToken())

    assert "Отчёт по продажам" in cp_parsed.blocks[0].text
    assert len(md_parsed.blocks) == 2
    assert md_parsed.blocks[0].span.section_title == "Введение"
    assert md_parsed.blocks[1].span.section_title == "Детали"


def test_pdf_parser_routes_sparse_and_garbage_pages_to_ocr_and_rejects_encrypted(
    tmp_path: Path,
) -> None:
    parser_cls = _get_pdf_parser_cls()
    parser = parser_cls()

    # Create a tiny PNG image to embed as a scanned page
    img_doc = pymupdf.open()
    img_page = img_doc.new_page(width=200, height=80)
    img_page.insert_text((10, 40), "SCAN", fontsize=16)
    scan_png = img_page.get_pixmap(dpi=100).tobytes("png")
    img_doc.close()

    pdf_path = tmp_path / "mixed.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "This native PDF page contains sufficient clean text above the forty character threshold.",
    )
    p2 = doc.new_page()
    p2.insert_image(pymupdf.Rect(50, 50, 250, 130), stream=scan_png)
    doc.save(str(pdf_path))
    doc.close()

    fake_ocr = _FakeOCR("Текст со сканированной второй страницы")
    progress_calls: list[tuple[int, int]] = []
    parsed = parser.parse(
        pdf_path,
        ocr=fake_ocr,
        on_page=lambda cur, tot: progress_calls.append((cur, tot)),
        cancel=models.CancelToken(),
    )

    assert parsed.total_pages == 2
    assert parsed.ocr_pages_processed == 1
    assert fake_ocr.calls == 1
    assert progress_calls == [(1, 2), (2, 2)]
    assert parsed.blocks[0].span.extraction_method == models.ExtractionMethod.NATIVE
    assert parsed.blocks[1].span.extraction_method == models.ExtractionMethod.OCR
    assert parsed.blocks[1].span.page_number == 2

    # Garbage glyphs (>15% replacement char \ufffd) must trigger OCR
    assert parser.page_needs_ocr("\ufffd" * 20 + "normal text", has_visual=False) is True

    # Encrypted PDF must raise ValueError cleanly
    enc_path = tmp_path / "encrypted.pdf"
    enc_doc = pymupdf.open()
    enc_doc.new_page().insert_text((50, 50), "Secret")
    enc_doc.save(
        str(enc_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    enc_doc.close()
    with pytest.raises(ValueError, match="encrypted"):
        parser.parse(enc_path, ocr=fake_ocr, on_page=None, cancel=models.CancelToken())


def test_image_parser_and_real_local_rapidocr_cyrillic(tmp_path: Path) -> None:
    model_file = Path("data/models/ocr/inference.onnx")
    if not model_file.is_file():
        pytest.skip("Local RapidOCR Cyrillic model not found in data/models/ocr/inference.onnx")

    # Render clean high-contrast Cyrillic text into a PNG image using Windows Arial font
    doc = pymupdf.open()
    page = doc.new_page(width=640, height=160)
    arial_font = Path("C:/Windows/Fonts/arial.ttf")
    if arial_font.is_file():
        page.insert_font(fontname="arial", fontfile=str(arial_font))
        page.insert_text((30, 80), "ДОГОВОР ПОСТАВКИ 2026", fontsize=28, fontname="arial")
    else:
        page.insert_text((30, 80), "CONTRACT DELIVERY 2026", fontsize=28)
    png_bytes = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()

    img_path = tmp_path / "scan_ru.png"
    img_path.write_bytes(png_bytes)

    ocr_cfg = adapters_config.OCRConfig(
        models_dir=Path("data/models/ocr").resolve(),
        auto_download_if_missing=False,
    )
    provider = rapidocr_cyrillic.RapidOCRCyrillicProvider(ocr_cfg=ocr_cfg)
    img_parser = office_text.ImageParser()

    parsed = img_parser.parse(img_path, ocr=provider, on_page=None, cancel=models.CancelToken())

    assert parsed.ocr_pages_processed == 1
    assert len(parsed.blocks) == 1
    recognized = parsed.blocks[0].text.upper()
    assert "ДОГОВОР" in recognized or "ПОСТАВКИ" in recognized
    assert "2026" in recognized
