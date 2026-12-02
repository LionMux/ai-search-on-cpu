"""Tests for deterministic text chunking and EvidenceSpan coordinate preservation."""

from __future__ import annotations

from aisearch.core import chunker, config
from aisearch.domain import models


def _make_block(
    block_index: int,
    text: str,
    *,
    page_number: int | None = 1,
    sheet_name: str | None = None,
    section_title: str | None = None,
    char_start: int = 0,
    extraction_method: models.ExtractionMethod = models.ExtractionMethod.NATIVE,
    ocr_confidence: float | None = None,
    table_header_prefix: str | None = None,
) -> models.ExtractedBlock:
    span = models.EvidenceSpan(
        page_number=page_number,
        sheet_name=sheet_name,
        section_title=section_title,
        char_start=char_start,
        char_end=char_start + len(text),
        extraction_method=extraction_method,
        ocr_confidence=ocr_confidence,
    )
    return models.ExtractedBlock(
        block_index=block_index,
        text=text,
        span=span,
        table_header_prefix=table_header_prefix,
    )


def test_chunk_blocks_skips_empty_and_preserves_metadata() -> None:
    cfg = config.ChunkingConfig(chunk_size_chars=300, chunk_overlap_chars=50, min_chunk_chars=20)
    tc = chunker.TextChunker(cfg)
    blocks = [
        _make_block(0, "   \n\t  ", page_number=1),
        _make_block(
            1,
            "Договор поставки № 14-А от 12.05.2026 заключён на сумму 1 500 000 руб.",
            page_number=3,
            section_title="Предмет договора",
            char_start=100,
            extraction_method=models.ExtractionMethod.OCR,
            ocr_confidence=0.94,
        ),
    ]

    result = tc.chunk_blocks(
        blocks,
        source_id="src-1",
        workspace_id="ws-1",
        source_name="contract.pdf",
        relative_path="docs/contract.pdf",
    )

    assert len(result) == 1
    c = result[0]
    assert c.chunk_id is None
    assert c.chunk_index == 0
    assert c.source_id == "src-1"
    assert c.workspace_id == "ws-1"
    assert c.source_name == "contract.pdf"
    assert c.relative_path == "docs/contract.pdf"
    assert c.chunking_version == cfg.chunking_version
    assert c.span.page_number == 3
    assert c.span.section_title == "Предмет договора"
    assert c.span.char_start == 100
    assert c.span.char_end == 100 + len(blocks[1].text)
    assert c.span.extraction_method == models.ExtractionMethod.OCR
    assert c.span.ocr_confidence == 0.94
    assert c.token_estimate >= 1


def test_chunk_blocks_splits_with_overlap_and_sentence_boundaries() -> None:
    cfg = config.ChunkingConfig(chunk_size_chars=120, chunk_overlap_chars=30, min_chunk_chars=25)
    tc = chunker.TextChunker(cfg)
    text = (
        "Первое предложение содержит важный факт о компании Альфа за 2025 год. "
        "Второе предложение описывает бюджет 450 млн руб. и сроки поставки оборудования. "
        "Третье предложение фиксирует гарантийный срок ровно 24 месяца с даты приёмки."
    )
    blocks = [_make_block(0, text, page_number=2, char_start=50)]

    chunks = tc.chunk_blocks(blocks, source_id="s1", workspace_id="w1")

    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert len(c.text) <= cfg.chunk_size_chars + cfg.min_chunk_chars
        assert c.span.page_number == 2
        assert c.span.char_start >= 50
        assert c.span.char_end > c.span.char_start
    # Reconstructed chunks must cover both beginning and end of the original block
    assert "Первое предложение" in chunks[0].text
    assert "24 месяца" in chunks[-1].text


def test_chunk_blocks_repeats_xlsx_header_prefix_across_splits() -> None:
    cfg = config.ChunkingConfig(chunk_size_chars=220, chunk_overlap_chars=30, min_chunk_chars=20)
    tc = chunker.TextChunker(cfg)
    prefix = "[Лист: Расходы | Столбцы: Статья; Сумма; Комментарий]"
    rows = "\n".join(
        f"Строка {i}: Оборудование серверное; {100 + i} тыс. руб.; Поставка в офис"
        for i in range(1, 10)
    )
    block = _make_block(
        0,
        f"{prefix}\n{rows}",
        page_number=None,
        sheet_name="Расходы",
        table_header_prefix=prefix,
    )

    chunks = tc.chunk_blocks([block], source_id="xlsx-1", workspace_id="ws-1")

    assert len(chunks) >= 2
    for c in chunks:
        assert c.text.startswith(prefix)
        # Prefix must not be duplicated twice inside a single chunk
        assert c.text.count(prefix) == 1
        assert c.span.sheet_name == "Расходы"


def test_chunk_blocks_merges_tiny_trailing_fragment_within_same_page() -> None:
    cfg = config.ChunkingConfig(chunk_size_chars=100, chunk_overlap_chars=0, min_chunk_chars=50)
    tc = chunker.TextChunker(cfg)
    body = ("А" * 80) + ". " + ("Б" * 15) + "."
    chunks = tc.chunk_blocks(
        [_make_block(0, body, page_number=1)],
        source_id="s1",
        workspace_id="w1",
    )

    assert len(chunks) == 1
    assert "А" * 80 in chunks[0].text
    assert "Б" * 15 in chunks[0].text


def test_chunk_blocks_does_not_merge_across_different_pages() -> None:
    cfg = config.ChunkingConfig(chunk_size_chars=200, chunk_overlap_chars=0, min_chunk_chars=50)
    tc = chunker.TextChunker(cfg)
    blocks = [
        _make_block(0, "Короткий текст на первой странице.", page_number=1),
        _make_block(1, "Короткий текст на второй странице.", page_number=2),
    ]

    chunks = tc.chunk_blocks(blocks, source_id="s1", workspace_id="w1")

    assert len(chunks) == 2
    assert chunks[0].span.page_number == 1
    assert chunks[1].span.page_number == 2


def test_estimate_tokens_handles_empty_and_nonempty_strings() -> None:
    tc = chunker.TextChunker()
    assert tc.estimate_tokens("") == 0
    assert tc.estimate_tokens("x") == 1
    assert tc.estimate_tokens("a" * 35) == 10
