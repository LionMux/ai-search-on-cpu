"""Tests for visual EvidenceSpan models, atomic visual chunking, and SQLite migration/round-trip."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from aisearch.adapters.storage import sqlite_store
from aisearch.core import chunker, config
from aisearch.domain import models


def _make_workspace(tmp_path: Path) -> models.Workspace:
    return models.Workspace(
        workspace_id="ws-vis",
        name="Visual Workspace",
        mode=models.WorkspaceMode.CUSTOM_FOLDER,
        root_path=tmp_path / "docs",
        db_path=tmp_path / "workspace.db",
        created_at=datetime.now(),
        active_embedding_model_id="emb-mm-v1",
        active_llm_model_id="gemma-4",
    )


def _make_source(tmp_path: Path, source_id: str = "src-vis") -> models.SourceDocument:
    return models.SourceDocument(
        source_id=source_id,
        workspace_id="ws-vis",
        file_path=tmp_path / "docs" / "manual.pdf",
        relative_path="manual.pdf",
        file_name="manual.pdf",
        extension=".pdf",
        size_bytes=2048,
        mtime_ns=999999,
        file_sha256="a" * 64,
        enabled=True,
        status=models.SourceStatus.INDEXED,
    )


def test_domain_visual_defaults_and_multimodal_types(tmp_path: Path) -> None:
    span = models.EvidenceSpan(page_number=1)
    assert span.bbox is None
    assert span.media_path is None
    assert span.visual_caption is None

    mm_item = models.MultimodalEmbedInput(text="Рисунок 76", image_path="/tmp/fig76.png")
    assert mm_item.text == "Рисунок 76"
    assert mm_item.image_path == "/tmp/fig76.png"

    msg = models.ChatMessage(role="user", content="Поясни схему", image_paths=("/tmp/fig76.png",))
    assert msg.image_paths == ("/tmp/fig76.png",)

    rt = models.LLMRuntimeConfig(mmproj_path=tmp_path / "mmproj.gguf", image_max_tokens=256)
    assert rt.mmproj_path == tmp_path / "mmproj.gguf"
    assert rt.image_max_tokens == 256

    prof = models.ModelProfile(
        model_id="m1",
        display_name="M1",
        role=models.ModelRole.LLM,
        repo_id="org/repo",
        filename="model.gguf",
        quantization="Q4_K_M",
        estimated_ram_mb=4000,
        estimated_disk_mb=3000,
        mmproj_filename="mmproj-F16.gguf",
        mmproj_local_path=tmp_path / "mmproj-F16.gguf",
    )
    assert prof.mmproj_filename == "mmproj-F16.gguf"
    assert prof.mmproj_local_path == tmp_path / "mmproj-F16.gguf"


def test_chunker_keeps_visual_figure_atomic_with_metadata() -> None:
    cfg = config.ChunkingConfig(chunk_size_chars=120, chunk_overlap_chars=30, min_chunk_chars=25)
    tc = chunker.TextChunker(cfg)
    long_caption = (
        "Рисунок 76 – Структурная схема дифференциальной защиты линии ТОР 300 ДЗЛ 56Х. "
        + ("Подробное описание элементов схемы и связей между блоками защиты. " * 6)
    )
    bbox = (0.125, 0.25, 0.875, 0.72)
    visual_block = models.ExtractedBlock(
        block_index=0,
        text=long_caption,
        span=models.EvidenceSpan(
            page_number=79,
            section_title="5.2 Структурная схема",
            char_start=10,
            char_end=10 + len(long_caption),
            extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
            bbox=bbox,
            media_path="crops/page_79_fig_1.png",
            visual_caption="Рисунок 76 – Структурная схема",
        ),
    )
    media_native_block = models.ExtractedBlock(
        block_index=1,
        text="",
        span=models.EvidenceSpan(
            page_number=80,
            char_start=0,
            char_end=0,
            extraction_method=models.ExtractionMethod.NATIVE,
            bbox=(0.1, 0.1, 0.5, 0.5),
            media_path="crops/page_80_fig_2.png",
            visual_caption="Рисунок 77 – Векторная диаграмма",
        ),
    )
    text_block = models.ExtractedBlock(
        block_index=2,
        text="Короткий текстовый комментарий на той же странице 80.",
        span=models.EvidenceSpan(
            page_number=80,
            char_start=100,
            char_end=153,
            extraction_method=models.ExtractionMethod.NATIVE,
        ),
    )

    chunks = tc.chunk_blocks(
        [visual_block, media_native_block, text_block],
        source_id="src-1",
        workspace_id="ws-vis",
        source_name="manual.pdf",
        relative_path="manual.pdf",
    )

    assert len(chunks) == 3
    assert [c.chunk_index for c in chunks] == [0, 1, 2]

    c0 = chunks[0]
    assert len(c0.text) > cfg.chunk_size_chars
    assert c0.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
    assert c0.span.page_number == 79
    assert c0.span.bbox == bbox
    assert c0.span.media_path == "crops/page_79_fig_1.png"
    assert c0.span.visual_caption == "Рисунок 76 – Структурная схема"

    c1 = chunks[1]
    assert c1.text == "Рисунок 77 – Векторная диаграмма"
    assert c1.span.media_path == "crops/page_80_fig_2.png"
    assert c1.span.bbox == (0.1, 0.1, 0.5, 0.5)

    c2 = chunks[2]
    assert c2.span.media_path is None
    assert c2.span.bbox is None


def test_sqlite_store_migrates_legacy_db_without_visual_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.executescript(
            """
            CREATE TABLE workspaces (
                workspace_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                mode TEXT NOT NULL,
                root_path TEXT NOT NULL,
                db_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                active_embedding_model_id TEXT,
                active_llm_model_id TEXT
            );
            CREATE TABLE sources (
                source_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                file_name TEXT NOT NULL,
                extension TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                file_sha256 TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL,
                error_message TEXT,
                total_pages INTEGER NOT NULL DEFAULT 0,
                ocr_pages_done INTEGER NOT NULL DEFAULT 0,
                ocr_pages_total INTEGER NOT NULL DEFAULT 0,
                indexed_at TEXT
            );
            CREATE TABLE canonical_blocks (
                block_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                parser_version TEXT NOT NULL,
                ocr_version TEXT,
                block_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                page_number INTEGER,
                sheet_name TEXT,
                section_title TEXT,
                char_start INTEGER NOT NULL DEFAULT 0,
                char_end INTEGER NOT NULL DEFAULT 0,
                extraction_method TEXT NOT NULL,
                ocr_confidence REAL,
                table_header_prefix TEXT
            );
            CREATE TABLE chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                page_number INTEGER,
                sheet_name TEXT,
                section_title TEXT,
                char_start INTEGER NOT NULL DEFAULT 0,
                char_end INTEGER NOT NULL DEFAULT 0,
                extraction_method TEXT NOT NULL,
                ocr_confidence REAL,
                chunking_version TEXT NOT NULL,
                token_estimate INTEGER NOT NULL DEFAULT 0,
                source_name TEXT NOT NULL DEFAULT '',
                relative_path TEXT NOT NULL DEFAULT ''
            );
            """
        )
        now_iso = datetime.now().isoformat()
        conn.execute(
            "INSERT INTO workspaces VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("ws-vis", "Legacy", "custom_folder", str(tmp_path), str(db_path), now_iso, None, None),
        )
        conn.execute(
            "INSERT INTO sources VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'INDEXED', NULL, 1, 0, 0, ?)",
            (
                "src-old",
                "ws-vis",
                str(tmp_path / "old.pdf"),
                "old.pdf",
                "old.pdf",
                ".pdf",
                10,
                1,
                "b" * 64,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT INTO canonical_blocks (
                source_id, file_sha256, parser_version, ocr_version, block_index,
                text, page_number, sheet_name, section_title,
                char_start, char_end, extraction_method, ocr_confidence, table_header_prefix
            ) VALUES (?, ?, ?, NULL, 0, ?, 1, NULL, NULL, 0, 20, 'native', NULL, NULL)
            """,
            ("src-old", "b" * 64, "v1", "Старый текстовый блок"),
        )
        conn.execute(
            """
            INSERT INTO chunks (
                source_id, workspace_id, chunk_index, text, page_number, sheet_name,
                section_title, char_start, char_end, extraction_method, ocr_confidence,
                chunking_version, token_estimate, source_name, relative_path
            ) VALUES (
                ?, ?, 0, ?, 1, NULL, NULL, 0, 20, 'native', NULL, 'v1', 6, 'old.pdf', 'old.pdf'
            )
            """,
            ("src-old", "ws-vis", "Старый текстовый блок"),
        )
    conn.close()

    store = sqlite_store.SQLiteKnowledgeStore(db_path)
    store.initialize()
    try:
        # Idempotent re-initialize should also succeed
        store.close()
        store.initialize()

        check_conn = sqlite3.connect(str(db_path))
        cb_info = check_conn.execute("PRAGMA table_info(canonical_blocks)").fetchall()
        ch_info = check_conn.execute("PRAGMA table_info(chunks)").fetchall()
        cb_cols = {row[1] for row in cb_info}
        ch_cols = {row[1] for row in ch_info}
        check_conn.close()
        for expected in ("bbox_json", "media_path", "visual_caption"):
            assert expected in cb_cols
            assert expected in ch_cols

        cached = store.get_canonical_blocks("b" * 64, "v1")
        assert len(cached) == 1
        assert cached[0].span.bbox is None
        assert cached[0].span.media_path is None
        assert cached[0].span.visual_caption is None

        legacy_chunk = store.get_chunk_by_id(1)
        assert legacy_chunk is not None
        assert legacy_chunk.text == "Старый текстовый блок"
        assert legacy_chunk.span.bbox is None
        assert legacy_chunk.span.media_path is None
        assert legacy_chunk.span.visual_caption is None
    finally:
        store.close()


def test_visual_figure_roundtrip_chunker_storage_and_hybrid_search(tmp_path: Path) -> None:
    store = sqlite_store.SQLiteKnowledgeStore(tmp_path / "workspace.db")
    store.initialize()
    try:
        ws = _make_workspace(tmp_path)
        store.upsert_workspace(ws)
        src = _make_source(tmp_path)
        store.upsert_source(src)

        fig_bbox = (0.1, 0.2, 0.9, 0.8)
        fig_caption = "Рисунок 76 – Структурная схема ДЗЛ"
        fig_media = str(tmp_path / "crops" / "fig76.png")
        blocks = [
            models.ExtractedBlock(
                block_index=0,
                text=f"{fig_caption}. Схема подключения токовых цепей дифференциальной защиты.",
                span=models.EvidenceSpan(
                    page_number=79,
                    section_title="5.2 Схемы",
                    char_start=0,
                    char_end=84,
                    extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
                    bbox=fig_bbox,
                    media_path=fig_media,
                    visual_caption=fig_caption,
                ),
            ),
            models.ExtractedBlock(
                block_index=1,
                text="Обычный текстовый абзац о проверке изоляции вторичных цепей.",
                span=models.EvidenceSpan(
                    page_number=80,
                    char_start=85,
                    char_end=146,
                    extraction_method=models.ExtractionMethod.NATIVE,
                ),
            ),
        ]

        store.save_canonical_blocks(src.source_id, src.file_sha256, "pymupdf-v2", None, blocks)
        restored_blocks = store.get_canonical_blocks(src.file_sha256, "pymupdf-v2")
        assert len(restored_blocks) == 2
        assert restored_blocks[0].span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
        assert restored_blocks[0].span.bbox == fig_bbox
        assert restored_blocks[0].span.media_path == fig_media
        assert restored_blocks[0].span.visual_caption == fig_caption
        assert restored_blocks[1].span.bbox is None

        tc = chunker.TextChunker(config.ChunkingConfig(chunk_size_chars=50, chunk_overlap_chars=10))
        chunked = tc.chunk_blocks(
            restored_blocks,
            source_id=src.source_id,
            workspace_id=ws.workspace_id,
            source_name=src.file_name,
            relative_path=src.relative_path,
        )
        # First visual block must stay atomic despite chunk_size_chars=50
        visual_chunks = [
            c
            for c in chunked
            if c.span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
        ]
        assert len(visual_chunks) == 1

        saved = store.save_chunks(src.source_id, ws.workspace_id, chunked)
        vis_chunk = saved[0]
        assert vis_chunk.chunk_id is not None

        by_id = store.get_chunk_by_id(vis_chunk.chunk_id)
        assert by_id is not None
        assert by_id.span.bbox == fig_bbox
        assert by_id.span.media_path == fig_media
        assert by_id.span.visual_caption == fig_caption
        assert by_id.span.page_number == 79

        idx = store.ensure_vector_index(ws.workspace_id, "emb-mm-v1", "v1", 3)
        missing = store.get_chunks_missing_vectors(ws.workspace_id, idx.index_id)
        assert missing[0].span.bbox == fig_bbox
        assert missing[0].span.media_path == fig_media
        assert missing[0].span.visual_caption == fig_caption

        vectors = [
            (c.chunk_id, [1.0, 0.0, 0.0] if i == 0 else [0.0, 1.0, 0.0])
            for i, c in enumerate(missing)
            if c.chunk_id is not None
        ]
        store.upsert_chunk_vectors(idx.index_id, vectors)

        hits = store.hybrid_search(
            workspace_id=ws.workspace_id,
            index_id=idx.index_id,
            query="схема ДЗЛ Рисунок 76",
            query_vec=[1.0, 0.0, 0.0],
            active_source_ids=[src.source_id],
            top_k=3,
        )
        assert hits
        top_span = hits[0].chunk.span
        assert top_span.extraction_method == models.ExtractionMethod.VISUAL_FIGURE
        assert top_span.bbox == fig_bbox
        assert top_span.media_path == fig_media
        assert top_span.visual_caption == fig_caption
        assert top_span.page_number == 79
    finally:
        store.close()
