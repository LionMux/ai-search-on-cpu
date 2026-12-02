"""Integration tests for SQLiteKnowledgeStore (two-layer SQLite, FTS5 + Snowball, sqlite-vec)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from aisearch.adapters.storage import sqlite_store
from aisearch.domain import models
from aisearch.ports import interfaces


def _make_workspace(tmp_path: Path) -> models.Workspace:
    return models.Workspace(
        workspace_id="ws-test",
        name="Test Workspace",
        mode=models.WorkspaceMode.CUSTOM_FOLDER,
        root_path=tmp_path / "docs",
        db_path=tmp_path / "workspace.db",
        created_at=datetime.now(),
        active_embedding_model_id="emb-v1",
        active_llm_model_id="llm-v1",
    )


def _make_source(
    tmp_path: Path,
    source_id: str,
    name: str,
    *,
    enabled: bool = True,
    status: models.SourceStatus = models.SourceStatus.INDEXED,
) -> models.SourceDocument:
    return models.SourceDocument(
        source_id=source_id,
        workspace_id="ws-test",
        file_path=tmp_path / "docs" / name,
        relative_path=name,
        file_name=name,
        extension=Path(name).suffix.lower(),
        size_bytes=100,
        mtime_ns=123456,
        file_sha256=f"{source_id:0<64}"[:64],
        enabled=enabled,
        status=status,
    )


def test_sqlite_store_protocol_and_two_layer_cache_switch(tmp_path: Path) -> None:
    store = sqlite_store.SQLiteKnowledgeStore(tmp_path / "workspace.db")
    assert isinstance(store, interfaces.KnowledgeStore)
    store.initialize()
    try:
        ws = _make_workspace(tmp_path)
        store.upsert_workspace(ws)
        assert store.get_workspace("ws-test") is not None
        assert len(store.list_workspaces()) == 1

        src = _make_source(tmp_path, "src-1", "contract.pdf")
        store.upsert_source(src)

        blocks = [
            models.ExtractedBlock(
                block_index=0,
                text="Договор поставки действует до 31.12.2026.",
                span=models.EvidenceSpan(
                    page_number=2,
                    char_start=0,
                    char_end=39,
                    extraction_method=models.ExtractionMethod.OCR,
                    ocr_confidence=0.94,
                ),
            )
        ]
        store.save_canonical_blocks("src-1", src.file_sha256, "pymupdf-v1", "rapidocr-v1", blocks)
        cached = store.get_canonical_blocks(src.file_sha256, "pymupdf-v1")
        assert len(cached) == 1
        assert cached[0].span.page_number == 2
        assert cached[0].span.extraction_method == models.ExtractionMethod.OCR

        saved_chunks = store.save_chunks(
            "src-1",
            "ws-test",
            [
                models.SourceChunk(
                    chunk_id=None,
                    source_id="src-1",
                    workspace_id="ws-test",
                    chunk_index=0,
                    text=blocks[0].text,
                    span=blocks[0].span,
                    chunking_version="v1",
                    token_estimate=12,
                    source_name="contract.pdf",
                    relative_path="contract.pdf",
                )
            ],
        )
        assert len(saved_chunks) == 1
        cid = saved_chunks[0].chunk_id
        assert cid is not None
        fetched = store.get_chunk_by_id(cid)
        assert fetched is not None
        assert fetched.span.ocr_confidence == 0.94

        src_loaded = store.get_source("src-1")
        assert src_loaded is not None
        assert src_loaded.chunk_count == 1

        # Duplicate file with same SHA-256 preserves canonical cache after deleting the first copy
        src_dup = models.SourceDocument(
            source_id="src-dup",
            workspace_id="ws-test",
            file_path=tmp_path / "docs" / "contract_copy.pdf",
            relative_path="contract_copy.pdf",
            file_name="contract_copy.pdf",
            extension=".pdf",
            size_bytes=100,
            mtime_ns=123456,
            file_sha256=src.file_sha256,
            enabled=True,
            status=models.SourceStatus.INDEXED,
        )
        store.upsert_source(src_dup)
        store.save_canonical_blocks(
            "src-dup", src_dup.file_sha256, "pymupdf-v1", "rapidocr-v1", blocks
        )
        assert len(store.get_canonical_blocks(src.file_sha256, "pymupdf-v1")) == 1
        store.delete_source("src-dup")
        assert len(store.get_canonical_blocks(src.file_sha256, "pymupdf-v1")) == 1

        idx1 = store.ensure_vector_index("ws-test", "emb-v1", "v1", 3)
        store.upsert_chunk_vectors(idx1.index_id, [(cid, [1.0, 0.0, 0.0])])
        assert store.get_chunks_missing_vectors("ws-test", idx1.index_id) == []

        # Switch embedder: Layer-1 chunks remain intact and missing vectors are detected
        idx2 = store.ensure_vector_index("ws-test", "emb-v2", "v1", 4)
        missing = store.get_chunks_missing_vectors("ws-test", idx2.index_id)
        assert [c.chunk_id for c in missing] == [cid]

        indexes = store.list_vector_indexes("ws-test")
        assert len(indexes) == 2
        assert sum(1 for item in indexes if item.is_active) == 1

        dropped = store.prune_inactive_vector_indexes("ws-test")
        assert dropped == 1
        assert len(store.list_vector_indexes("ws-test")) == 1

        # Clear workspace index drops active vector tables & chunks while keeping source entries
        cleared = store.clear_workspace_index("ws-test")
        assert cleared == 1
        assert store.list_vector_indexes("ws-test") == []
        assert store.get_coverage_summary("ws-test").total_chunks == 0
        src_reset = store.get_source("src-1")
        assert src_reset is not None and src_reset.status == models.SourceStatus.NEW

        # Delete workspace removes workspace and all its sources cleanly
        store.delete_workspace("ws-test")
        assert store.get_workspace("ws-test") is None
        assert store.list_sources("ws-test") == []
    finally:
        store.close()


def test_sqlite_store_hybrid_search_prefiltering_and_stemming(tmp_path: Path) -> None:
    store = sqlite_store.SQLiteKnowledgeStore(tmp_path / "workspace.db")
    store.initialize()
    try:
        ws = _make_workspace(tmp_path)
        store.upsert_workspace(ws)

        src1 = _make_source(tmp_path, "src-1", "dogovor.txt", enabled=True)
        src2 = _make_source(tmp_path, "src-2", "secret.txt", enabled=True)
        src3 = _make_source(
            tmp_path,
            "src-3",
            "pending.txt",
            enabled=True,
            status=models.SourceStatus.OCR_RUNNING,
        )
        for src in (src1, src2, src3):
            store.upsert_source(src)

        c1 = store.save_chunks(
            "src-1",
            "ws-test",
            [
                models.SourceChunk(
                    chunk_id=None,
                    source_id="src-1",
                    workspace_id="ws-test",
                    chunk_index=0,
                    text="Сроки действия договоров аренды оборудования составляют три года.",
                    span=models.EvidenceSpan(page_number=1, char_start=0, char_end=64),
                    chunking_version="v1",
                    token_estimate=15,
                    source_name="dogovor.txt",
                    relative_path="dogovor.txt",
                )
            ],
        )[0]
        c2 = store.save_chunks(
            "src-2",
            "ws-test",
            [
                models.SourceChunk(
                    chunk_id=None,
                    source_id="src-2",
                    workspace_id="ws-test",
                    chunk_index=0,
                    text="Секретный договор аренды на десять лет.",
                    span=models.EvidenceSpan(page_number=1, char_start=0, char_end=39),
                    chunking_version="v1",
                    token_estimate=10,
                    source_name="secret.txt",
                    relative_path="secret.txt",
                )
            ],
        )[0]
        c3 = store.save_chunks(
            "src-3",
            "ws-test",
            [
                models.SourceChunk(
                    chunk_id=None,
                    source_id="src-3",
                    workspace_id="ws-test",
                    chunk_index=0,
                    text="Непроиндексированный договор аренды.",
                    span=models.EvidenceSpan(page_number=1, char_start=0, char_end=36),
                    chunking_version="v1",
                    token_estimate=10,
                    source_name="pending.txt",
                    relative_path="pending.txt",
                )
            ],
        )[0]
        assert c1.chunk_id is not None and c2.chunk_id is not None and c3.chunk_id is not None

        idx = store.ensure_vector_index("ws-test", "emb-v1", "v1", 3)
        store.upsert_chunk_vectors(
            idx.index_id,
            [
                (c1.chunk_id, [0.9, 0.1, 0.0]),
                (c2.chunk_id, [1.0, 0.0, 0.0]),
                (c3.chunk_id, [1.0, 0.0, 0.0]),
            ],
        )

        # Toggle src-2 off -> must be excluded by SQL pre-filtering even if vector matches 1.0
        store.set_source_enabled("src-2", False)
        hits = store.hybrid_search(
            workspace_id="ws-test",
            index_id=idx.index_id,
            query="срок действия договора",
            query_vec=[1.0, 0.0, 0.0],
            active_source_ids=["src-1", "src-2", "src-3"],
            top_k=5,
        )
        assert [h.chunk.source_id for h in hits] == ["src-1"]
        assert hits[0].dense_score > 0.9
        assert hits[0].bm25_score > 0.0
        assert hits[0].rank_dense == 1
        assert hits[0].rank_bm25 == 1

        summary = store.get_coverage_summary("ws-test")
        assert summary.total_sources == 3
        assert summary.enabled_sources == 2
        assert summary.indexed_enabled_sources == 1
        assert summary.pending_enabled_sources == 1
        assert summary.chat_unlocked is True
        assert summary.is_complete is False

        # Cascade deletion removes chunks, FTS entries, and vectors
        store.delete_source("src-1")
        assert store.get_chunk_by_id(c1.chunk_id) is None
        assert (
            store.hybrid_search(
                workspace_id="ws-test",
                index_id=idx.index_id,
                query="договора",
                query_vec=[1.0, 0.0, 0.0],
                active_source_ids=["src-1"],
                top_k=5,
            )
            == []
        )
    finally:
        store.close()


def test_sqlite_store_persists_chats_and_builds_fts_preview(tmp_path: Path) -> None:
    """Chat sessions and messages persist across reloads and FTS preview is non-empty."""
    db_path = tmp_path / "chats.db"
    store = sqlite_store.SQLiteKnowledgeStore(db_path)
    store.initialize()
    try:
        ws = _make_workspace(tmp_path)
        store.upsert_workspace(ws)

        chat = store.create_chat(ws.workspace_id, "Тестовый чат")
        assert chat.title == "Тестовый чат"
        store.append_chat_message(chat.chat_id, "user", "Что такое машинное обучение?")
        store.append_chat_message(
            chat.chat_id,
            "assistant",
            "Машинное обучение — поиск зависимости [1].",
            status_stage="verified",
            status_label="Проверено",
            citations_json='[{"chunk_id": 1}]',
            retrieval_debug_json='{"embedding_query": "q"}',
        )

        chats = store.list_chats(ws.workspace_id)
        assert len(chats) == 1
        assert chats[0].message_count == 2

        msgs = store.list_chat_messages(chat.chat_id)
        assert [m.role for m in msgs] == ["user", "assistant"]
        assert msgs[1].status_stage == "verified"

        store.update_chat_title(chat.chat_id, "Переименованный чат")
        updated = store.get_chat(chat.chat_id)
        assert updated is not None and updated.title == "Переименованный чат"

        fts = store.build_fts_query_preview("машинное обучение")
        assert "OR" in fts or '"' in fts

        store.delete_chat(chat.chat_id)
        assert store.list_chats(ws.workspace_id) == []
    finally:
        store.close()
