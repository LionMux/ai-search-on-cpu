"""Two-layer SQLite + FTS5 + sqlite-vec KnowledgeStore adapter."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import snowballstemmer
import sqlite_vec

from aisearch.adapters import config as adapters_config
from aisearch.adapters.storage import config as storage_sql_config
from aisearch.domain import models

_WORD_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_CYRILLIC_CHAR_RE = re.compile(r"[А-Яа-яЁё]")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SQLiteKnowledgeStore:
    """Implements KnowledgeStore using two-layer SQLite, FTS5 with Snowball, and sqlite-vec."""

    def __init__(
        self,
        db_path: Path | str,
        storage_cfg: adapters_config.StorageConfig = (
            adapters_config.DEFAULT_ADAPTERS_CONFIG.storage
        ),
        sql_cfg: storage_sql_config.StorageSQLConfig = (
            storage_sql_config.DEFAULT_STORAGE_SQL_CONFIG
        ),
    ) -> None:
        self._db_path = Path(db_path) if str(db_path) != ":memory:" else Path(":memory:")
        self._is_memory = str(db_path) == ":memory:"
        self._cfg = storage_cfg
        self._sql = sql_cfg
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._ru_stemmer = snowballstemmer.stemmer(self._cfg.stemmer_ru_lang)
        self._en_stemmer = snowballstemmer.stemmer(self._cfg.stemmer_en_lang)

    def initialize(self) -> None:
        """Open SQLite connection, load sqlite-vec extension, and apply schema migrations."""
        with self._lock:
            if self._conn is not None:
                return

            if not self._is_memory:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)

            target = ":memory:" if self._is_memory else str(self._db_path)
            conn = sqlite3.connect(target, check_same_thread=False)
            conn.row_factory = sqlite3.Row

            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                conn.execute("SELECT vec_version()").fetchone()
            except Exception as exc:
                conn.close()
                raise RuntimeError(self._sql.vec_load_failed_msg.format(error=exc)) from exc

            conn.execute(f"PRAGMA busy_timeout = {int(self._cfg.busy_timeout_ms)}")
            conn.execute("PRAGMA foreign_keys = ON")
            if not self._is_memory:
                conn.execute(f"PRAGMA journal_mode = {self._cfg.journal_mode}")

            with conn:
                for stmt in self._sql.layer1_ddl:
                    conn.execute(stmt)
                self._ensure_visual_columns(conn)
                fts_name = self._validate_identifier(self._cfg.fts_table_name)
                conn.execute(self._sql.fts_ddl_template.format(fts_table=fts_name))
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (self._cfg.schema_version, datetime.now().isoformat()),
                )
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(
                    "ALTER TABLE chat_messages ADD COLUMN reasoning_text TEXT NOT NULL DEFAULT ''"
                )

            self._conn = conn

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    self._conn.close()
                self._conn = None

    def upsert_workspace(self, workspace: models.Workspace) -> None:
        """Insert or update workspace metadata."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO workspaces (
                        workspace_id, name, mode, root_path, db_path,
                        created_at, active_embedding_model_id, active_llm_model_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(workspace_id) DO UPDATE SET
                        name = excluded.name,
                        mode = excluded.mode,
                        root_path = excluded.root_path,
                        db_path = excluded.db_path,
                        active_embedding_model_id = excluded.active_embedding_model_id,
                        active_llm_model_id = excluded.active_llm_model_id
                    """,
                    (
                        workspace.workspace_id,
                        workspace.name,
                        workspace.mode.value,
                        str(workspace.root_path),
                        str(workspace.db_path),
                        workspace.created_at.isoformat(),
                        workspace.active_embedding_model_id,
                        workspace.active_llm_model_id,
                    ),
                )

    def get_workspace(self, workspace_id: str) -> models.Workspace | None:
        """Fetch a workspace by its identifier."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM workspaces WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
            return self._row_to_workspace(row) if row is not None else None

    def list_workspaces(self) -> list[models.Workspace]:
        """Return all registered workspaces."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute("SELECT * FROM workspaces ORDER BY created_at ASC").fetchall()
            return [self._row_to_workspace(r) for r in rows]

    def upsert_source(self, source: models.SourceDocument) -> None:
        """Insert or update a source document record."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO sources (
                        source_id, workspace_id, file_path, relative_path, file_name,
                        extension, size_bytes, mtime_ns, file_sha256, enabled, status,
                        error_message, total_pages, ocr_pages_done, ocr_pages_total, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id) DO UPDATE SET
                        file_path = excluded.file_path,
                        relative_path = excluded.relative_path,
                        file_name = excluded.file_name,
                        extension = excluded.extension,
                        size_bytes = excluded.size_bytes,
                        mtime_ns = excluded.mtime_ns,
                        file_sha256 = excluded.file_sha256,
                        enabled = excluded.enabled,
                        status = excluded.status,
                        error_message = excluded.error_message,
                        total_pages = excluded.total_pages,
                        ocr_pages_done = excluded.ocr_pages_done,
                        ocr_pages_total = excluded.ocr_pages_total,
                        indexed_at = excluded.indexed_at
                    """,
                    (
                        source.source_id,
                        source.workspace_id,
                        str(source.file_path),
                        source.relative_path,
                        source.file_name,
                        source.extension,
                        source.size_bytes,
                        source.mtime_ns,
                        source.file_sha256,
                        1 if source.enabled else 0,
                        source.status.value,
                        source.error_message,
                        source.total_pages,
                        source.ocr_pages_done,
                        source.ocr_pages_total,
                        source.indexed_at.isoformat() if source.indexed_at is not None else None,
                    ),
                )

    def get_source(self, source_id: str) -> models.SourceDocument | None:
        """Fetch a single source document record."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM chunks c WHERE c.source_id = s.source_id)
                           AS chunk_count
                FROM sources s
                WHERE s.source_id = ?
                """,
                (source_id,),
            ).fetchone()
            return self._row_to_source(row) if row is not None else None

    def list_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        """List all tracked sources in a workspace."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM chunks c WHERE c.source_id = s.source_id)
                           AS chunk_count
                FROM sources s
                WHERE s.workspace_id = ?
                ORDER BY s.relative_path ASC
                """,
                (workspace_id,),
            ).fetchall()
            return [self._row_to_source(r) for r in rows]

    def set_source_enabled(self, source_id: str, enabled: bool) -> None:
        """Toggle whether a source is included in hybrid search queries."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                cur = conn.execute(
                    "UPDATE sources SET enabled = ? WHERE source_id = ?",
                    (1 if enabled else 0, source_id),
                )
                if cur.rowcount == 0:
                    raise KeyError(f"Источник '{source_id}' не найден.")

    def update_source_status(
        self,
        source_id: str,
        status: models.SourceStatus,
        error_message: str | None = None,
        ocr_pages_done: int | None = None,
        ocr_pages_total: int | None = None,
    ) -> None:
        """Update indexing/OCR progress or failure state for a source."""
        with self._lock:
            conn = self._require_conn()
            existing = self.get_source(source_id)
            if existing is None:
                raise KeyError(f"Источник '{source_id}' не найден.")

            next_done = ocr_pages_done if ocr_pages_done is not None else existing.ocr_pages_done
            next_total = (
                ocr_pages_total if ocr_pages_total is not None else existing.ocr_pages_total
            )
            next_total_pages = (
                ocr_pages_total
                if (ocr_pages_total is not None and status == models.SourceStatus.INDEXED)
                else existing.total_pages
            )
            indexed_at = (
                datetime.now().isoformat()
                if status == models.SourceStatus.INDEXED
                else (existing.indexed_at.isoformat() if existing.indexed_at is not None else None)
            )
            with conn:
                conn.execute(
                    """
                    UPDATE sources
                    SET status = ?,
                        error_message = ?,
                        ocr_pages_done = ?,
                        ocr_pages_total = ?,
                        total_pages = ?,
                        indexed_at = ?
                    WHERE source_id = ?
                    """,
                    (
                        status.value,
                        error_message,
                        next_done,
                        next_total,
                        next_total_pages,
                        indexed_at,
                        source_id,
                    ),
                )

    def delete_source(self, source_id: str) -> None:
        """Cascade-delete a source, its canonical blocks, chunks, FTS entries, and vectors."""
        with self._lock:
            conn = self._require_conn()
            src = self.get_source(source_id)
            if src is None:
                return
            with conn:
                self._delete_source_chunks_and_vectors(conn, source_id, src.workspace_id)
                conn.execute("DELETE FROM canonical_blocks WHERE source_id = ?", (source_id,))
                conn.execute("DELETE FROM sources WHERE source_id = ?", (source_id,))

    def save_canonical_blocks(
        self,
        source_id: str,
        file_sha256: str,
        parser_version: str,
        ocr_version: str | None,
        blocks: Sequence[models.ExtractedBlock],
    ) -> None:
        """Persist extracted canonical blocks for reuse across embedding model switches."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                conn.execute("DELETE FROM canonical_blocks WHERE source_id = ?", (source_id,))
                conn.executemany(
                    """
                    INSERT INTO canonical_blocks (
                        source_id, file_sha256, parser_version, ocr_version, block_index,
                        text, page_number, sheet_name, section_title,
                        char_start, char_end, extraction_method, ocr_confidence,
                        table_header_prefix, bbox_json, media_path, visual_caption
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            source_id,
                            file_sha256,
                            parser_version,
                            ocr_version,
                            blk.block_index,
                            blk.text,
                            blk.span.page_number,
                            blk.span.sheet_name,
                            blk.span.section_title,
                            blk.span.char_start,
                            blk.span.char_end,
                            blk.span.extraction_method.value,
                            blk.span.ocr_confidence,
                            blk.table_header_prefix,
                            self._serialize_bbox(blk.span.bbox),
                            blk.span.media_path,
                            blk.span.visual_caption,
                        )
                        for blk in blocks
                    ],
                )

    def get_canonical_blocks(
        self,
        file_sha256: str,
        parser_version: str,
    ) -> list[models.ExtractedBlock]:
        """Load cached canonical blocks matching a file hash and parser version."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT * FROM canonical_blocks
                WHERE file_sha256 = ?
                  AND parser_version = ?
                  AND source_id = (
                      SELECT MIN(source_id)
                      FROM canonical_blocks
                      WHERE file_sha256 = ? AND parser_version = ?
                  )
                ORDER BY block_index ASC
                """,
                (file_sha256, parser_version, file_sha256, parser_version),
            ).fetchall()
            return [
                models.ExtractedBlock(
                    block_index=int(r["block_index"]),
                    text=str(r["text"]),
                    span=self._row_to_span(r),
                    table_header_prefix=r["table_header_prefix"],
                )
                for r in rows
            ]

    def save_chunks(
        self,
        source_id: str,
        workspace_id: str,
        chunks: Sequence[models.SourceChunk],
    ) -> list[models.SourceChunk]:
        """Replace chunks and FTS5 entries for a source atomically and return assigned IDs."""
        with self._lock:
            conn = self._require_conn()
            fts_table = self._validate_identifier(self._cfg.fts_table_name)
            saved: list[models.SourceChunk] = []

            with conn:
                self._delete_source_chunks_and_vectors(conn, source_id, workspace_id)
                for chunk in chunks:
                    cur = conn.execute(
                        """
                        INSERT INTO chunks (
                            source_id, workspace_id, chunk_index, text,
                            page_number, sheet_name, section_title,
                            char_start, char_end, extraction_method, ocr_confidence,
                            chunking_version, token_estimate, source_name, relative_path,
                            bbox_json, media_path, visual_caption
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            source_id,
                            workspace_id,
                            chunk.chunk_index,
                            chunk.text,
                            chunk.span.page_number,
                            chunk.span.sheet_name,
                            chunk.span.section_title,
                            chunk.span.char_start,
                            chunk.span.char_end,
                            chunk.span.extraction_method.value,
                            chunk.span.ocr_confidence,
                            chunk.chunking_version,
                            chunk.token_estimate,
                            chunk.source_name,
                            chunk.relative_path,
                            self._serialize_bbox(chunk.span.bbox),
                            chunk.span.media_path,
                            chunk.span.visual_caption,
                        ),
                    )
                    last_id = cur.lastrowid
                    if last_id is None:
                        raise RuntimeError("SQLite не вернул chunk_id для вставленного фрагмента.")
                    assigned_id = int(last_id)
                    stemmed_text = self._stem_text(chunk.text)
                    conn.execute(
                        f"INSERT INTO {fts_table} (rowid, stemmed_text) VALUES (?, ?)",
                        (assigned_id, stemmed_text),
                    )
                    saved.append(
                        models.SourceChunk(
                            chunk_id=assigned_id,
                            source_id=source_id,
                            workspace_id=workspace_id,
                            chunk_index=chunk.chunk_index,
                            text=chunk.text,
                            span=chunk.span,
                            chunking_version=chunk.chunking_version,
                            token_estimate=chunk.token_estimate,
                            source_name=chunk.source_name,
                            relative_path=chunk.relative_path,
                        )
                    )
            return saved

    def ensure_vector_index(
        self,
        workspace_id: str,
        embedding_model_id: str,
        chunking_version: str,
        dimension: int,
    ) -> models.VectorIndexInfo:
        """Get or create and activate the Layer-2 vector index table for this tuple."""
        if dimension <= 0:
            raise ValueError(f"Некорректная размерность вектора: {dimension}")

        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                """
                SELECT * FROM vector_indexes
                WHERE workspace_id = ? AND embedding_model_id = ? AND chunking_version = ?
                """,
                (workspace_id, embedding_model_id, chunking_version),
            ).fetchone()

            if row is not None:
                index_id = str(row["index_id"])
                table_name = self._validate_identifier(str(row["table_name"]))
                existing_dim = int(row["dimension"])
                with conn:
                    conn.execute(
                        "UPDATE vector_indexes SET is_active = 0 WHERE workspace_id = ?",
                        (workspace_id,),
                    )
                    if existing_dim != dimension:
                        conn.execute(f"DROP TABLE IF EXISTS {table_name}")
                        conn.execute(
                            self._sql.vec_ddl_template.format(
                                table_name=table_name,
                                dimension=dimension,
                                metric=self._cfg.sqlite_vec_distance_metric,
                            )
                        )
                        conn.execute(
                            "UPDATE vector_indexes SET dimension = ?, is_active = 1 "
                            "WHERE index_id = ?",
                            (dimension, index_id),
                        )
                    else:
                        conn.execute(
                            self._sql.vec_ddl_template.format(
                                table_name=table_name,
                                dimension=dimension,
                                metric=self._cfg.sqlite_vec_distance_metric,
                            )
                        )
                        conn.execute(
                            "UPDATE vector_indexes SET is_active = 1 WHERE index_id = ?",
                            (index_id,),
                        )
                updated_row = conn.execute(
                    "SELECT * FROM vector_indexes WHERE index_id = ?",
                    (index_id,),
                ).fetchone()
                assert updated_row is not None
                return self._row_to_vector_index(updated_row)

            raw_key = f"{workspace_id}:{embedding_model_id}:{chunking_version}".encode()
            index_id = hashlib.sha1(raw_key).hexdigest()[:12]
            table_name = self._validate_identifier(f"{self._cfg.vec_table_prefix}{index_id}")
            created_at = datetime.now()

            with conn:
                conn.execute(
                    "UPDATE vector_indexes SET is_active = 0 WHERE workspace_id = ?",
                    (workspace_id,),
                )
                conn.execute(
                    self._sql.vec_ddl_template.format(
                        table_name=table_name,
                        dimension=dimension,
                        metric=self._cfg.sqlite_vec_distance_metric,
                    )
                )
                conn.execute(
                    """
                    INSERT INTO vector_indexes (
                        index_id, workspace_id, embedding_model_id, chunking_version,
                        dimension, table_name, is_active, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        index_id,
                        workspace_id,
                        embedding_model_id,
                        chunking_version,
                        dimension,
                        table_name,
                        created_at.isoformat(),
                    ),
                )

            return models.VectorIndexInfo(
                index_id=index_id,
                workspace_id=workspace_id,
                embedding_model_id=embedding_model_id,
                chunking_version=chunking_version,
                dimension=dimension,
                table_name=table_name,
                is_active=True,
                created_at=created_at,
            )

    def upsert_chunk_vectors(
        self,
        index_id: str,
        chunk_vectors: Sequence[tuple[int, Sequence[float]]],
    ) -> None:
        """Insert or update dense vectors in the specified vec0 virtual table."""
        if not chunk_vectors:
            return
        with self._lock:
            conn = self._require_conn()
            vec_info = self._get_vector_index(conn, index_id)
            table_name = self._validate_identifier(vec_info.table_name)
            with conn:
                for chunk_id, vector in chunk_vectors:
                    if len(vector) != vec_info.dimension:
                        raise ValueError(
                            f"Ожидалась размерность вектора {vec_info.dimension}, "
                            f"получено {len(vector)} для chunk_id={chunk_id}."
                        )
                    blob = sqlite_vec.serialize_float32([float(x) for x in vector])
                    conn.execute(f"DELETE FROM {table_name} WHERE chunk_id = ?", (chunk_id,))
                    conn.execute(
                        f"INSERT INTO {table_name} (chunk_id, embedding) VALUES (?, ?)",
                        (chunk_id, blob),
                    )

    def get_chunks_missing_vectors(
        self,
        workspace_id: str,
        index_id: str,
    ) -> list[models.SourceChunk]:
        """Return chunks from INDEXED sources that do not yet have vectors in index_id."""
        with self._lock:
            conn = self._require_conn()
            vec_info = self._get_vector_index(conn, index_id)
            table_name = self._validate_identifier(vec_info.table_name)
            rows = conn.execute(
                f"""
                SELECT c.*
                FROM chunks c
                JOIN sources s ON s.source_id = c.source_id
                WHERE c.workspace_id = ?
                  AND s.status = ?
                  AND c.chunk_id NOT IN (SELECT chunk_id FROM {table_name})
                ORDER BY c.chunk_id ASC
                """,
                (workspace_id, models.SourceStatus.INDEXED.value),
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def list_vector_indexes(self, workspace_id: str) -> list[models.VectorIndexInfo]:
        """Return all Layer-2 vector indexes registered for the workspace."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM vector_indexes WHERE workspace_id = ? ORDER BY created_at DESC",
                (workspace_id,),
            ).fetchall()
            return [self._row_to_vector_index(r) for r in rows]

    def prune_inactive_vector_indexes(self, workspace_id: str) -> int:
        """Drop inactive vec_chunks_* tables, remove metadata rows, and run VACUUM."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT index_id, table_name FROM vector_indexes "
                "WHERE workspace_id = ? AND is_active = 0",
                (workspace_id,),
            ).fetchall()
            if not rows:
                return 0

            with conn:
                for row in rows:
                    table_name = self._validate_identifier(str(row["table_name"]))
                    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
                    conn.execute(
                        "DELETE FROM vector_indexes WHERE index_id = ?",
                        (str(row["index_id"]),),
                    )
            conn.execute("VACUUM")
            return len(rows)

    def clear_workspace_index(self, workspace_id: str) -> int:
        """Drop all vector tables, FTS, chunks, and canonical cache for a workspace."""
        with self._lock:
            conn = self._require_conn()
            fts_table = self._validate_identifier(self._cfg.fts_table_name)
            vec_rows = conn.execute(
                "SELECT index_id, table_name FROM vector_indexes WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
            chunk_rows = conn.execute(
                "SELECT chunk_id FROM chunks WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
            chunk_ids = [int(r["chunk_id"]) for r in chunk_rows]

            with conn:
                if chunk_ids:
                    placeholders = ",".join("?" for _ in chunk_ids)
                    conn.execute(
                        f"DELETE FROM {fts_table} WHERE rowid IN ({placeholders})",
                        chunk_ids,
                    )
                for row in vec_rows:
                    table_name = self._validate_identifier(str(row["table_name"]))
                    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
                conn.execute("DELETE FROM vector_indexes WHERE workspace_id = ?", (workspace_id,))
                conn.execute("DELETE FROM chunks WHERE workspace_id = ?", (workspace_id,))
                conn.execute(
                    "DELETE FROM canonical_blocks WHERE source_id IN "
                    "(SELECT source_id FROM sources WHERE workspace_id = ?)",
                    (workspace_id,),
                )
                conn.execute(
                    """
                    UPDATE sources
                    SET status = ?,
                        error_message = NULL,
                        ocr_pages_done = 0,
                        ocr_pages_total = 0,
                        indexed_at = NULL
                    WHERE workspace_id = ?
                    """,
                    (models.SourceStatus.NEW.value, workspace_id),
                )
            conn.execute("VACUUM")
            return len(vec_rows)

    def delete_workspace(self, workspace_id: str) -> None:
        """Delete a workspace and all its indexed data without removing files on disk."""
        with self._lock:
            conn = self._require_conn()
            fts_table = self._validate_identifier(self._cfg.fts_table_name)
            vec_rows = conn.execute(
                "SELECT table_name FROM vector_indexes WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
            chunk_rows = conn.execute(
                "SELECT chunk_id FROM chunks WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
            chunk_ids = [int(r["chunk_id"]) for r in chunk_rows]

            with conn:
                if chunk_ids:
                    placeholders = ",".join("?" for _ in chunk_ids)
                    conn.execute(
                        f"DELETE FROM {fts_table} WHERE rowid IN ({placeholders})",
                        chunk_ids,
                    )
                for row in vec_rows:
                    table_name = self._validate_identifier(str(row["table_name"]))
                    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
                conn.execute("DELETE FROM vector_indexes WHERE workspace_id = ?", (workspace_id,))
                conn.execute("DELETE FROM chunks WHERE workspace_id = ?", (workspace_id,))
                conn.execute(
                    "DELETE FROM canonical_blocks WHERE source_id IN "
                    "(SELECT source_id FROM sources WHERE workspace_id = ?)",
                    (workspace_id,),
                )
                conn.execute("DELETE FROM sources WHERE workspace_id = ?", (workspace_id,))
                conn.execute("DELETE FROM workspaces WHERE workspace_id = ?", (workspace_id,))
            conn.execute("VACUUM")

    def get_chunk_by_id(self, chunk_id: int) -> models.SourceChunk | None:
        """Fetch a single chunk with its evidence span and source metadata."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            return self._row_to_chunk(row) if row is not None else None

    def hybrid_search(
        self,
        workspace_id: str,
        index_id: str,
        query: str,
        query_vec: Sequence[float],
        active_source_ids: Sequence[str],
        top_k: int,
        top_k_dense: int = 20,
        top_k_bm25: int = 20,
        rrf_k: int = 60,
    ) -> list[models.RetrievalCandidate]:
        """Run pre-filtered dense + FTS5 BM25 search fused with RRF."""
        if not active_source_ids or top_k <= 0:
            return []

        with self._lock:
            conn = self._require_conn()
            vec_info = self._get_vector_index(conn, index_id)
            table_name = self._validate_identifier(vec_info.table_name)
            fts_table = self._validate_identifier(self._cfg.fts_table_name)

            source_ids = list(dict.fromkeys(active_source_ids))
            placeholders = ",".join("?" for _ in source_ids)

            eligible_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM chunks c
                JOIN sources s ON s.source_id = c.source_id
                WHERE c.workspace_id = ?
                  AND s.enabled = 1
                  AND s.status = ?
                  AND c.source_id IN ({placeholders})
                """,
                [workspace_id, models.SourceStatus.INDEXED.value, *source_ids],
            ).fetchone()
            eligible_count = int(eligible_row["cnt"]) if eligible_row is not None else 0
            if eligible_count == 0:
                return []

            dense_limit = min(max(1, top_k_dense), eligible_count)
            query_blob = sqlite_vec.serialize_float32([float(x) for x in query_vec])

            # Pre-filter active INDEXED sources before KNN k-limit
            dense_rows = conn.execute(
                f"""
                SELECT chunk_id, distance
                FROM {table_name}
                WHERE embedding MATCH ?
                  AND k = ?
                  AND chunk_id IN (
                      SELECT c.chunk_id
                      FROM chunks c
                      JOIN sources s ON s.source_id = c.source_id
                      WHERE c.workspace_id = ?
                        AND s.enabled = 1
                        AND s.status = ?
                        AND c.source_id IN ({placeholders})
                  )
                """,
                [
                    query_blob,
                    dense_limit,
                    workspace_id,
                    models.SourceStatus.INDEXED.value,
                    *source_ids,
                ],
            ).fetchall()

            dense_scores: dict[int, float] = {}
            dense_ranks: dict[int, int] = {}
            for rank, row in enumerate(dense_rows, start=1):
                cid = int(row["chunk_id"])
                sim = 1.0 - float(row["distance"])
                dense_scores[cid] = max(-1.0, min(1.0, sim))
                dense_ranks[cid] = rank

            bm25_scores: dict[int, float] = {}
            bm25_ranks: dict[int, int] = {}
            fts_query = self._build_fts_query(query)
            if fts_query:
                bm25_rows = conn.execute(
                    f"""
                    SELECT c.chunk_id, bm25({fts_table}) AS raw_bm25
                    FROM {fts_table}
                    JOIN chunks c ON c.chunk_id = {fts_table}.rowid
                    JOIN sources s ON s.source_id = c.source_id
                    WHERE {fts_table} MATCH ?
                      AND c.workspace_id = ?
                      AND s.enabled = 1
                      AND s.status = ?
                      AND c.source_id IN ({placeholders})
                    ORDER BY raw_bm25 ASC
                    LIMIT ?
                    """,
                    [
                        fts_query,
                        workspace_id,
                        models.SourceStatus.INDEXED.value,
                        *source_ids,
                        max(1, top_k_bm25),
                    ],
                ).fetchall()
                for rank, row in enumerate(bm25_rows, start=1):
                    cid = int(row["chunk_id"])
                    # SQLite bm25() returns negative scores where more negative = better match
                    bm25_scores[cid] = max(0.0, -float(row["raw_bm25"]))
                    bm25_ranks[cid] = rank

            all_chunk_ids = set(dense_ranks) | set(bm25_ranks)
            if not all_chunk_ids:
                return []

            scored: list[tuple[int, float, float, float]] = []
            for cid in all_chunk_ids:
                r_dense = dense_ranks.get(cid)
                r_bm25 = bm25_ranks.get(cid)
                rrf = (1.0 / (rrf_k + r_dense) if r_dense is not None else 0.0) + (
                    1.0 / (rrf_k + r_bm25) if r_bm25 is not None else 0.0
                )
                scored.append(
                    (
                        cid,
                        rrf,
                        dense_scores.get(cid, 0.0),
                        bm25_scores.get(cid, 0.0),
                    )
                )

            scored.sort(key=lambda item: (-item[1], -item[2], -item[3], item[0]))
            top_scored = scored[:top_k]

            chunk_map = self._fetch_chunks_by_ids(conn, [item[0] for item in top_scored])
            candidates: list[models.RetrievalCandidate] = []
            for cid, rrf, d_score, b_score in top_scored:
                chunk_obj = chunk_map.get(cid)
                if chunk_obj is None:
                    continue
                candidates.append(
                    models.RetrievalCandidate(
                        chunk=chunk_obj,
                        dense_score=d_score,
                        bm25_score=b_score,
                        rrf_score=rrf,
                        rank_dense=dense_ranks.get(cid),
                        rank_bm25=bm25_ranks.get(cid),
                    )
                )
            return candidates

    def get_coverage_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        """Compute current indexing coverage and source counts for UI/CLI inspection."""
        with self._lock:
            conn = self._require_conn()
            ws = self.get_workspace(workspace_id)
            sources = self.list_sources(workspace_id)
            enabled = [s for s in sources if s.enabled]
            indexed_enabled = sum(1 for s in enabled if s.status == models.SourceStatus.INDEXED)
            pending_statuses = {
                models.SourceStatus.NEW,
                models.SourceStatus.INDEXING_TEXT,
                models.SourceStatus.OCR_QUEUED,
                models.SourceStatus.OCR_RUNNING,
            }
            pending_enabled = sum(1 for s in enabled if s.status in pending_statuses)
            stale_enabled = sum(1 for s in enabled if s.status == models.SourceStatus.STALE)
            failed_enabled = sum(1 for s in enabled if s.status == models.SourceStatus.FAILED)

            cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
            total_chunks = int(cnt_row["cnt"]) if cnt_row is not None else 0

            active_vec = conn.execute(
                "SELECT index_id, embedding_model_id FROM vector_indexes "
                "WHERE workspace_id = ? AND is_active = 1 LIMIT 1",
                (workspace_id,),
            ).fetchone()
            active_vec_id = str(active_vec["index_id"]) if active_vec is not None else None
            active_emb_id = (
                ws.active_embedding_model_id
                if ws is not None and ws.active_embedding_model_id is not None
                else (str(active_vec["embedding_model_id"]) if active_vec is not None else None)
            )

            return models.DatabaseCoverageSummary(
                workspace_id=workspace_id,
                total_sources=len(sources),
                enabled_sources=len(enabled),
                indexed_enabled_sources=indexed_enabled,
                pending_enabled_sources=pending_enabled,
                stale_enabled_sources=stale_enabled,
                failed_enabled_sources=failed_enabled,
                total_chunks=total_chunks,
                active_embedding_model_id=active_emb_id,
                active_vector_index_id=active_vec_id,
                chat_unlocked=indexed_enabled > 0,
                is_complete=len(enabled) > 0 and indexed_enabled == len(enabled),
                sources=tuple(sources),
            )

    def build_fts_query_preview(self, query: str) -> str:
        """Return the exact stemmed FTS5 MATCH expression built for a user query."""
        return self._build_fts_query(query)

    # ------------------------------------------------------------------
    # Chat sessions & persisted history
    # ------------------------------------------------------------------

    def create_chat(
        self,
        workspace_id: str,
        title: str,
        chat_id: str | None = None,
    ) -> models.ChatSession:
        """Create and persist a new chat thread for a workspace."""
        now = datetime.now()
        cid = chat_id or f"chat_{uuid.uuid4().hex[:12]}"
        clean_title = title.strip() or "Новый чат"
        with self._lock:
            conn = self._require_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO chat_sessions (chat_id, workspace_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cid, workspace_id, clean_title, now.isoformat(), now.isoformat()),
                )
        return models.ChatSession(
            chat_id=cid,
            workspace_id=workspace_id,
            title=clean_title,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def get_chat(self, chat_id: str) -> models.ChatSession | None:
        """Fetch a single chat session with workspace metadata."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                """
                SELECT c.*,
                       w.name AS workspace_name,
                       w.mode AS workspace_mode,
                       w.root_path AS workspace_root_path,
                       (SELECT COUNT(*) FROM chat_messages m WHERE m.chat_id = c.chat_id)
                           AS message_count
                FROM chat_sessions c
                LEFT JOIN workspaces w ON w.workspace_id = c.workspace_id
                WHERE c.chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
            return self._row_to_chat_session(row) if row is not None else None

    def list_chats(self, workspace_id: str | None = None) -> list[models.ChatSession]:
        """List persisted chat sessions (for one workspace or across all workspaces)."""
        with self._lock:
            conn = self._require_conn()
            if workspace_id is None:
                rows = conn.execute(
                    """
                    SELECT c.*,
                           w.name AS workspace_name,
                           w.mode AS workspace_mode,
                           w.root_path AS workspace_root_path,
                           (SELECT COUNT(*) FROM chat_messages m WHERE m.chat_id = c.chat_id)
                               AS message_count
                    FROM chat_sessions c
                    LEFT JOIN workspaces w ON w.workspace_id = c.workspace_id
                    ORDER BY c.updated_at DESC
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*,
                           w.name AS workspace_name,
                           w.mode AS workspace_mode,
                           w.root_path AS workspace_root_path,
                           (SELECT COUNT(*) FROM chat_messages m WHERE m.chat_id = c.chat_id)
                               AS message_count
                    FROM chat_sessions c
                    LEFT JOIN workspaces w ON w.workspace_id = c.workspace_id
                    WHERE c.workspace_id = ?
                    ORDER BY c.updated_at DESC
                    """,
                    (workspace_id,),
                ).fetchall()
            return [self._row_to_chat_session(r) for r in rows]

    def update_chat_title(self, chat_id: str, title: str) -> None:
        """Rename a persisted chat session."""
        clean_title = title.strip() or "Новый чат"
        with self._lock:
            conn = self._require_conn()
            with conn:
                cur = conn.execute(
                    "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE chat_id = ?",
                    (clean_title, datetime.now().isoformat(), chat_id),
                )
                if cur.rowcount == 0:
                    raise KeyError(f"Чат '{chat_id}' не найден.")

    def delete_chat(self, chat_id: str) -> None:
        """Delete a chat session and cascade-delete all its messages."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                cur = conn.execute("DELETE FROM chat_sessions WHERE chat_id = ?", (chat_id,))
                if cur.rowcount == 0:
                    raise KeyError(f"Чат '{chat_id}' не найден.")

    def append_chat_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        status_stage: str = "",
        status_label: str = "",
        citations_json: str = "[]",
        retrieval_debug_json: str | None = None,
        coverage_json: str | None = None,
        trace_id: str | None = None,
        reasoning_text: str = "",
    ) -> models.StoredChatMessage:
        """Append a message to a chat session and bump its updated_at timestamp."""
        now = datetime.now()
        with self._lock:
            conn = self._require_conn()
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO chat_messages (
                        chat_id, role, content, status_stage, status_label,
                        citations_json, retrieval_debug_json, coverage_json,
                        trace_id, reasoning_text, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chat_id,
                        role,
                        content,
                        status_stage,
                        status_label,
                        citations_json,
                        retrieval_debug_json,
                        coverage_json,
                        trace_id,
                        reasoning_text,
                        now.isoformat(),
                    ),
                )
                msg_id = int(cur.lastrowid or 0)
                conn.execute(
                    "UPDATE chat_sessions SET updated_at = ? WHERE chat_id = ?",
                    (now.isoformat(), chat_id),
                )
        return models.StoredChatMessage(
            message_id=msg_id,
            chat_id=chat_id,
            role=role,
            content=content,
            created_at=now,
            status_stage=status_stage,
            status_label=status_label,
            citations_json=citations_json,
            retrieval_debug_json=retrieval_debug_json,
            coverage_json=coverage_json,
            trace_id=trace_id,
            reasoning_text=reasoning_text,
        )

    def list_chat_messages(self, chat_id: str) -> list[models.StoredChatMessage]:
        """Return all persisted messages of a chat session in chronological order."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE chat_id = ? ORDER BY message_id ASC",
                (chat_id,),
            ).fetchall()
            return [self._row_to_chat_message(r) for r in rows]

    def get_app_setting(self, key: str) -> str | None:
        """Return a stored application setting string value by key, or None if missing."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?",
                (key,),
            ).fetchone()
            return str(row["value"]) if row is not None else None

    def set_app_setting(self, key: str, value: str) -> None:
        """Persist or update an application setting key-value pair."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO app_settings(key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (key, value),
                )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError(self._sql.not_initialized_msg)
        return self._conn

    @staticmethod
    def _validate_identifier(identifier: str) -> str:
        if not _SAFE_IDENT_RE.match(identifier):
            raise ValueError(f"Небезопасный SQL-идентификатор: '{identifier}'")
        return identifier

    def _ensure_visual_columns(self, conn: sqlite3.Connection) -> None:
        """Apply idempotent ALTER TABLE migrations for visual EvidenceSpan columns."""
        for raw_table in self._sql.visual_span_tables:
            table_name = self._validate_identifier(raw_table)
            pragma_sql = self._sql.table_info_sql_template.format(table_name=table_name)
            existing_cols = {str(row["name"]) for row in conn.execute(pragma_sql).fetchall()}
            for raw_col, raw_type in self._sql.visual_span_columns:
                col_name = self._validate_identifier(raw_col)
                col_type = self._validate_identifier(raw_type)
                if col_name not in existing_cols:
                    alter_sql = self._sql.add_column_sql_template.format(
                        table_name=table_name,
                        column_name=col_name,
                        column_type=col_type,
                    )
                    conn.execute(alter_sql)

    @staticmethod
    def _serialize_bbox(bbox: tuple[float, float, float, float] | None) -> str | None:
        if bbox is None:
            return None
        return json.dumps([float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])])

    @staticmethod
    def _deserialize_bbox(raw: object) -> tuple[float, float, float, float] | None:
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, list) or len(parsed) != 4:
            return None
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in parsed):
            return None
        return (float(parsed[0]), float(parsed[1]), float(parsed[2]), float(parsed[3]))

    def _delete_source_chunks_and_vectors(
        self,
        conn: sqlite3.Connection,
        source_id: str,
        workspace_id: str,
    ) -> None:
        chunk_rows = conn.execute(
            "SELECT chunk_id FROM chunks WHERE source_id = ?",
            (source_id,),
        ).fetchall()
        chunk_ids = [int(r["chunk_id"]) for r in chunk_rows]
        if not chunk_ids:
            return

        fts_table = self._validate_identifier(self._cfg.fts_table_name)
        placeholders = ",".join("?" for _ in chunk_ids)
        conn.execute(f"DELETE FROM {fts_table} WHERE rowid IN ({placeholders})", chunk_ids)

        vec_tables = conn.execute(
            "SELECT table_name FROM vector_indexes WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchall()
        for row in vec_tables:
            table_name = self._validate_identifier(str(row["table_name"]))
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(
                    f"DELETE FROM {table_name} WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                )

        conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))

    def _get_vector_index(
        self,
        conn: sqlite3.Connection,
        index_id: str,
    ) -> models.VectorIndexInfo:
        row = conn.execute(
            "SELECT * FROM vector_indexes WHERE index_id = ?",
            (index_id,),
        ).fetchone()
        if row is None:
            raise KeyError(self._sql.unknown_index_msg.format(index_id=index_id))
        return self._row_to_vector_index(row)

    def _fetch_chunks_by_ids(
        self,
        conn: sqlite3.Connection,
        chunk_ids: Sequence[int],
    ) -> dict[int, models.SourceChunk]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
            list(chunk_ids),
        ).fetchall()
        result: dict[int, models.SourceChunk] = {}
        for row in rows:
            chunk = self._row_to_chunk(row)
            if chunk.chunk_id is not None:
                result[chunk.chunk_id] = chunk
        return result

    def _stem_text(self, text: str) -> str:
        tokens = _WORD_TOKEN_RE.findall(text.lower())
        stemmed: list[str] = []
        for token in tokens:
            if _CYRILLIC_CHAR_RE.search(token):
                stemmed.append(str(self._ru_stemmer.stemWord(token)))
            else:
                stemmed.append(str(self._en_stemmer.stemWord(token)))
        return " ".join(stemmed)

    def _build_fts_query(self, query: str) -> str:
        tokens = _WORD_TOKEN_RE.findall(query.lower())
        if not tokens:
            return ""
        stemmed_unique: list[str] = []
        for token in tokens:
            stem = (
                str(self._ru_stemmer.stemWord(token))
                if _CYRILLIC_CHAR_RE.search(token)
                else str(self._en_stemmer.stemWord(token))
            )
            if stem and stem not in stemmed_unique:
                stemmed_unique.append(stem)
        return " OR ".join(f'"{tok}"' for tok in stemmed_unique)

    @staticmethod
    def _row_to_workspace(row: sqlite3.Row) -> models.Workspace:
        return models.Workspace(
            workspace_id=str(row["workspace_id"]),
            name=str(row["name"]),
            mode=models.WorkspaceMode(str(row["mode"])),
            root_path=Path(str(row["root_path"])),
            db_path=Path(str(row["db_path"])),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            active_embedding_model_id=row["active_embedding_model_id"],
            active_llm_model_id=row["active_llm_model_id"],
        )

    @staticmethod
    def _row_to_source(row: sqlite3.Row) -> models.SourceDocument:
        row_keys = set(row.keys())
        return models.SourceDocument(
            source_id=str(row["source_id"]),
            workspace_id=str(row["workspace_id"]),
            file_path=Path(str(row["file_path"])),
            relative_path=str(row["relative_path"]),
            file_name=str(row["file_name"]),
            extension=str(row["extension"]),
            size_bytes=int(row["size_bytes"]),
            mtime_ns=int(row["mtime_ns"]),
            file_sha256=str(row["file_sha256"]),
            enabled=bool(row["enabled"]),
            status=models.SourceStatus(str(row["status"])),
            error_message=row["error_message"],
            total_pages=int(row["total_pages"]),
            ocr_pages_done=int(row["ocr_pages_done"]),
            ocr_pages_total=int(row["ocr_pages_total"]),
            indexed_at=(
                datetime.fromisoformat(str(row["indexed_at"]))
                if row["indexed_at"] is not None
                else None
            ),
            chunk_count=int(row["chunk_count"]) if "chunk_count" in row_keys else 0,
        )

    @classmethod
    def _row_to_span(cls, row: sqlite3.Row) -> models.EvidenceSpan:
        row_keys = set(row.keys())
        bbox = cls._deserialize_bbox(row["bbox_json"]) if "bbox_json" in row_keys else None
        media_path = row["media_path"] if "media_path" in row_keys else None
        visual_caption = row["visual_caption"] if "visual_caption" in row_keys else None
        return models.EvidenceSpan(
            page_number=row["page_number"],
            sheet_name=row["sheet_name"],
            section_title=row["section_title"],
            char_start=int(row["char_start"]),
            char_end=int(row["char_end"]),
            extraction_method=models.ExtractionMethod(str(row["extraction_method"])),
            ocr_confidence=row["ocr_confidence"],
            bbox=bbox,
            media_path=str(media_path) if media_path is not None else None,
            visual_caption=str(visual_caption) if visual_caption is not None else None,
        )

    @classmethod
    def _row_to_chunk(cls, row: sqlite3.Row) -> models.SourceChunk:
        return models.SourceChunk(
            chunk_id=int(row["chunk_id"]),
            source_id=str(row["source_id"]),
            workspace_id=str(row["workspace_id"]),
            chunk_index=int(row["chunk_index"]),
            text=str(row["text"]),
            span=cls._row_to_span(row),
            chunking_version=str(row["chunking_version"]),
            token_estimate=int(row["token_estimate"]),
            source_name=str(row["source_name"]),
            relative_path=str(row["relative_path"]),
        )

    @staticmethod
    def _row_to_vector_index(row: sqlite3.Row) -> models.VectorIndexInfo:
        return models.VectorIndexInfo(
            index_id=str(row["index_id"]),
            workspace_id=str(row["workspace_id"]),
            embedding_model_id=str(row["embedding_model_id"]),
            chunking_version=str(row["chunking_version"]),
            dimension=int(row["dimension"]),
            table_name=str(row["table_name"]),
            is_active=bool(row["is_active"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
        )

    @staticmethod
    def _row_to_chat_session(row: sqlite3.Row) -> models.ChatSession:
        row_keys = set(row.keys())
        return models.ChatSession(
            chat_id=str(row["chat_id"]),
            workspace_id=str(row["workspace_id"]),
            title=str(row["title"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
            message_count=int(row["message_count"]) if "message_count" in row_keys else 0,
            workspace_name=str(row["workspace_name"] or "") if "workspace_name" in row_keys else "",
            workspace_mode=(
                str(row["workspace_mode"] or "GLOBAL") if "workspace_mode" in row_keys else "GLOBAL"
            ),
            workspace_root_path=(
                str(row["workspace_root_path"] or "") if "workspace_root_path" in row_keys else ""
            ),
        )

    @staticmethod
    def _row_to_chat_message(row: sqlite3.Row) -> models.StoredChatMessage:
        row_keys = set(row.keys())
        return models.StoredChatMessage(
            message_id=int(row["message_id"]),
            chat_id=str(row["chat_id"]),
            role=str(row["role"]),
            content=str(row["content"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            status_stage=str(row["status_stage"] or ""),
            status_label=str(row["status_label"] or ""),
            citations_json=str(row["citations_json"] or "[]"),
            retrieval_debug_json=row["retrieval_debug_json"],
            coverage_json=row["coverage_json"],
            trace_id=row["trace_id"],
            reasoning_text=(
                str(row["reasoning_text"] or "") if "reasoning_text" in row_keys else ""
            ),
        )
