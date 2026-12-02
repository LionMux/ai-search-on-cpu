"""Typed SQL DDL and message configuration for the SQLite + FTS5 + sqlite-vec adapter."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StorageSQLConfig:
    """DDL statements and validation messages for SQLiteKnowledgeStore."""

    layer1_ddl: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS workspaces (
            workspace_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            mode TEXT NOT NULL,
            root_path TEXT NOT NULL,
            db_path TEXT NOT NULL,
            created_at TEXT NOT NULL,
            active_embedding_model_id TEXT,
            active_llm_model_id TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS sources (
            source_id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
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
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_sources_workspace
        ON sources(workspace_id, status, enabled)
        """,
        """
        CREATE TABLE IF NOT EXISTS canonical_blocks (
            block_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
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
            table_header_prefix TEXT,
            bbox_json TEXT,
            media_path TEXT,
            visual_caption TEXT
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_canonical_blocks_cache
        ON canonical_blocks(file_sha256, parser_version, block_index)
        """,
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
            workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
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
            relative_path TEXT NOT NULL DEFAULT '',
            bbox_json TEXT,
            media_path TEXT,
            visual_caption TEXT
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_ws_source
        ON chunks(workspace_id, source_id, chunk_index)
        """,
        """
        CREATE TABLE IF NOT EXISTS vector_indexes (
            index_id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
            embedding_model_id TEXT NOT NULL,
            chunking_version TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            table_name TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            UNIQUE(workspace_id, embedding_model_id, chunking_version)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            chat_id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_chat_sessions_ws
        ON chat_sessions(workspace_id, updated_at DESC)
        """,
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL REFERENCES chat_sessions(chat_id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            status_stage TEXT NOT NULL DEFAULT '',
            status_label TEXT NOT NULL DEFAULT '',
            citations_json TEXT NOT NULL DEFAULT '[]',
            retrieval_debug_json TEXT,
            coverage_json TEXT,
            trace_id TEXT,
            reasoning_text TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_chat_messages_chat
        ON chat_messages(chat_id, message_id ASC)
        """,
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
    )
    fts_ddl_template: str = (
        "CREATE VIRTUAL TABLE IF NOT EXISTS {fts_table} "
        "USING fts5(stemmed_text, tokenize='unicode61')"
    )
    vec_ddl_template: str = (
        "CREATE VIRTUAL TABLE IF NOT EXISTS {table_name} "
        "USING vec0(chunk_id INTEGER PRIMARY KEY, embedding float[{dimension}] "
        "distance_metric={metric})"
    )
    visual_span_tables: tuple[str, ...] = ("canonical_blocks", "chunks")
    visual_span_columns: tuple[tuple[str, str], ...] = (
        ("bbox_json", "TEXT"),
        ("media_path", "TEXT"),
        ("visual_caption", "TEXT"),
    )
    table_info_sql_template: str = "PRAGMA table_info({table_name})"
    add_column_sql_template: str = "ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"
    not_initialized_msg: str = "SQLiteKnowledgeStore не инициализирован. Вызовите initialize()."
    vec_load_failed_msg: str = "Не удалось загрузить расширение sqlite-vec: {error}"
    unknown_index_msg: str = "Векторный индекс '{index_id}' не найден в реестре."


DEFAULT_STORAGE_SQL_CONFIG = StorageSQLConfig()
