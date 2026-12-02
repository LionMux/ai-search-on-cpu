"""Hexagonal port contracts implemented by infrastructure adapters and application lifecycle."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from aisearch.domain import models

PageProgressCb = Callable[[int, int], None]
DownloadProgressCb = Callable[[models.DownloadProgress], None]
IndexingProgressCb = Callable[[models.IndexingProgressEvent], None]


@runtime_checkable
class LLMProvider(Protocol):
    """Port for local CPU LLM inference backed by an external process such as llama-server.exe."""

    def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
        """Start the underlying inference server with the specified model and runtime settings."""
        ...

    def stop(self) -> None:
        """Synchronously stop the inference server and release all OS memory."""
        ...

    def is_running(self) -> bool:
        """Return True if the server process is alive and healthy."""
        ...

    def active_model_id(self) -> str | None:
        """Return the model_id currently loaded by this provider, if any."""
        ...

    def stream_generate(
        self,
        messages: Sequence[models.ChatMessage],
        gen_cfg: models.GenerationConfig,
        cancel: models.CancelToken,
    ) -> Iterator[models.TokenDelta]:
        """Stream completion tokens synchronously with cooperative cancellation."""
        ...


@runtime_checkable
class RuntimeConfigAwareLLMProvider(Protocol):
    """Optional extension for LLM providers that expose their active runtime configuration."""

    def active_runtime_config(self) -> models.LLMRuntimeConfig | None:
        """Return the LLMRuntimeConfig active on the running LLM instance, if any."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Port for local text embedding models with explicit prefix and abstention calibration."""

    @property
    def profile(self) -> models.EmbeddingProfile:
        """Return the active embedding profile including prefixes and thresholds."""
        ...

    def start(self) -> None:
        """Prepare the embedding runtime for inference."""
        ...

    def stop(self) -> None:
        """Release the embedding runtime and reclaim memory."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Encode a single user query with query_prefix and L2 normalization."""
        ...

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        """Encode a sequence of document passages with passage_prefix and L2 normalization."""
        ...

    def supports_vision(self) -> bool:
        """Return True if this embedder can encode image crops alongside text."""
        ...

    def embed_multimodal(
        self,
        items: Sequence[models.MultimodalEmbedInput],
        batch_size: int = 8,
    ) -> list[list[float]]:
        """Encode text+image pairs into the unified embedding space with L2 normalization."""
        ...


@runtime_checkable
class OCRProvider(Protocol):
    """Port for CPU-only Cyrillic/English OCR engines."""

    def recognize(self, image_bytes: bytes) -> models.OCRPageResult:
        """Run OCR on PNG/JPEG bytes and return extracted text with mean confidence."""
        ...

    def version(self) -> str:
        """Return a stable version identifier used in canonical block cache keys."""
        ...


@runtime_checkable
class DocumentParser(Protocol):
    """Port for extracting canonical blocks from a supported file format."""

    def supported_extensions(self) -> frozenset[str]:
        """Return lowercase file extensions (including leading dot) handled by this parser."""
        ...

    def parse(
        self,
        path: Path,
        ocr: OCRProvider | None,
        on_page: PageProgressCb | None,
        cancel: models.CancelToken,
    ) -> models.ParsedDocument:
        """Extract canonical text blocks from the given file path."""
        ...


@runtime_checkable
class KnowledgeStore(Protocol):
    """Port for two-layer workspace storage (canonical text + versioned vector indexes)."""

    def initialize(self) -> None:
        """Open connection, load SQLite extensions (sqlite-vec), and apply schema migrations."""
        ...

    def close(self) -> None:
        """Close the database connection cleanly."""
        ...

    def upsert_workspace(self, workspace: models.Workspace) -> None:
        """Insert or update workspace metadata."""
        ...

    def get_workspace(self, workspace_id: str) -> models.Workspace | None:
        """Fetch a workspace by its identifier."""
        ...

    def list_workspaces(self) -> list[models.Workspace]:
        """Return all registered workspaces."""
        ...

    def upsert_source(self, source: models.SourceDocument) -> None:
        """Insert or update a source document record."""
        ...

    def get_source(self, source_id: str) -> models.SourceDocument | None:
        """Fetch a single source document record."""
        ...

    def list_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        """List all tracked sources in a workspace."""
        ...

    def set_source_enabled(self, source_id: str, enabled: bool) -> None:
        """Toggle whether a source is included in hybrid search queries."""
        ...

    def update_source_status(
        self,
        source_id: str,
        status: models.SourceStatus,
        error_message: str | None = None,
        ocr_pages_done: int | None = None,
        ocr_pages_total: int | None = None,
    ) -> None:
        """Update indexing/OCR progress or failure state for a source."""
        ...

    def delete_source(self, source_id: str) -> None:
        """Cascade-delete a source, its canonical blocks, chunks, FTS entries, and vectors."""
        ...

    def save_canonical_blocks(
        self,
        source_id: str,
        file_sha256: str,
        parser_version: str,
        ocr_version: str | None,
        blocks: Sequence[models.ExtractedBlock],
    ) -> None:
        """Persist extracted canonical blocks for reuse across embedding model switches."""
        ...

    def get_canonical_blocks(
        self,
        file_sha256: str,
        parser_version: str,
    ) -> list[models.ExtractedBlock]:
        """Load cached canonical blocks matching a file hash and parser version."""
        ...

    def save_chunks(
        self,
        source_id: str,
        workspace_id: str,
        chunks: Sequence[models.SourceChunk],
    ) -> list[models.SourceChunk]:
        """Replace chunks and FTS5 entries for a source atomically and return assigned IDs."""
        ...

    def ensure_vector_index(
        self,
        workspace_id: str,
        embedding_model_id: str,
        chunking_version: str,
        dimension: int,
    ) -> models.VectorIndexInfo:
        """Get or create and activate the Layer-2 vector index table for this tuple."""
        ...

    def upsert_chunk_vectors(
        self,
        index_id: str,
        chunk_vectors: Sequence[tuple[int, Sequence[float]]],
    ) -> None:
        """Insert or update dense vectors in the specified vec0 virtual table."""
        ...

    def get_chunks_missing_vectors(
        self,
        workspace_id: str,
        index_id: str,
    ) -> list[models.SourceChunk]:
        """Return chunks from INDEXED sources that do not yet have vectors in index_id."""
        ...

    def list_vector_indexes(self, workspace_id: str) -> list[models.VectorIndexInfo]:
        """Return all Layer-2 vector indexes registered for the workspace."""
        ...

    def prune_inactive_vector_indexes(self, workspace_id: str) -> int:
        """Drop inactive vec_chunks_* tables, remove metadata rows, and run VACUUM."""
        ...

    def get_chunk_by_id(self, chunk_id: int) -> models.SourceChunk | None:
        """Fetch a single chunk with its evidence span and source metadata."""
        ...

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
        ...

    def get_coverage_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        """Compute current indexing coverage and source counts for UI/CLI inspection."""
        ...


@runtime_checkable
class SettingsStore(Protocol):
    """Optional key-value persistence extension for application runtime settings."""

    def get_app_setting(self, key: str) -> str | None:
        """Return a stored string value by key, or None if not set."""
        ...

    def set_app_setting(self, key: str, value: str) -> None:
        """Insert or update a persisted application setting by key."""
        ...


@runtime_checkable
class ModelDownloader(Protocol):
    """Port for Hugging Face GGUF discovery and resumable verified downloads."""

    def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
        """Parse a Hugging Face repo ID or file URL into (repo_id, optional_filename)."""
        ...

    def list_gguf_files(
        self,
        repo_id: str,
        hf_token: str | None = None,
    ) -> list[models.HFRepoFile]:
        """Inspect a Hugging Face repository and group single or split GGUF artifacts."""
        ...

    def download_model(
        self,
        repo_id: str,
        repo_file: models.HFRepoFile,
        target_dir: Path,
        on_progress: DownloadProgressCb | None,
        cancel: models.CancelToken,
        hf_token: str | None = None,
    ) -> Path:
        """Download single or split GGUF into .part files with Range resume and SHA-256 check."""
        ...


@runtime_checkable
class HardwareProbe(Protocol):
    """Port for probing host RAM, CPU cores, AVX2 support, and free disk space."""

    def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
        """Collect current system memory, CPU flags, core count, and disk availability."""
        ...

    def check_compatibility(
        self,
        required_ram_mb: int,
        required_disk_mb: int,
        requires_avx2: bool,
        target_dir: Path | None = None,
    ) -> models.CompatibilityReport:
        """Validate whether a model fits EffectiveRAMBudget, disk space, and AVX2 flags."""
        ...


@runtime_checkable
class ModelLifecycleManager(Protocol):
    """Port managing execution phases, RAM budget gating, and llama-server lifecycle."""

    def current_phase(self) -> models.Phase:
        """Return the currently active execution phase."""
        ...

    def effective_ram_budget_mb(self) -> int:
        """Compute min(available_ram_mb - 1500, total_ram_mb - 4000)."""
        ...

    def enter_phase(self, phase: models.Phase, required_ram_mb: int = 0) -> None:
        """Transition into a phase, checking RAM budget and releasing conflicting processes."""
        ...

    def release_phase(self, phase: models.Phase) -> None:
        """Release the specified phase lock if currently held."""
        ...

    def ensure_llm_ready(
        self,
        profile: models.ModelProfile,
        runtime_cfg: models.LLMRuntimeConfig,
    ) -> None:
        """Ensure the LLM server is running the requested model within RAM budget."""
        ...

    def ensure_embedder_ready(self, embedder: EmbeddingProvider) -> None:
        """Ensure the requested embedding provider is ready within RAM budget."""
        ...

    def stop_llm(self) -> None:
        """Synchronously stop the active LLM process."""
        ...

    def stop_all(self) -> None:
        """Stop all managed model runtimes cleanly on application shutdown."""
        ...


@runtime_checkable
class TraceLogger(Protocol):
    """Port for persisting and querying structured diagnostic RAG traces."""

    def log_query_trace(self, trace: models.QueryTrace) -> None:
        """Persist a QueryTrace record without leaking sensitive credentials."""
        ...

    def get_query_trace(self, trace_id: str) -> models.QueryTrace | None:
        """Retrieve a previously recorded trace by its trace_id."""
        ...

    def list_recent_traces(self, limit: int = 20) -> list[models.QueryTrace]:
        """Return the most recent diagnostic traces."""
        ...
