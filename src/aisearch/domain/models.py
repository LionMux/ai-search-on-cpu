"""Canonical domain entities, value objects, enums, and cancellation primitives."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path


class OperationCancelledError(Exception):
    """Raised when an operation is aborted via a CancelToken."""


class CancelToken:
    """Thread-safe cooperative cancellation token shared across pipeline stages."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Signal cancellation to all consumers observing this token."""
        self._event.set()

    def is_cancelled(self) -> bool:
        """Return True if cancellation has been requested."""
        return self._event.is_set()

    def reset(self) -> None:
        """Clear cancellation state before reusing a token."""
        self._event.clear()

    def raise_if_cancelled(self, message: str = "Operation cancelled by user") -> None:
        """Raise OperationCancelledError if cancellation has been requested."""
        if self._event.is_set():
            raise OperationCancelledError(message)


class Phase(StrEnum):
    """Mutually exclusive or gated lifecycle execution phases."""

    IDLE = "idle"
    INDEXING = "indexing"
    CHAT = "chat"
    DOWNLOAD = "download"


class WorkspaceMode(StrEnum):
    """Origin mode for a document workspace."""

    GLOBAL = "global"
    CUSTOM_FOLDER = "custom_folder"


class SourceStatus(StrEnum):
    """Lifecycle status of an individual source document."""

    NEW = "NEW"
    INDEXING_TEXT = "INDEXING_TEXT"
    OCR_QUEUED = "OCR_QUEUED"
    OCR_RUNNING = "OCR_RUNNING"
    INDEXED = "INDEXED"
    STALE = "STALE"
    FAILED = "FAILED"


class ExtractionMethod(StrEnum):
    """Method used to extract text from a document block."""

    NATIVE = "native"
    OCR = "ocr"
    VISUAL_FIGURE = "visual_figure"


class ModelRole(StrEnum):
    """Functional role of a local model."""

    LLM = "llm"
    EMBEDDING = "embedding"
    OCR = "ocr"


class VerificationVerdict(StrEnum):
    """Deterministic post-generation citation check outcome."""

    VERIFIED = "VERIFIED"
    PARTIAL_MISMATCH = "PARTIAL_MISMATCH"
    UNVERIFIED_RETRACT = "UNVERIFIED_RETRACT"


class AbstentionDecision(StrEnum):
    """Decision taken by the calibrated abstention gate before/during generation."""

    ANSWER = "ANSWER"
    EXTRACTIVE_FALLBACK = "EXTRACTIVE_FALLBACK"
    ABSTAIN = "ABSTAIN"


class ResponseStyle(StrEnum):
    """Synthesis style for RAG answers."""

    COHERENT = "coherent"
    EXTRACTIVE = "extractive"

    @classmethod
    def normalize(cls, value: str | ResponseStyle | None) -> ResponseStyle:
        """Normalize user/config string or legacy alias ('strict') to ResponseStyle."""
        if isinstance(value, cls):
            return value
        if value is None:
            return cls.COHERENT
        cleaned = value.strip().lower()
        if cleaned == "coherent":
            return cls.COHERENT
        if cleaned in ("extractive", "strict"):
            return cls.EXTRACTIVE
        raise ValueError(f"Unknown response style: {value!r}")


@dataclass(frozen=True)
class Workspace:
    """Isolated knowledge workspace backed by its own SQLite store."""

    workspace_id: str
    name: str
    mode: WorkspaceMode
    root_path: Path
    db_path: Path
    created_at: datetime
    active_embedding_model_id: str | None = None
    active_llm_model_id: str | None = None


@dataclass(frozen=True)
class SourceDocument:
    """Tracked file inside a workspace with toggle state and indexing status."""

    source_id: str
    workspace_id: str
    file_path: Path
    relative_path: str
    file_name: str
    extension: str
    size_bytes: int
    mtime_ns: int
    file_sha256: str
    enabled: bool = True
    status: SourceStatus = SourceStatus.NEW
    error_message: str | None = None
    total_pages: int = 0
    ocr_pages_done: int = 0
    ocr_pages_total: int = 0
    indexed_at: datetime | None = None
    chunk_count: int = 0


@dataclass(frozen=True)
class EvidenceSpan:
    """Exact source coordinates used for clickable citations and preview."""

    page_number: int | None = None
    sheet_name: str | None = None
    section_title: str | None = None
    char_start: int = 0
    char_end: int = 0
    extraction_method: ExtractionMethod = ExtractionMethod.NATIVE
    ocr_confidence: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    media_path: str | None = None
    visual_caption: str | None = None


@dataclass(frozen=True)
class MultimodalEmbedInput:
    """Multimodal input item combining passage text with an optional image crop path."""

    text: str
    image_path: str | None = None


@dataclass(frozen=True)
class ExtractedBlock:
    """Canonical extracted text block independent of embedding model or chunking."""

    block_index: int
    text: str
    span: EvidenceSpan
    table_header_prefix: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """Result returned by a DocumentParser adapter for a single file."""

    source_path: Path
    blocks: tuple[ExtractedBlock, ...]
    total_pages: int = 0
    ocr_pages_processed: int = 0
    parser_version: str = "1.0"
    ocr_version: str | None = None


@dataclass(frozen=True)
class OCRPageResult:
    """Result returned by an OCRProvider for a rendered page or image."""

    text: str
    confidence: float | None = None
    lines_count: int = 0
    duration_ms: float = 0.0


@dataclass(frozen=True)
class SourceChunk:
    """Chunked text unit derived from canonical blocks and stored in SQLite."""

    chunk_id: int | None
    source_id: str
    workspace_id: str
    chunk_index: int
    text: str
    span: EvidenceSpan
    chunking_version: str
    token_estimate: int = 0
    source_name: str = ""
    relative_path: str = ""


@dataclass(frozen=True)
class AbstentionConfig:
    """Calibrated similarity thresholds controlling abstention vs extractive fallback vs LLM."""

    hard_reject_threshold: float
    answer_floor_threshold: float
    is_calibrated: bool = True
    calibration_note: str = ""


@dataclass(frozen=True)
class ModelProfile:
    """Descriptor for an LLM, embedding, or OCR model (preset or custom HF GGUF)."""

    model_id: str
    display_name: str
    role: ModelRole
    repo_id: str
    filename: str
    quantization: str
    estimated_ram_mb: int
    estimated_disk_mb: int
    context_length: int = 4096
    requires_avx2: bool = True
    suppress_thinking: bool = True
    is_preset: bool = False
    local_path: Path | None = None
    shard_filenames: tuple[str, ...] = ()
    sha256: str | None = None
    backend: str = "llama_server"
    description: str = ""
    mmproj_filename: str | None = None
    mmproj_local_path: Path | None = None


@dataclass(frozen=True)
class EmbeddingProfile:
    """Embedding model specification including prefixes and calibrated abstention thresholds."""

    model_id: str
    display_name: str
    dimension: int
    max_tokens: int
    query_prefix: str = ""
    passage_prefix: str = ""
    abstention_thresholds: AbstentionConfig = field(
        default_factory=lambda: AbstentionConfig(
            hard_reject_threshold=0.35,
            answer_floor_threshold=0.52,
            is_calibrated=False,
            calibration_note="Uncalibrated default profile",
        )
    )
    allowed_quantizations: tuple[str, ...] = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")
    forbidden_quantizations: tuple[str, ...] = ()
    is_calibrated: bool = False
    backend: str = "llama_server"
    model_profile: ModelProfile | None = None


@dataclass(frozen=True)
class LLMRuntimeConfig:
    """Runtime process configuration passed to llama-server.exe."""

    executable_path: Path | None = None
    host: str = "127.0.0.1"
    port: int = 0
    n_ctx: int = 4096
    threads: int = 4
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    cache_prompt: bool = True
    suppress_thinking: bool = True
    chat_template_kwargs: tuple[tuple[str, str], ...] = ()
    startup_timeout_s: float = 60.0
    is_embedding_server: bool = False
    reasoning_budget: int = -1
    reasoning_budget_message: str = ""
    mmproj_path: Path | None = None
    image_max_tokens: int = 256


@dataclass(frozen=True)
class RuntimeSettings:
    """User-configurable runtime and generation settings persisted per installation."""

    n_ctx: int = 4096
    max_tokens: int | None = None
    reasoning_budget: int = 512
    temperature: float = 0.05
    response_style: ResponseStyle = ResponseStyle.COHERENT


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling and thinking-control parameters for a single generation call."""

    temperature: float = 0.05
    max_tokens: int = 1024
    top_p: float = 0.9
    stop_sequences: tuple[str, ...] = ()
    suppress_thinking: bool = True
    reasoning_budget: int | None = None
    max_tokens_override: int | None = None
    response_style: ResponseStyle = ResponseStyle.COHERENT


@dataclass(frozen=True)
class ChatMessage:
    """Single prompt message exchanged with an LLMProvider."""

    role: str
    content: str
    image_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class TokenDelta:
    """Streaming token increment emitted by an LLMProvider."""

    text: str
    is_finished: bool = False
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_text: str = ""


@dataclass(frozen=True)
class RetrievalCandidate:
    """Hybrid search hit combining vector cosine similarity, BM25, and RRF rank."""

    chunk: SourceChunk
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rank_dense: int | None = None
    rank_bm25: int | None = None


@dataclass(frozen=True)
class SentenceVerification:
    """Verification outcome for a single sentence in a generated response."""

    sentence_index: int
    sentence_text: str
    cited_chunk_ids: tuple[int, ...]
    is_supported: bool
    missing_citations: tuple[int, ...] = ()
    unmatched_facts: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class CitationCheckResult:
    """Aggregated deterministic verification result for a generated answer."""

    verdict: VerificationVerdict
    sentences: tuple[SentenceVerification, ...]
    cited_chunk_ids: tuple[int, ...]
    verified_count: int
    total_checked_count: int
    warning_message: str = ""


@dataclass(frozen=True)
class CoverageMetadata:
    """Indexing completeness snapshot attached to every RAG answer and trace."""

    indexed_count: int
    total_enabled_count: int
    is_complete: bool
    pending_files: tuple[str, ...] = ()
    failed_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatabaseCoverageSummary:
    """Full database inspection summary for UI and CLI 'db summary'."""

    workspace_id: str
    total_sources: int
    enabled_sources: int
    indexed_enabled_sources: int
    pending_enabled_sources: int
    stale_enabled_sources: int
    failed_enabled_sources: int
    total_chunks: int
    active_embedding_model_id: str | None
    active_vector_index_id: str | None
    chat_unlocked: bool
    is_complete: bool
    sources: tuple[SourceDocument, ...] = ()


@dataclass(frozen=True)
class QueryTrace:
    """Structured diagnostic trace persisted as JSONL without secrets."""

    trace_id: str
    timestamp: datetime
    workspace_id: str
    query: str
    active_source_ids: tuple[str, ...]
    coverage: CoverageMetadata
    embedding_model_id: str
    llm_model_id: str | None
    is_calibrated: bool
    abstention_decision: AbstentionDecision
    max_dense_score: float
    hard_reject_threshold: float
    answer_floor_threshold: float
    top_candidates: tuple[RetrievalCandidate, ...]
    verification_result: CitationCheckResult | None
    ttft_ms: float | None = None
    total_ms: float = 0.0
    tokens_per_sec: float | None = None
    peak_rss_mb: float | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class VectorIndexInfo:
    """Layer-2 vector index metadata bound to workspace, embedder, and chunking version."""

    index_id: str
    workspace_id: str
    embedding_model_id: str
    chunking_version: str
    dimension: int
    table_name: str
    is_active: bool
    created_at: datetime


@dataclass(frozen=True)
class HardwareInfo:
    """Windows hardware probe snapshot covering RAM, physical cores, AVX2, and disk space."""

    total_ram_mb: int
    available_ram_mb: int
    effective_ram_budget_mb: int
    physical_cores: int
    logical_cores: int
    has_avx: bool
    has_avx2: bool
    has_avx512: bool
    llama_avx2_compatible: bool
    onnx_avx2_compatible: bool
    free_disk_mb: int


@dataclass(frozen=True)
class CompatibilityReport:
    """Pre-flight compatibility evaluation before model download or activation."""

    is_compatible: bool
    ram_ok: bool
    avx2_ok: bool
    disk_ok: bool
    required_ram_mb: int
    effective_ram_budget_mb: int
    deficit_gb: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class HFRepoFile:
    """GGUF artifact (single file or multi-part split GGUF) in a Hugging Face repository."""

    filename: str
    quantization: str
    size_bytes: int
    sha256: str | None = None
    shard_filenames: tuple[str, ...] = ()
    is_split: bool = False


@dataclass(frozen=True)
class DownloadProgress:
    """Live progress payload emitted while downloading model weights."""

    repo_id: str
    filename: str
    downloaded_bytes: int
    total_bytes: int
    percent: float
    speed_mbps: float
    eta_seconds: float | None = None
    current_shard: int = 1
    total_shards: int = 1


@dataclass(frozen=True)
class IndexingProgressEvent:
    """Progress event published during folder scanning, text extraction, and OCR."""

    workspace_id: str
    source_id: str
    file_name: str
    stage: str
    current_page: int = 0
    total_pages: int = 0
    indexed_count: int = 0
    total_count: int = 0
    status: SourceStatus = SourceStatus.INDEXING_TEXT
    message: str = ""
    percent: float = 0.0
    processed_chunks: int = 0
    total_chunks: int = 0


@dataclass(frozen=True)
class RetrievalStep:
    """Single search iteration executed during standard or ReAct retrieval."""

    step_index: int
    query: str
    embedding_query: str
    fts_query: str
    found_count: int
    max_dense_score: float
    rationale: str = ""


@dataclass(frozen=True)
class RetrievalDebugInfo:
    """Transparent snapshot of queries sent to embedding and FTS5/BM25 engines."""

    raw_query: str
    embedding_query: str
    fts_query: str
    embedding_model_id: str
    active_sources_count: int
    max_dense_score: float
    hard_reject_threshold: float
    answer_floor_threshold: float
    decision: AbstentionDecision
    candidates: tuple[RetrievalCandidate, ...] = ()
    steps: tuple[RetrievalStep, ...] = ()
    react_mode: bool = False
    selected_count: int = 0
    target_max_tokens: int = 0
    score_cutoff: float = 0.0
    detail_mode: str = "concise"
    response_style: str = "coherent"


@dataclass(frozen=True)
class ChatSession:
    """Persisted chat thread scoped to a workspace."""

    chat_id: str
    workspace_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0
    workspace_name: str = ""
    workspace_mode: str = "GLOBAL"
    workspace_root_path: str = ""


@dataclass(frozen=True)
class StoredChatMessage:
    """Persisted user or assistant turn with citations, reasoning, and retrieval debug."""

    message_id: int
    chat_id: str
    role: str
    content: str
    created_at: datetime
    status_stage: str = ""
    status_label: str = ""
    citations_json: str = "[]"
    retrieval_debug_json: str | None = None
    coverage_json: str | None = None
    trace_id: str | None = None
    reasoning_text: str = ""


@dataclass(frozen=True)
class RagStreamEvent:
    """Incremental event streamed from RagPipeline to UI or CLI."""

    event_type: str
    text: str = ""
    status_label: str = ""
    decision: AbstentionDecision | None = None
    candidates: tuple[RetrievalCandidate, ...] = ()
    verification: CitationCheckResult | None = None
    coverage: CoverageMetadata | None = None
    trace_id: str | None = None
    error: str | None = None
    retrieval_debug: RetrievalDebugInfo | None = None
    reasoning_text: str = ""


@dataclass(frozen=True)
class RagResponse:
    """Complete synchronous RAG response returned to CLI or collected after streaming."""

    trace_id: str
    answer_text: str
    decision: AbstentionDecision
    candidates: tuple[RetrievalCandidate, ...]
    verification: CitationCheckResult | None
    coverage: CoverageMetadata
    diagnostics_summary: str = ""
    uncalibrated_warning: bool = False
