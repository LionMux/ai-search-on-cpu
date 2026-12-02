"""Typed configuration, model presets, paths, and thresholds for all infrastructure adapters."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from aisearch.adapters.embeddings import config as emb_config
from aisearch.adapters.llm import config as llm_config
from aisearch.core import config as core_config
from aisearch.domain import models

LLAMA_SERVER_EXECUTABLE_NAME = "llama-server.exe"
LLAMA_SERVER_POSIX_NAME = "llama-server"

DEFAULT_LLM_MODEL_ID = "gemma-4-e4b-q4_k_m"
DEFAULT_EMBEDDING_MODEL_ID = "embeddinggemma-2-q8_0"

EMBEDDING_GEMMA_FORBIDDEN_QUANTS = frozenset({"F16", "FP16"})
EMBEDDING_GEMMA_ALLOWED_QUANTS = ("Q8_0", "BF16", "F32", "FP32")

DEFAULT_CUSTOM_EMBEDDING_ABSTENTION = models.AbstentionConfig(
    hard_reject_threshold=0.35,
    answer_floor_threshold=0.52,
    is_calibrated=False,
    calibration_note="Uncalibrated custom Hugging Face GGUF embedder; default thresholds applied",
)

GGUF_QUANT_PATTERNS = (
    "Q2_K",
    "Q3_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "Q4_0",
    "Q4_1",
    "Q4_K_S",
    "Q4_K_M",
    "IQ4_NL",
    "IQ4_XS",
    "Q5_0",
    "Q5_1",
    "Q5_K_S",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "BF16",
    "F16",
    "FP16",
    "F32",
    "FP32",
)


@dataclass(frozen=True)
class HardwareProbeConfig:
    """Configuration for Windows RAM, CPU core, AVX2, and disk space checks."""

    os_reserve_mb: int = core_config.DEFAULT_CORE_CONFIG.memory.os_reserve_mb
    available_headroom_mb: int = core_config.DEFAULT_CORE_CONFIG.memory.available_headroom_mb
    disk_safety_multiplier: float = core_config.DEFAULT_CORE_CONFIG.memory.disk_safety_multiplier
    pf_avx_instructions_available: int = 39
    pf_avx2_instructions_available: int = 40
    pf_avx512f_instructions_available: int = 41
    ram_deficit_message_template: str = (
        "Недостаточно свободной ОЗУ: требуется ~{required_gb:.2f} ГБ, "
        "доступный безопасный бюджет {budget_gb:.2f} ГБ "
        "(освободите минимум {deficit_gb:.2f} ГБ)."
    )
    avx2_missing_message: str = (
        "Процессор не поддерживает инструкции AVX2, необходимые для llama-server.exe "
        "и/или onnxruntime."
    )
    disk_deficit_message_template: str = (
        "Недостаточно свободного места на диске: требуется {needed_mb} МБ "
        "(с учётом запаса 1.2x), доступно {free_mb} МБ."
    )


@dataclass(frozen=True)
class LlamaServerConfig:
    """Process, HTTP/SSE, and KV-cache defaults for llama-server.exe."""

    executable_name: str = LLAMA_SERVER_EXECUTABLE_NAME
    explicit_binary_path: Path | None = None
    host: str = "127.0.0.1"
    default_n_ctx: int = 4096
    max_n_ctx_32gb: int = 8192
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    cache_prompt: bool = True
    startup_timeout_s: float = 60.0
    shutdown_timeout_s: float = 5.0
    health_poll_interval_s: float = 0.25
    request_timeout_s: float = 180.0
    stdout_ring_buffer_lines: int = 200
    suppress_thinking_kwargs: tuple[tuple[str, str], ...] = (("enable_thinking", "false"),)
    default_reasoning_budget: int = 512
    default_reasoning_budget_message: str = (
        "\nАнализ завершён. Перехожу к точному структурированному ответу со ссылками."
    )
    default_generation: models.GenerationConfig = field(
        default_factory=lambda: models.GenerationConfig(
            temperature=0.05,
            max_tokens=1024,
            top_p=0.9,
            suppress_thinking=True,
        )
    )
    embedding_batch_size_16gb: int = 8
    embedding_batch_size_32gb: int = 16
    default_flash_attn: str = llm_config.DEFAULT_LLAMA_SERVER_CONFIG.default_flash_attn
    default_batch_size: int = llm_config.DEFAULT_LLAMA_SERVER_CONFIG.default_batch_size
    default_ubatch_size: int = llm_config.DEFAULT_LLAMA_SERVER_CONFIG.default_ubatch_size
    embedding_ubatch_size: int = llm_config.DEFAULT_LLAMA_SERVER_CONFIG.embedding_ubatch_size
    embedding_parallel_slots: int = llm_config.DEFAULT_LLAMA_SERVER_CONFIG.embedding_parallel_slots
    default_image_max_tokens: int = 256
    cli_mmproj_flag: str = "--mmproj"
    cli_image_max_tokens_flag: str = "--image-max-tokens"


@dataclass(frozen=True)
class OCRConfig:
    """Configuration for Cyrillic RapidOCR (PP-OCRv6/v5 ONNX) and spawn worker."""

    repo_id: str = "metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx"
    rec_filename: str = "inference.onnx"
    config_filename: str = "inference.yml"
    models_dir: Path = field(
        default_factory=lambda: core_config.DEFAULT_CORE_CONFIG.paths.ocr_models_dir
    )
    det_model_path: Path | None = None
    rec_model_path: Path | None = None
    rec_char_dict_path: Path | None = None
    rec_img_shape: tuple[int, int, int] = (3, 48, 640)
    rec_resize_base_shape: tuple[int, int, int] = (3, 48, 48)
    rec_resize_min_ratio: float = 640.0 / 48.0
    rec_resize_scale: float = 1.5
    ocr_version: str = "rapidocr-ppocrv6-cyrillic-v1"
    render_dpi: int = 150
    page_timeout_seconds: float = 60.0
    worker_max_workers: int = 1
    auto_download_if_missing: bool = True
    min_confidence: float = 0.0


@dataclass(frozen=True)
class ParserConfig:
    """Thresholds and settings for PDF, Office, plain-text, and image parsers."""

    min_chars_per_page: int = 40
    max_garbage_ratio: float = 0.15
    ocr_render_dpi: int = 150
    pdf_parser_version: str = "pymupdf-v1"
    office_parser_version: str = "office-v1"
    text_encodings: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1251", "latin-1")
    xlsx_max_rows_per_block: int = 40
    xlsx_prefix_template: str = "[Лист: {sheet_name} | Столбцы: {columns}]"
    image_extensions: frozenset[str] = frozenset({
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
        ".tiff",
        ".tif",
    })
    text_extensions: frozenset[str] = frozenset({".md", ".txt", ".csv", ".log"})


@dataclass(frozen=True)
class StorageConfig:
    """Two-layer SQLite + FTS5 + sqlite-vec configuration."""

    schema_version: int = 1
    busy_timeout_ms: int = 10000
    journal_mode: str = "WAL"
    vec_table_prefix: str = "vec_chunks_"
    fts_table_name: str = "chunks_fts"
    stemmer_ru_lang: str = "russian"
    stemmer_en_lang: str = "english"
    sqlite_vec_distance_metric: str = "cosine"


@dataclass(frozen=True)
class HFDownloaderConfig:
    """Settings for Hugging Face GGUF discovery and resumable downloads."""

    hf_api_base_url: str = "https://huggingface.co"
    request_timeout_s: float = 30.0
    download_timeout_s: float = 600.0
    chunk_size_bytes: int = 1024 * 1024
    part_suffix: str = ".part"
    disk_safety_multiplier: float = 1.2
    max_retries: int = 3
    retry_backoff_s: float = 1.5


@dataclass(frozen=True)
class TelemetryConfig:
    """Settings for rotating JSONL trace logging, app logging, and secret redaction."""

    traces_dir: Path = field(
        default_factory=lambda: core_config.DEFAULT_CORE_CONFIG.paths.traces_dir
    )
    trace_filename: str = "query_traces.jsonl"
    audit_filename: str = "ingestion_audit.jsonl"
    max_file_bytes: int = 5 * 1024 * 1024
    backup_count: int = 5
    app_log_filename: str = "app.log"
    app_log_level: str = "INFO"
    app_log_rotation: str = "5 MB"
    app_log_retention: int = 5
    app_log_compression: str = "zip"
    app_log_diagnose: bool = False
    app_log_format: str = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | "
        "{name}:{function}:{line} | {message}"
    )
    intercepted_loggers: tuple[str, ...] = (
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
        "fastapi",
        "httpx",
        "httpcore",
        "aisearch",
    )
    logger_levels: tuple[tuple[str, str], ...] = (
        ("httpx", "WARNING"),
        ("httpcore", "WARNING"),
        ("uvicorn.access", "WARNING"),
    )
    secret_key_fragments: tuple[str, ...] = (
        "hf_token",
        "token",
        "authorization",
        "bearer",
        "api_key",
        "secret",
        "password",
    )
    redacted_placeholder: str = "[REDACTED]"


def resolve_llama_server_binary(
    paths: core_config.CorePathsConfig | None = None,
    explicit_path: Path | None = None,
) -> Path | None:
    """Resolve llama-server.exe in deterministic search order."""
    resolved_paths = paths or core_config.DEFAULT_CORE_CONFIG.paths
    candidates: list[Path] = [
        resolved_paths.bin_dir / LLAMA_SERVER_EXECUTABLE_NAME,
    ]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(
            Path(local_app_data)
            / core_config.APP_DIR_NAME
            / "bin"
            / LLAMA_SERVER_EXECUTABLE_NAME
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    for cmd_name in (LLAMA_SERVER_EXECUTABLE_NAME, LLAMA_SERVER_POSIX_NAME):
        which_hit = shutil.which(cmd_name)
        if which_hit:
            return Path(which_hit)

    if explicit_path is not None and explicit_path.is_file():
        return explicit_path

    return None


def build_llm_presets(
    paths: core_config.CorePathsConfig | None = None,
    repo_overrides: Mapping[str, str] | None = None,
) -> dict[str, models.ModelProfile]:
    """Return curated 2026 CPU-friendly LLM presets with configurable repo IDs."""
    resolved_paths = paths or core_config.DEFAULT_CORE_CONFIG.paths
    overrides = repo_overrides or {}

    specs = [
        models.ModelProfile(
            model_id="gemma-4-e4b-q4_k_m",
            display_name="Gemma 4 E4B (Q4_K_M)",
            role=models.ModelRole.LLM,
            repo_id=overrides.get("gemma-4-e4b-q4_k_m", "unsloth/gemma-4-E4B-it-GGUF"),
            filename="gemma-4-E4B-it-Q4_K_M.gguf",
            quantization="Q4_K_M",
            estimated_ram_mb=5400,
            estimated_disk_mb=4800,
            context_length=8192,
            requires_avx2=True,
            suppress_thinking=True,
            is_preset=True,
            local_path=resolved_paths.llm_models_dir / "gemma-4-E4B-it-Q4_K_M.gguf",
            backend="llama_server",
            description="Базовая LLM для ПК с 16 ГБ и 32 ГБ ОЗУ (RU/EN, ~4.7 ГБ на диске).",
            mmproj_filename="mmproj-F16.gguf",
            mmproj_local_path=resolved_paths.llm_models_dir / "gemma-4-E4B-it-mmproj-F16.gguf",
        ),
        models.ModelProfile(
            model_id="gemma-4-e2b-q4_k_m",
            display_name="Gemma 4 E2B (Q4_K_M)",
            role=models.ModelRole.LLM,
            repo_id=overrides.get("gemma-4-e2b-q4_k_m", "unsloth/gemma-4-E2B-it-GGUF"),
            filename="gemma-4-E2B-it-Q4_K_M.gguf",
            quantization="Q4_K_M",
            estimated_ram_mb=3200,
            estimated_disk_mb=2800,
            context_length=8192,
            requires_avx2=True,
            suppress_thinking=True,
            is_preset=True,
            local_path=resolved_paths.llm_models_dir / "gemma-4-E2B-it-Q4_K_M.gguf",
            backend="llama_server",
            description=(
                "Ультралёгкая LLM (~2.3B эффективных параметров) "
                "для максимальной скорости на CPU."
            ),
        ),
        models.ModelProfile(
            model_id="gemma-4-26b-a4b-q4_k_m",
            display_name="Gemma 4 26B-A4B MoE (Q4_K_M, 32 GB)",
            role=models.ModelRole.LLM,
            repo_id=overrides.get("gemma-4-26b-a4b-q4_k_m", "unsloth/gemma-4-26B-A4B-it-GGUF"),
            filename="gemma-4-26B-A4B-it-Q4_K_M.gguf",
            quantization="Q4_K_M",
            estimated_ram_mb=17500,
            estimated_disk_mb=16000,
            context_length=8192,
            requires_avx2=True,
            suppress_thinking=True,
            is_preset=True,
            local_path=resolved_paths.llm_models_dir / "gemma-4-26B-A4B-it-Q4_K_M.gguf",
            backend="llama_server",
            description="Опциональная MoE-модель для ПК с 32 ГБ ОЗУ (4B активных параметров).",
        ),
        models.ModelProfile(
            model_id="qwen3.6-35b-a3b-q4_k_m",
            display_name="Qwen3.6 35B-A3B MoE (Q4_K_M, 32 GB)",
            role=models.ModelRole.LLM,
            repo_id=overrides.get("qwen3.6-35b-a3b-q4_k_m", "unsloth/Qwen3.6-35B-A3B-GGUF"),
            filename="Qwen3.6-35B-A3B-Q4_K_M.gguf",
            quantization="Q4_K_M",
            estimated_ram_mb=22000,
            estimated_disk_mb=20500,
            context_length=8192,
            requires_avx2=True,
            suppress_thinking=True,
            is_preset=True,
            local_path=resolved_paths.llm_models_dir / "Qwen3.6-35B-A3B-Q4_K_M.gguf",
            backend="llama_server",
            description="Опциональная тяжёлая MoE-модель для ПК с 32 ГБ ОЗУ.",
        ),
    ]
    return {item.model_id: item for item in specs}


def build_embedding_presets(
    paths: core_config.CorePathsConfig | None = None,
    repo_overrides: Mapping[str, str] | None = None,
) -> dict[str, models.EmbeddingProfile]:
    """Return curated embedding presets with calibrated abstention thresholds and prefixes."""
    resolved_paths = paths or core_config.DEFAULT_CORE_CONFIG.paths
    overrides = repo_overrides or {}

    emb_gemma_profile = models.ModelProfile(
        model_id="embeddinggemma-2-q8_0",
        display_name="EmbeddingGemma 2 (Q8_0)",
        role=models.ModelRole.EMBEDDING,
        repo_id=overrides.get("embeddinggemma-2-q8_0", "unsloth/embeddinggemma-2-GGUF"),
        filename="embeddinggemma-2-Q8_0.gguf",
        quantization="Q8_0",
        estimated_ram_mb=420,
        estimated_disk_mb=320,
        context_length=8192,
        requires_avx2=True,
        suppress_thinking=False,
        is_preset=True,
        local_path=resolved_paths.embedding_models_dir / "embeddinggemma-2-Q8_0.gguf",
        backend="llama_server",
        description="Базовый RU/EN эмбеддер 768-dim (запуск в FP16 запрещён).",
    )
    e5_profile = models.ModelProfile(
        model_id="multilingual-e5-small",
        display_name="Multilingual E5 Small (ONNX)",
        role=models.ModelRole.EMBEDDING,
        repo_id=overrides.get("multilingual-e5-small", "intfloat/multilingual-e5-small"),
        filename="onnx/model.onnx",
        quantization="ONNX",
        estimated_ram_mb=550,
        estimated_disk_mb=480,
        context_length=512,
        requires_avx2=True,
        suppress_thinking=False,
        is_preset=True,
        local_path=resolved_paths.embedding_models_dir / "multilingual-e5-small",
        backend="fastembed",
        description=(
            "Лёгкий мультиязычный ONNX-эмбеддер с обязательными префиксами query:/passage:."
        ),
    )
    bge_m3_profile = models.ModelProfile(
        model_id="baai-bge-m3",
        display_name="BAAI BGE-M3 (ONNX, 32 GB)",
        role=models.ModelRole.EMBEDDING,
        repo_id=overrides.get("baai-bge-m3", "BAAI/bge-m3"),
        filename="onnx/model.onnx",
        quantization="ONNX",
        estimated_ram_mb=2800,
        estimated_disk_mb=2300,
        context_length=8192,
        requires_avx2=True,
        suppress_thinking=False,
        is_preset=True,
        local_path=resolved_paths.embedding_models_dir / "baai-bge-m3",
        backend="fastembed",
        description="Опциональный плотный ONNX-эмбеддер 1024-dim для систем с 32 ГБ ОЗУ.",
    )

    specs = [
        models.EmbeddingProfile(
            model_id="embeddinggemma-2-q8_0",
            display_name="EmbeddingGemma 2 (Q8_0)",
            dimension=768,
            max_tokens=8192,
            query_prefix="task: search result | query: ",
            passage_prefix="title: none | text: ",
            abstention_thresholds=models.AbstentionConfig(
                hard_reject_threshold=0.62,
                answer_floor_threshold=0.67,
                is_calibrated=True,
                calibration_note=(
                    "Calibrated for EmbeddingGemma 2 Q8_0 cosine similarity "
                    "(OOD ~0.58-0.60, relevant >=0.70)"
                ),
            ),
            allowed_quantizations=EMBEDDING_GEMMA_ALLOWED_QUANTS,
            forbidden_quantizations=tuple(sorted(EMBEDDING_GEMMA_FORBIDDEN_QUANTS)),
            is_calibrated=True,
            backend="llama_server",
            model_profile=emb_gemma_profile,
        ),
        models.EmbeddingProfile(
            model_id="multilingual-e5-small",
            display_name="Multilingual E5 Small (ONNX)",
            dimension=384,
            max_tokens=512,
            query_prefix="query: ",
            passage_prefix="passage: ",
            abstention_thresholds=models.AbstentionConfig(
                hard_reject_threshold=0.72,
                answer_floor_threshold=0.80,
                is_calibrated=True,
                calibration_note="Calibrated for intfloat/multilingual-e5-small cosine similarity",
            ),
            allowed_quantizations=("ONNX",),
            forbidden_quantizations=(),
            is_calibrated=True,
            backend="fastembed",
            model_profile=e5_profile,
        ),
        models.EmbeddingProfile(
            model_id="baai-bge-m3",
            display_name="BAAI BGE-M3 (ONNX, 32 GB)",
            dimension=1024,
            max_tokens=8192,
            query_prefix="",
            passage_prefix="",
            abstention_thresholds=models.AbstentionConfig(
                hard_reject_threshold=0.42,
                answer_floor_threshold=0.58,
                is_calibrated=True,
                calibration_note="Calibrated for BAAI/bge-m3 dense cosine similarity",
            ),
            allowed_quantizations=("ONNX",),
            forbidden_quantizations=(),
            is_calibrated=True,
            backend="fastembed",
            model_profile=bge_m3_profile,
        ),
        emb_config.build_onnx_multimodal_gemma_profile(
            model_dir=resolved_paths.embedding_models_dir / "embeddinggemma-2-onnx-multimodal",
            cfg=emb_config.OnnxMultimodalGemmaConfig(
                repo_id=overrides.get(
                    "embeddinggemma-2-onnx-multimodal",
                    emb_config.DEFAULT_ONNX_GEMMA_CONFIG.repo_id,
                )
            ),
            model_id="embeddinggemma-2-onnx-multimodal",
        ),
    ]
    return {item.model_id: item for item in specs}


@dataclass(frozen=True)
class AdaptersConfig:
    """Aggregated configuration container shared across all infrastructure adapters."""

    paths: core_config.CorePathsConfig
    hardware: HardwareProbeConfig = field(default_factory=HardwareProbeConfig)
    llama_server: LlamaServerConfig = field(default_factory=LlamaServerConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    parsers: ParserConfig = field(default_factory=ParserConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    downloader: HFDownloaderConfig = field(default_factory=HFDownloaderConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    llm_presets: dict[str, models.ModelProfile] = field(default_factory=dict)
    embedding_presets: dict[str, models.EmbeddingProfile] = field(default_factory=dict)

    @classmethod
    def from_core(
        cls,
        core_cfg: core_config.CoreConfig = core_config.DEFAULT_CORE_CONFIG,
        repo_overrides: Mapping[str, str] | None = None,
    ) -> AdaptersConfig:
        """Build adapter configuration bound to CoreConfig paths and optional repo overrides."""
        paths = core_cfg.paths
        return cls(
            paths=paths,
            hardware=HardwareProbeConfig(
                os_reserve_mb=core_cfg.memory.os_reserve_mb,
                available_headroom_mb=core_cfg.memory.available_headroom_mb,
                disk_safety_multiplier=core_cfg.memory.disk_safety_multiplier,
            ),
            ocr=OCRConfig(models_dir=paths.ocr_models_dir),
            downloader=HFDownloaderConfig(
                disk_safety_multiplier=core_cfg.memory.disk_safety_multiplier,
            ),
            telemetry=TelemetryConfig(traces_dir=paths.traces_dir),
            llm_presets=build_llm_presets(paths=paths, repo_overrides=repo_overrides),
            embedding_presets=build_embedding_presets(paths=paths, repo_overrides=repo_overrides),
        )


DEFAULT_ADAPTERS_CONFIG = AdaptersConfig.from_core(core_config.DEFAULT_CORE_CONFIG)
