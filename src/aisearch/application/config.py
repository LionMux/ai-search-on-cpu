"""Typed configuration defaults and UI/CLI status labels for the application layer."""

from __future__ import annotations

from dataclasses import dataclass, field

from aisearch.adapters import config as adapters_config
from aisearch.core import config as core_config
from aisearch.domain import models


@dataclass(frozen=True)
class LifecycleConfig:
    """Memory budget, phase locking, and isolated Windows spawn OCR settings."""

    os_reserve_mb: int = core_config.DEFAULT_CORE_CONFIG.memory.os_reserve_mb
    available_headroom_mb: int = core_config.DEFAULT_CORE_CONFIG.memory.available_headroom_mb
    high_ram_threshold_mb: int = core_config.DEFAULT_CORE_CONFIG.memory.high_ram_threshold_mb
    base_n_ctx: int = 4096
    kv_cache_extra_mb_per_4k: int = 512
    ocr_worker_max_workers: int = 1
    ocr_page_timeout_s: float = 60.0
    ram_deficit_msg: str = (
        "Недостаточно свободной ОЗУ для запуска модели: требуется ~{required_gb:.2f} ГБ, "
        "доступный безопасный бюджет {budget_gb:.2f} ГБ "
        "(освободите минимум {deficit_gb:.2f} ГБ)."
    )
    phase_conflict_msg: str = (
        "Выполнение фазы '{requested}' заблокировано, так как активна фаза '{current}'."
    )


@dataclass(frozen=True)
class IndexingConfig:
    """Two-stage workspace scanning, OCR queueing, and batch embedding defaults."""

    ignored_prefixes: tuple[str, ...] = core_config.IGNORED_FILENAME_PREFIXES
    ignored_extensions: frozenset[str] = core_config.IGNORED_EXTENSIONS
    supported_extensions: frozenset[str] = core_config.SUPPORTED_DOCUMENT_EXTENSIONS
    crops_dirname: str = "crops"
    embedding_batch_size: int = 16
    vector_upsert_batch_size: int = 64
    embedding_log_interval_s: float = 15.0
    slow_embedding_batch_warn_ms: float = 10000.0
    ocr_page_batch_size: int = 8
    default_index_workers: int = 1
    max_index_workers: int = 8
    hash_chunk_size_bytes: int = 1024 * 1024
    stage_scanning: str = "scanning"
    stage_fast_text: str = "fast_text"
    stage_ocr: str = "ocr"
    stage_embedding: str = "embedding"
    stage_completed: str = "completed"
    stage_failed: str = "failed"
    stage_cancelled: str = "cancelled"


@dataclass(frozen=True)
class RagPipelineConfig:
    """Retrieval, abstention gate, context token budget, and status label defaults."""

    rrf_k: int = core_config.DEFAULT_CORE_CONFIG.search.rrf_k
    top_k_dense: int = core_config.DEFAULT_CORE_CONFIG.search.top_k_dense
    top_k_bm25: int = core_config.DEFAULT_CORE_CONFIG.search.top_k_bm25
    top_k_final: int = core_config.DEFAULT_CORE_CONFIG.search.top_k_final
    max_context_tokens_16gb: int = (
        core_config.DEFAULT_CORE_CONFIG.search.max_context_chunks_tokens_16gb
    )
    max_context_tokens_32gb: int = (
        core_config.DEFAULT_CORE_CONFIG.search.max_context_chunks_tokens_32gb
    )
    high_ram_threshold_mb: int = core_config.DEFAULT_CORE_CONFIG.memory.high_ram_threshold_mb
    default_n_ctx: int = adapters_config.DEFAULT_ADAPTERS_CONFIG.llama_server.default_n_ctx
    default_reasoning_budget: int = (
        adapters_config.DEFAULT_ADAPTERS_CONFIG.llama_server.default_reasoning_budget
    )
    default_response_style: models.ResponseStyle = models.ResponseStyle.COHERENT
    runtime_settings_key: str = "runtime_settings_v1"
    default_image_max_tokens: int = (
        adapters_config.DEFAULT_ADAPTERS_CONFIG.llama_server.default_image_max_tokens
    )
    max_vision_images_per_query: int = 2
    min_context_token_budget: int = 1200
    context_budget_ctx_ratio: float = 0.52
    ctx_safety_margin_tokens: int = 192
    min_answer_tokens: int = 160
    chars_per_token_conservative: float = 1.9
    message_overhead_tokens: int = 12
    prompt_base_overhead_tokens: int = 32
    finish_reason_length: str = "length"
    thinking_guard: core_config.ThinkingGuardConfig = core_config.DEFAULT_CORE_CONFIG.thinking_guard
    checking_sources_label: str = "Проверка источников..."
    thinking_status_label: str = "Размышления модели..."
    eviction_status_label: str = "Перехожу к структурированному ответу..."
    continuation_status_label: str = "Продолжаю ответ..."
    verified_label: str = "Проверено"
    partial_mismatch_label: str = "Частичное совпадение"
    unverified_retract_label: str = "Проверка не пройдена"
    abstained_label: str = "Отказ (недостаточно данных)"
    extractive_fallback_label: str = "Дословные фрагменты"
    chat_locked_msg: str = (
        "Чат заблокирован: в активном пространстве нет ни одного включённого "
        "проиндексированного источника."
    )
    index_rebuild_required_msg: str = (
        "Векторный индекс для активной embedding-модели '{model_id}' ещё не построен. "
        "Нажмите «Проиндексировать» для пересборки векторов из кэша текста (OCR не повторится)."
    )
    incomplete_coverage_note: str = (
        "Неполное покрытие базы: проиндексировано {indexed} из {total} активных источников."
    )
    diagnostics_template: str = (
        "Проверено источников: {sources_count}; лучший dense score: {max_score:.3f}; "
        "порог отказа: {hard_reject:.3f}; порог ответа: {answer_floor:.3f}."
    )


@dataclass(frozen=True)
class ModelManagerConfig:
    """Preset identifiers and model-switch messages."""

    default_llm_model_id: str = adapters_config.DEFAULT_LLM_MODEL_ID
    default_embedding_model_id: str = adapters_config.DEFAULT_EMBEDDING_MODEL_ID
    onnx_multimodal_backend: str = "onnx_multimodal_gemma"
    fastembed_backend: str = "fastembed"
    custom_registry_filename: str = "custom_models.json"
    mmproj_missing_msg: str = "Для модели '{model_id}' не задан файл mmproj."
    onnx_fallback_log_template: str = (
        "Файлы ONNX-эмбеддера '%s' не найдены в '%s'; выполняется fallback на '%s'."
    )
    rebuild_warning_template: str = (
        "Выбрана новая embedding-модель '{model_id}'. При следующей индексации векторный индекс "
        "будет пересобран из сохранённого кэша текста без повторного OCR."
    )


@dataclass(frozen=True)
class ApplicationConfig:
    """Aggregated configuration container for application services."""

    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    indexing: IndexingConfig = field(default_factory=IndexingConfig)
    rag: RagPipelineConfig = field(default_factory=RagPipelineConfig)
    models: ModelManagerConfig = field(default_factory=ModelManagerConfig)


DEFAULT_APPLICATION_CONFIG = ApplicationConfig()
