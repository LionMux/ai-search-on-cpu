"""Typed configuration defaults for GGUF and ONNX embedding providers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from aisearch.domain import models


@dataclass(frozen=True)
class EmbeddingsAdapterConfig:
    """Configuration rules, prefix defaults, and safety guards for embedding adapters."""

    embeddings_endpoint: str = "/v1/embeddings"
    encoding_format: str = "float"
    default_batch_size: int = 16
    max_batch_size_16gb: int = 16
    fastembed_batch_size: int = 32
    http_request_timeout_s: float = 120.0
    http_connect_timeout_s: float = 5.0
    embeddinggemma_id_tokens: tuple[str, ...] = ("embeddinggemma", "embedding-gemma", "gemma-emb")
    forbidden_gemma_quants: tuple[str, ...] = ("FP16", "F16")
    default_custom_dimension: int = 768
    default_custom_max_tokens: int = 2048
    default_custom_hard_reject: float = 0.35
    default_custom_answer_floor: float = 0.52
    e5_query_prefix: str = "query: "
    e5_passage_prefix: str = "passage: "
    e5_id_tokens: tuple[str, ...] = ("e5-", "/e5", "multilingual-e5")
    fp16_rejected_msg: str = (
        "Запуск EmbeddingGemma 2 в точности FP16/F16 строго запрещён из-за деградации векторов "
        "и NaN. Используйте квантизацию Q8_0 или другую допустимую квантизацию."
    )
    forbidden_quant_msg: str = (
        "Квантизация '{quant}' запрещена для embedding-модели '{model_id}'."
    )
    not_started_msg: str = "Embedding-сервер не запущен. Сначала вызовите start()."


DEFAULT_EMBEDDINGS_CONFIG = EmbeddingsAdapterConfig()


@dataclass(frozen=True)
class OnnxMultimodalGemmaConfig:
    """Configuration for native EmbeddingGemma 2 ONNX INT8 multimodal embedder."""

    repo_id: str = "onnx-community/embeddinggemma-2-ONNX"
    text_model_relpath: str = "onnx/model_quantized.onnx"
    text_data_relpath: str = "onnx/model_quantized.onnx_data"
    vision_model_relpath: str = "onnx/vision_encoder_quantized.onnx"
    vision_data_relpath: str = "onnx/vision_encoder_quantized.onnx_data"
    tokenizer_relpath: str = "tokenizer.json"
    config_relpath: str = "config.json"
    preprocessor_config_relpath: str = "preprocessor_config.json"
    tokenizer_config_relpath: str = "tokenizer_config.json"
    required_download_files: tuple[str, ...] = (
        "onnx/model_quantized.onnx",
        "onnx/model_quantized.onnx_data",
        "onnx/vision_encoder_quantized.onnx",
        "onnx/vision_encoder_quantized.onnx_data",
        "tokenizer.json",
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    )
    forbidden_onnx_tokens: tuple[str, ...] = ("fp16", "_f16", "-f16", ".f16")
    default_query_prefix: str = "task: search result | query: "
    default_passage_prefix: str = "title: none | text: "
    embedding_dim: int = 768
    vision_proj_dim: int = 512
    max_tokens: int = 8192
    default_batch_size: int = 8
    max_batch_size_16gb: int = 8
    multimodal_text_batch_size: int = 24
    cpu_provider: str = "CPUExecutionProvider"
    default_intra_op_threads: int = 4
    patch_size: int = 16
    pooling_kernel_size: int = 3
    max_soft_tokens: int = 280
    supported_soft_tokens: tuple[int, ...] = (70, 140, 280, 560, 1120)
    rescale_factor: float = 1.0 / 255.0
    pad_token_id: int = 0
    pad_token: str = "<pad>"
    boi_token: str = "<|image>"
    image_token: str = "<|image|>"
    eoi_token: str = "<image|>"
    boi_token_id: int = 255999
    image_token_id: int = 258880
    eoi_token_id: int = 258882
    vision_tensor_pixel_values: str = "pixel_values"
    vision_tensor_position_ids: str = "pixel_position_ids"
    text_tensor_input_ids: str = "input_ids"
    text_tensor_attention_mask: str = "attention_mask"
    text_tensor_image_features: str = "image_features"
    text_tensor_video_features: str = "video_features"
    text_tensor_audio_features: str = "audio_features"
    output_tensor_sentence_embedding: str = "sentence_embedding"
    output_tensor_last_hidden_state: str = "last_hidden_state"
    missing_model_dir_msg: str = (
        "Не задана директория локальной ONNX-модели EmbeddingGemma 2."
    )
    missing_text_model_msg: str = (
        "Не найден квантизированный граф EmbeddingGemma 2 ONNX: '{path}'."
    )
    missing_tokenizer_msg: str = (
        "Не найден файл токенизатора EmbeddingGemma 2: '{path}'."
    )
    fp16_onnx_rejected_msg: str = (
        "Запуск EmbeddingGemma 2 ONNX в точности FP16/F16 строго запрещён из-за NaN. "
        "Используйте model_quantized.onnx и vision_encoder_quantized.onnx."
    )
    not_started_msg: str = (
        "ONNX-эмбеддер EmbeddingGemma 2 не запущен. Сначала вызовите start()."
    )


DEFAULT_ONNX_GEMMA_CONFIG = OnnxMultimodalGemmaConfig()


def build_custom_gguf_embedding_profile(
    model_profile: models.ModelProfile,
    dimension: int | None = None,
    cfg: EmbeddingsAdapterConfig = DEFAULT_EMBEDDINGS_CONFIG,
) -> models.EmbeddingProfile:
    """Construct an uncalibrated EmbeddingProfile with empty prefixes for custom HF GGUFs."""
    return models.EmbeddingProfile(
        model_id=model_profile.model_id,
        display_name=model_profile.display_name,
        dimension=dimension or cfg.default_custom_dimension,
        max_tokens=model_profile.context_length or cfg.default_custom_max_tokens,
        query_prefix="",
        passage_prefix="",
        abstention_thresholds=models.AbstentionConfig(
            hard_reject_threshold=cfg.default_custom_hard_reject,
            answer_floor_threshold=cfg.default_custom_answer_floor,
            is_calibrated=False,
            calibration_note="Произвольный HF GGUF без калибровки порогов",
        ),
        allowed_quantizations=("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"),
        forbidden_quantizations=(),
        is_calibrated=False,
        backend="llama_server",
        model_profile=model_profile,
    )


def build_onnx_multimodal_gemma_profile(
    model_dir: Path,
    cfg: OnnxMultimodalGemmaConfig = DEFAULT_ONNX_GEMMA_CONFIG,
    model_id: str = "embeddinggemma-2-onnx-multimodal",
) -> models.EmbeddingProfile:
    """Construct calibrated EmbeddingProfile for native EmbeddingGemma 2 ONNX INT8."""
    mp = models.ModelProfile(
        model_id=model_id,
        display_name="EmbeddingGemma 2 Multimodal (ONNX INT8, Text+Image)",
        role=models.ModelRole.EMBEDDING,
        repo_id=cfg.repo_id,
        filename=cfg.text_model_relpath,
        quantization="INT8",
        estimated_ram_mb=520,
        estimated_disk_mb=500,
        context_length=cfg.max_tokens,
        requires_avx2=True,
        suppress_thinking=False,
        is_preset=True,
        local_path=model_dir,
        shard_filenames=cfg.required_download_files,
        backend="onnx_multimodal_gemma",
        description="Нативный мультимодальный эмбеддер 768d (Text + Image ONNX INT8).",
    )
    return models.EmbeddingProfile(
        model_id=model_id,
        display_name=mp.display_name,
        dimension=cfg.embedding_dim,
        max_tokens=cfg.max_tokens,
        query_prefix=cfg.default_query_prefix,
        passage_prefix=cfg.default_passage_prefix,
        abstention_thresholds=models.AbstentionConfig(
            hard_reject_threshold=0.62,
            answer_floor_threshold=0.67,
            is_calibrated=True,
            calibration_note="Calibrated for EmbeddingGemma 2 ONNX INT8 cosine similarity",
        ),
        allowed_quantizations=("INT8", "Q8_0", "ONNX"),
        forbidden_quantizations=("FP16", "F16"),
        is_calibrated=True,
        backend="onnx_multimodal_gemma",
        model_profile=mp,
    )
