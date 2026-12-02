"""Native EmbeddingGemma 2 ONNX INT8 multimodal embedder (Text + Interleaved Image+Text)."""

from __future__ import annotations

import importlib
import logging
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from aisearch.adapters.embeddings import config, llama_embedder
from aisearch.domain import models

_LOGGER = logging.getLogger(__name__)


def compute_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int = 16,
    max_patches: int = 2520,
    pooling_kernel_size: int = 3,
) -> tuple[int, int]:
    """Compute resized (height, width) divisible by patch_size * pooling_kernel_size."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Некорректный размер изображения: {height}x{width}.")
    total_px = height * width
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    side_mult = pooling_kernel_size * patch_size
    target_height = int(math.floor((factor * height) / side_mult)) * side_mult
    target_width = int(math.floor((factor * width) / side_mult)) * side_mult

    if target_height == 0 and target_width == 0:
        raise ValueError(
            f"Изображение {height}x{width} не удаётся масштабировать к сетке {side_mult}px."
        )
    max_side_length = (max_patches // (pooling_kernel_size**2)) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = max(
            side_mult,
            min(int(math.floor(width / height)) * side_mult, max_side_length),
        )
    elif target_width == 0:
        target_width = side_mult
        target_height = max(
            side_mult,
            min(int(math.floor(height / width)) * side_mult, max_side_length),
        )
    return target_height, target_width


def patchify_image_hwc(
    image_hwc: np.ndarray,
    patch_size: int = 16,
    max_patches: int = 2520,
    pooling_kernel_size: int = 3,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert rescaled HWC float32 image into padded (patches, position_ids, soft_tokens)."""
    height, width, channels = image_hwc.shape
    num_patches_h = height // patch_size
    num_patches_w = width // patch_size
    num_patches = num_patches_h * num_patches_w
    if num_patches <= 0 or num_patches > max_patches:
        raise ValueError(f"Недопустимое число патчей {num_patches} (макс. {max_patches}).")

    reshaped = image_hwc.reshape(
        num_patches_h, patch_size, num_patches_w, patch_size, channels
    )
    patches = reshaped.transpose(0, 2, 1, 3, 4).reshape(num_patches, -1).astype(np.float32)

    grid_x, grid_y = np.meshgrid(
        np.arange(num_patches_w, dtype=np.int64),
        np.arange(num_patches_h, dtype=np.int64),
        indexing="xy",
    )
    positions = np.stack([grid_x, grid_y], axis=-1).reshape(num_patches, 2)

    pad_len = max_patches - num_patches
    if pad_len > 0:
        patches = np.pad(patches, ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
        positions = np.pad(positions, ((0, pad_len), (0, 0)), mode="constant", constant_values=-1)

    num_soft_tokens = num_patches // (pooling_kernel_size**2)
    return patches, positions, num_soft_tokens


def preprocess_image_file(
    image_path: Path,
    cfg: config.OnnxMultimodalGemmaConfig = config.DEFAULT_ONNX_GEMMA_CONFIG,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load an image via Pillow, resize preserving aspect ratio, rescale [0..1], and patchify."""
    max_patches = cfg.max_soft_tokens * (cfg.pooling_kernel_size**2)
    with Image.open(image_path) as raw_img:
        transposed = ImageOps.exif_transpose(raw_img)
        rgb_img = (transposed or raw_img).convert("RGB")
        orig_w, orig_h = rgb_img.size
        target_h, target_w = compute_aspect_ratio_preserving_size(
            height=orig_h,
            width=orig_w,
            patch_size=cfg.patch_size,
            max_patches=max_patches,
            pooling_kernel_size=cfg.pooling_kernel_size,
        )
        if (target_w, target_h) != (orig_w, orig_h):
            rgb_img = rgb_img.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)
        hwc = np.asarray(rgb_img, dtype=np.float32) * np.float32(cfg.rescale_factor)
    return patchify_image_hwc(
        hwc,
        patch_size=cfg.patch_size,
        max_patches=max_patches,
        pooling_kernel_size=cfg.pooling_kernel_size,
    )


def _default_session_factory(model_path: Path, threads: int, provider: str) -> Any:
    ort = importlib.import_module("onnxruntime")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=[provider])


def _default_tokenizer_loader(tokenizer_path: Path) -> Any:
    tok_mod = importlib.import_module("tokenizers")
    tokenizer = tok_mod.Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tokenizer, "no_padding"):
        tokenizer.no_padding()
    if hasattr(tokenizer, "no_truncation"):
        tokenizer.no_truncation()
    return tokenizer


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text)
    if hasattr(encoded, "ids"):
        return [int(x) for x in encoded.ids]
    return [int(x) for x in encoded]


class OnnxMultimodalGemmaEmbedder:
    """Native EmbeddingGemma 2 ONNX INT8 EmbeddingProvider (Text + Interleaved Image+Text)."""

    def __init__(
        self,
        embedding_profile: models.EmbeddingProfile,
        model_dir: Path | None = None,
        gemma_cfg: config.OnnxMultimodalGemmaConfig = config.DEFAULT_ONNX_GEMMA_CONFIG,
        threads: int | None = None,
        session_factory: Callable[[Path, int], Any] | None = None,
        tokenizer_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self._profile = embedding_profile
        self._cfg = gemma_cfg
        llama_embedder.validate_embedding_quantization(self._profile)

        resolved_dir = model_dir
        if resolved_dir is None and self._profile.model_profile is not None:
            resolved_dir = self._profile.model_profile.local_path
        self._model_dir = resolved_dir
        self._threads = max(1, threads or self._cfg.default_intra_op_threads)
        self._session_factory = session_factory
        self._tokenizer_loader = tokenizer_loader

        self._text_session: Any = None
        self._vision_session: Any = None
        self._tokenizer: Any = None

    @property
    def profile(self) -> models.EmbeddingProfile:
        """Return the active EmbeddingProfile including prefixes and abstention thresholds."""
        return self._profile

    @property
    def preferred_batch_size(self) -> int:
        """Return the preferred text batch size configured for ONNX Gemma inference."""
        return max(1, self._cfg.multimodal_text_batch_size)

    def supports_vision(self) -> bool:
        """Return True when vision_encoder_quantized.onnx is loaded or available on disk."""
        if self._text_session is not None:
            return self._vision_session is not None
        return self._resolve_vision_model_path() is not None

    def start(self) -> None:
        """Lazily load quantized ONNX sessions (CPUExecutionProvider) and tokenizer.json."""
        if self._text_session is not None and self._tokenizer is not None:
            return
        text_path = self._resolve_text_model_path()
        tokenizer_path = self._resolve_tokenizer_path()
        self._reject_fp16_path(text_path)

        vision_path = self._resolve_vision_model_path()
        if vision_path is not None:
            self._reject_fp16_path(vision_path)

        tok_loader = self._tokenizer_loader or _default_tokenizer_loader
        self._tokenizer = tok_loader(tokenizer_path)
        self._text_session = self._create_session(text_path)
        self._vision_session = self._create_session(vision_path) if vision_path else None

    def stop(self) -> None:
        """Release ONNX Runtime sessions and tokenizer from memory."""
        self._text_session = None
        self._vision_session = None
        self._tokenizer = None

    def _create_session(self, model_path: Path) -> Any:
        if self._session_factory is not None:
            return self._session_factory(model_path, self._threads)
        return _default_session_factory(model_path, self._threads, self._cfg.cpu_provider)

    def _reject_fp16_path(self, path: Path) -> None:
        lower = path.name.lower()
        if any(tok in lower for tok in self._cfg.forbidden_onnx_tokens):
            raise llama_embedder.ForbiddenQuantizationError(self._cfg.fp16_onnx_rejected_msg)

    def _resolve_candidate(self, relpath: str) -> Path | None:
        if self._model_dir is None:
            return None
        nested = self._model_dir / relpath
        if nested.is_file():
            return nested
        flat = self._model_dir / Path(relpath).name
        if flat.is_file():
            return flat
        return None

    def _resolve_text_model_path(self) -> Path:
        if self._model_dir is None:
            raise FileNotFoundError(self._cfg.missing_model_dir_msg)
        resolved = self._resolve_candidate(self._cfg.text_model_relpath)
        if resolved is None:
            expected = self._model_dir / self._cfg.text_model_relpath
            raise FileNotFoundError(self._cfg.missing_text_model_msg.format(path=expected))
        return resolved

    def _resolve_vision_model_path(self) -> Path | None:
        candidate = self._resolve_candidate(self._cfg.vision_model_relpath)
        return candidate

    def _resolve_tokenizer_path(self) -> Path:
        if self._model_dir is None:
            raise FileNotFoundError(self._cfg.missing_model_dir_msg)
        resolved = self._resolve_candidate(self._cfg.tokenizer_relpath)
        if resolved is None:
            expected = self._model_dir / self._cfg.tokenizer_relpath
            raise FileNotFoundError(self._cfg.missing_tokenizer_msg.format(path=expected))
        return resolved
    def embed_query(self, text: str) -> list[float]:
        """Encode a single query with query_prefix and L2 normalization (768d)."""
        if self._text_session is None:
            self.start()
        prefixed = f"{self._profile.query_prefix}{text}"
        vectors = self._encode_batch(
            [models.MultimodalEmbedInput(text=prefixed, image_path=None)],
            apply_passage_prefix=False,
        )
        return vectors[0]

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Encode text passages in bounded batches with passage_prefix and L2 normalization."""
        if not texts:
            return []
        items = [models.MultimodalEmbedInput(text=item, image_path=None) for item in texts]
        return self.embed_multimodal(items, batch_size=batch_size)

    def embed_multimodal(
        self,
        items: Sequence[models.MultimodalEmbedInput],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Encode interleaved text + optional image crops using length-bucketing."""
        if not items:
            return []
        if self._text_session is None:
            self.start()

        has_images = self._vision_session is not None and any(
            bool(item.image_path) for item in items
        )
        max_allowed = (
            max(1, self._cfg.max_batch_size_16gb)
            if has_images
            else self.preferred_batch_size
        )
        target_batch = max_allowed if batch_size is None else batch_size
        effective_batch = max(1, min(target_batch, max_allowed))

        vectors: list[list[float]] = [[] for _ in items]
        indexed_items = sorted(enumerate(items), key=lambda pair: len(pair[1].text))
        for idx in range(0, len(indexed_items), effective_batch):
            bucket = indexed_items[idx : idx + effective_batch]
            bucket_items = [item for _, item in bucket]
            bucket_vectors = self._encode_batch(bucket_items, apply_passage_prefix=True)
            for (orig_idx, _), vec in zip(bucket, bucket_vectors, strict=True):
                vectors[orig_idx] = vec
        return vectors

    def _encode_batch(
        self,
        items: Sequence[models.MultimodalEmbedInput],
        apply_passage_prefix: bool,
    ) -> list[list[float]]:
        if self._text_session is None or self._tokenizer is None:
            raise RuntimeError(self._cfg.not_started_msg)

        patches_list: list[np.ndarray] = []
        positions_list: list[np.ndarray] = []
        item_soft_tokens: list[int | None] = []

        for item in items:
            soft_count: int | None = None
            if item.image_path and self._vision_session is not None:
                img_path = Path(item.image_path)
                if img_path.is_file():
                    try:
                        patches, pos_ids, soft_count = preprocess_image_file(img_path, self._cfg)
                        patches_list.append(patches)
                        positions_list.append(pos_ids)
                    except (OSError, ValueError) as exc:
                        _LOGGER.warning(
                            "Не удалось обработать изображение '%s', fallback на текст: %s",
                            img_path,
                            exc,
                        )
                        soft_count = None
            item_soft_tokens.append(soft_count)

        if patches_list and self._vision_session is not None:
            pixel_values = np.stack(patches_list, axis=0).astype(np.float32)
            pixel_pos_ids = np.stack(positions_list, axis=0).astype(np.int64)
            vision_outputs = self._vision_session.run(
                None,
                {
                    self._cfg.vision_tensor_pixel_values: pixel_values,
                    self._cfg.vision_tensor_position_ids: pixel_pos_ids,
                },
            )
            image_features = np.asarray(vision_outputs[0], dtype=np.float32)
        else:
            image_features = np.zeros((0, self._cfg.vision_proj_dim), dtype=np.float32)

        token_seqs = [
            self._build_item_token_ids(item.text, soft_count, apply_passage_prefix)
            for item, soft_count in zip(items, item_soft_tokens, strict=True)
        ]
        max_len = max((len(seq) for seq in token_seqs), default=1)
        input_ids = np.full((len(token_seqs), max_len), self._cfg.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((len(token_seqs), max_len), dtype=np.int64)
        for row_idx, seq in enumerate(token_seqs):
            if seq:
                input_ids[row_idx, : len(seq)] = np.asarray(seq, dtype=np.int64)
                attention_mask[row_idx, : len(seq)] = 1

        empty_feats = np.zeros((0, self._cfg.vision_proj_dim), dtype=np.float32)
        raw_outputs = self._text_session.run(
            None,
            {
                self._cfg.text_tensor_input_ids: input_ids,
                self._cfg.text_tensor_attention_mask: attention_mask,
                self._cfg.text_tensor_image_features: image_features,
                self._cfg.text_tensor_video_features: empty_feats,
                self._cfg.text_tensor_audio_features: empty_feats,
            },
        )
        return self._extract_embeddings(raw_outputs, attention_mask)

    def _build_item_token_ids(
        self,
        text: str,
        num_soft_tokens: int | None,
        apply_passage_prefix: bool,
    ) -> list[int]:
        max_tokens = max(16, self._profile.max_tokens)
        if num_soft_tokens is None:
            full_text = f"{self._profile.passage_prefix}{text}" if apply_passage_prefix else text
            ids = _encode_ids(self._tokenizer, full_text)
            return ids[:max_tokens]

        vision_block = (
            f"{self._cfg.boi_token}"
            f"{self._cfg.image_token * num_soft_tokens}"
            f"{self._cfg.eoi_token}"
        )
        has_text = bool(text.strip())
        prefix = self._profile.passage_prefix if (apply_passage_prefix and has_text) else ""
        if self._cfg.image_token in text:
            left, right = text.split(self._cfg.image_token, 1)
            candidate = f"{prefix}{left}{vision_block}{right}"
        elif has_text:
            candidate = f"{prefix}{vision_block}\n{text}"
        else:
            candidate = vision_block

        ids = _encode_ids(self._tokenizer, candidate)
        if len(ids) <= max_tokens:
            return ids
        truncated = ids[:max_tokens]
        img_count = sum(1 for tok in truncated if tok == self._cfg.image_token_id)
        if img_count == num_soft_tokens:
            return truncated
        fallback_ids = _encode_ids(self._tokenizer, f"{prefix}{vision_block}")
        return fallback_ids[:max_tokens]

    def _extract_embeddings(
        self,
        raw_outputs: Sequence[Any],
        attention_mask: np.ndarray,
    ) -> list[list[float]]:
        out_idx = 0
        get_outputs = getattr(self._text_session, "get_outputs", None)
        if callable(get_outputs):
            names = [getattr(meta, "name", "") for meta in get_outputs()]
            if self._cfg.output_tensor_sentence_embedding in names:
                out_idx = names.index(self._cfg.output_tensor_sentence_embedding)
            elif len(raw_outputs) > 1:
                out_idx = 1
        elif len(raw_outputs) > 1:
            out_idx = 1

        tensor = np.asarray(raw_outputs[out_idx], dtype=np.float32)
        if tensor.ndim == 3:
            mask = attention_mask[..., None].astype(np.float32)
            denom = np.maximum(np.sum(mask, axis=1), np.float32(1e-9))
            tensor = np.sum(tensor * mask, axis=1) / denom
        elif tensor.ndim == 1:
            tensor = tensor[None, :]

        if not np.all(np.isfinite(tensor)):
            raise ValueError("Модель вернула NaN/Inf в векторах эмбеддингов.")

        target_dim = self._profile.dimension
        vectors: list[list[float]] = []
        for row in tensor:
            sliced = row[:target_dim] if target_dim > 0 and len(row) > target_dim else row
            vectors.append(llama_embedder.l2_normalize(sliced.tolist()))
        return vectors
