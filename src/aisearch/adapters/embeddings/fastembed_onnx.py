"""Optional ONNX EmbeddingProvider adapter built on fastembed (E5, bge-m3)."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

from aisearch.adapters.embeddings import config, llama_embedder
from aisearch.domain import models


class FastEmbedOnnxProvider:
    """Optional CPU ONNX EmbeddingProvider encapsulating E5 query/passage prefixes."""

    def __init__(
        self,
        embedding_profile: models.EmbeddingProfile,
        emb_cfg: config.EmbeddingsAdapterConfig = config.DEFAULT_EMBEDDINGS_CONFIG,
        cache_dir: str | None = None,
        threads: int | None = None,
        text_embedding_cls: type[Any] | None = None,
    ) -> None:
        self._cfg = emb_cfg
        self._profile = self._normalize_e5_prefixes(embedding_profile, emb_cfg)
        self._cache_dir = cache_dir
        self._threads = threads
        self._text_embedding_cls = text_embedding_cls
        self._model: Any = None

    @staticmethod
    def _normalize_e5_prefixes(
        profile: models.EmbeddingProfile,
        emb_cfg: config.EmbeddingsAdapterConfig,
    ) -> models.EmbeddingProfile:
        """Ensure E5 models automatically use 'query: ' and 'passage: ' prefixes."""
        ident = profile.model_id.lower()
        is_e5 = any(tok in ident for tok in emb_cfg.e5_id_tokens)
        if not is_e5:
            return profile
        query_prefix = profile.query_prefix or emb_cfg.e5_query_prefix
        passage_prefix = profile.passage_prefix or emb_cfg.e5_passage_prefix
        if query_prefix == profile.query_prefix and passage_prefix == profile.passage_prefix:
            return profile
        return models.EmbeddingProfile(
            model_id=profile.model_id,
            display_name=profile.display_name,
            dimension=profile.dimension,
            max_tokens=profile.max_tokens,
            query_prefix=query_prefix,
            passage_prefix=passage_prefix,
            abstention_thresholds=profile.abstention_thresholds,
            allowed_quantizations=profile.allowed_quantizations,
            forbidden_quantizations=profile.forbidden_quantizations,
            is_calibrated=profile.is_calibrated,
            backend="fastembed",
            model_profile=profile.model_profile,
        )

    @property
    def profile(self) -> models.EmbeddingProfile:
        """Return the active EmbeddingProfile with E5/BGE prefixes."""
        return self._profile

    @property
    def preferred_batch_size(self) -> int:
        """Return the configured fastembed batch size bounded to at least 1."""
        return max(1, self._cfg.fastembed_batch_size)

    def start(self) -> None:
        """Instantiate the fastembed ONNX TextEmbedding runtime lazily."""
        if self._model is not None:
            return
        cls = self._text_embedding_cls
        if cls is None:
            fastembed_mod = importlib.import_module("fastembed")
            cls = fastembed_mod.TextEmbedding
        model_name = (
            self._profile.model_profile.repo_id
            if self._profile.model_profile is not None
            else self._profile.model_id
        )
        kwargs: dict[str, Any] = {"model_name": model_name}
        if self._cache_dir is not None:
            kwargs["cache_dir"] = self._cache_dir
        if self._threads is not None:
            kwargs["threads"] = self._threads
        self._model = cls(**kwargs)

    def stop(self) -> None:
        """Release the ONNX runtime object."""
        self._model = None

    def supports_vision(self) -> bool:
        """Return False because fastembed TextEmbedding handles text only."""
        return False

    def embed_query(self, text: str) -> list[float]:
        """Encode a single query with query_prefix and L2 normalization."""
        if self._model is None:
            self.start()
        prefixed = f"{self._profile.query_prefix}{text}"
        vectors = list(self._model.embed([prefixed], batch_size=1))
        return llama_embedder.l2_normalize([float(x) for x in vectors[0]])

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Encode document passages in bounded batches with passage_prefix and L2 norm."""
        if not texts:
            return []
        if self._model is None:
            self.start()
        max_batch = self.preferred_batch_size
        target_batch = max_batch if batch_size is None else batch_size
        effective_batch = max(1, min(target_batch, max_batch))
        prefixed = [f"{self._profile.passage_prefix}{item}" for item in texts]
        raw_vectors = list(self._model.embed(prefixed, batch_size=effective_batch))
        return [llama_embedder.l2_normalize([float(x) for x in vec]) for vec in raw_vectors]

    def embed_multimodal(
        self,
        items: Sequence[models.MultimodalEmbedInput],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Fallback to pure text passage encoding for multimodal inputs."""
        if not items:
            return []
        return self.embed_documents([item.text for item in items], batch_size=batch_size)
