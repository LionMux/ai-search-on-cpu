"""EmbeddingProvider adapter backed by llama-server.exe --embedding (/v1/embeddings)."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Sequence
from typing import Any

import httpx

from aisearch.adapters.embeddings import config
from aisearch.adapters.llm import config as llm_config
from aisearch.adapters.llm import llama_server
from aisearch.domain import models


class ForbiddenQuantizationError(ValueError):
    """Raised when a forbidden quantization (e.g., FP16 for EmbeddingGemma 2) is requested."""


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return L2-normalized unit vector, guarding against zero-norm vectors."""
    norm_sq = sum(float(v) * float(v) for v in vector)
    if norm_sq <= 0.0:
        return [0.0 for _ in vector]
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [float(v) * inv_norm for v in vector]


def validate_embedding_quantization(
    profile: models.EmbeddingProfile,
    emb_cfg: config.EmbeddingsAdapterConfig = config.DEFAULT_EMBEDDINGS_CONFIG,
) -> None:
    """Enforce hard rejection of FP16/F16 for EmbeddingGemma 2 and profile-forbidden quants."""
    mp = profile.model_profile
    if mp is None:
        return

    quant_upper = (mp.quantization or "").strip().upper()
    filename_upper = (mp.filename or "").strip().upper()
    local_name_upper = mp.local_path.name.upper() if mp.local_path is not None else ""
    identity = f"{profile.model_id} {mp.model_id} {mp.repo_id} {mp.filename}".lower()

    is_gemma_emb = any(tok in identity for tok in emb_cfg.embeddinggemma_id_tokens)
    forbidden = {q.upper() for q in profile.forbidden_quantizations}
    if is_gemma_emb:
        forbidden.update(q.upper() for q in emb_cfg.forbidden_gemma_quants)

    if not forbidden:
        return

    for bad_quant in forbidden:
        if (
            quant_upper == bad_quant
            or f"-{bad_quant}." in filename_upper
            or f".{bad_quant}." in filename_upper
            or f"-{bad_quant}." in local_name_upper
            or f"_{bad_quant}." in filename_upper
        ):
            if is_gemma_emb and bad_quant in ("FP16", "F16"):
                raise ForbiddenQuantizationError(emb_cfg.fp16_rejected_msg)
            raise ForbiddenQuantizationError(
                emb_cfg.forbidden_quant_msg.format(quant=bad_quant, model_id=profile.model_id)
            )


class LlamaServerEmbeddingProvider:
    """EmbeddingProvider calling llama-server.exe POST /v1/embeddings with L2 normalization."""

    def __init__(
        self,
        embedding_profile: models.EmbeddingProfile,
        runtime_cfg: models.LLMRuntimeConfig | None = None,
        emb_cfg: config.EmbeddingsAdapterConfig = config.DEFAULT_EMBEDDINGS_CONFIG,
        server_cfg: llm_config.LlamaServerConfig = llm_config.DEFAULT_LLAMA_SERVER_CONFIG,
        process_manager: llama_server.LlamaServerProcess | None = None,
        external_base_url: str | None = None,
        http_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._emb_cfg = emb_cfg
        self._server_cfg = server_cfg
        self._profile = embedding_profile
        validate_embedding_quantization(self._profile, self._emb_cfg)

        base_runtime = runtime_cfg or models.LLMRuntimeConfig(
            n_ctx=min(self._profile.max_tokens, 4096),
            is_embedding_server=True,
        )
        self._runtime_cfg = models.LLMRuntimeConfig(
            executable_path=base_runtime.executable_path,
            host=base_runtime.host,
            port=base_runtime.port,
            n_ctx=base_runtime.n_ctx,
            threads=base_runtime.threads,
            cache_type_k=base_runtime.cache_type_k,
            cache_type_v=base_runtime.cache_type_v,
            cache_prompt=base_runtime.cache_prompt,
            suppress_thinking=False,
            chat_template_kwargs=(),
            startup_timeout_s=base_runtime.startup_timeout_s,
            is_embedding_server=True,
        )
        self._server = process_manager or llama_server.LlamaServerProcess(server_cfg)
        self._external_base_url = external_base_url.rstrip("/") if external_base_url else None
        self._http_transport = http_transport
        self._started_external = False
        self._client_lock = threading.Lock()
        self._client: httpx.Client | None = None
        self._client_base_url: str | None = None

    @property
    def profile(self) -> models.EmbeddingProfile:
        """Return the active EmbeddingProfile including prefixes and abstention thresholds."""
        return self._profile

    @property
    def preferred_batch_size(self) -> int:
        """Return the effective batch size from adapter configuration."""
        return max(1, self._emb_cfg.default_batch_size)

    def start(self) -> None:
        """Validate quantization rules and start llama-server.exe in --embedding mode."""
        validate_embedding_quantization(self._profile, self._emb_cfg)
        if self._external_base_url is not None:
            self._started_external = True
            return
        if self._profile.model_profile is None:
            raise ValueError(
                f"У EmbeddingProfile '{self._profile.model_id}' отсутствует model_profile."
            )
        if self._server.is_running() and self._server.active_model == self._profile.model_profile:
            return
        self._server.start(self._profile.model_profile, self._runtime_cfg)

    def stop(self) -> None:
        """Close the HTTP client and stop the underlying llama-server.exe embedding process."""
        self._close_client()
        if self._external_base_url is not None:
            self._started_external = False
            return
        self._server.stop()

    def is_running(self) -> bool:
        """Return True if the embedding server is running."""
        if self._external_base_url is not None:
            return self._started_external
        return self._server.is_running()

    def supports_vision(self) -> bool:
        """Return False because llama-server embedding endpoint encodes text only."""
        return False

    def embed_query(self, text: str) -> list[float]:
        """Encode a query with profile.query_prefix and L2 normalization."""
        prefixed = f"{self._profile.query_prefix}{text}"
        vectors = self._request_embeddings([prefixed])
        return vectors[0]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        """Encode passages in bounded batches with profile.passage_prefix and L2 normalization."""
        if not texts:
            return []
        effective_batch = max(1, min(batch_size, self.preferred_batch_size))
        results: list[list[float]] = []
        for idx in range(0, len(texts), effective_batch):
            slice_texts = texts[idx : idx + effective_batch]
            batch = [f"{self._profile.passage_prefix}{item}" for item in slice_texts]
            results.extend(self._request_embeddings(batch))
        return results

    def embed_multimodal(
        self,
        items: Sequence[models.MultimodalEmbedInput],
        batch_size: int = 8,
    ) -> list[list[float]]:
        """Fallback to pure text passage encoding for multimodal inputs."""
        if not items:
            return []
        return self.embed_documents([item.text for item in items], batch_size=batch_size)

    def _get_client(self, base_url: str) -> httpx.Client:
        stale_client: httpx.Client | None = None
        with self._client_lock:
            if (
                self._client is not None
                and self._client_base_url == base_url
                and not self._client.is_closed
            ):
                return self._client
            stale_client = self._client
            timeout = httpx.Timeout(
                self._emb_cfg.http_request_timeout_s,
                connect=self._emb_cfg.http_connect_timeout_s,
            )
            client_kwargs: dict[str, Any] = {"timeout": timeout}
            if self._http_transport is not None:
                client_kwargs["transport"] = self._http_transport
            self._client = httpx.Client(**client_kwargs)
            self._client_base_url = base_url
            client = self._client
        if stale_client is not None:
            with contextlib.suppress(Exception):
                stale_client.close()
        return client

    def _close_client(self) -> None:
        with self._client_lock:
            client = self._client
            self._client = None
            self._client_base_url = None
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()

    def _request_embeddings(self, inputs: Sequence[str]) -> list[list[float]]:
        base_url = self._external_base_url or self._server.base_url
        if not base_url:
            raise RuntimeError(self._emb_cfg.not_started_msg)

        client = self._get_client(base_url)
        url = f"{base_url}{self._emb_cfg.embeddings_endpoint}"
        return self._post_batch_resilient(client, url, list(inputs))

    def _post_batch_resilient(
        self,
        client: httpx.Client,
        url: str,
        inputs: list[str],
    ) -> list[list[float]]:
        """Post an embedding batch, bisecting on 400/500 or trimming an oversized single input."""
        try:
            return self._post_once(client, url, inputs)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status not in (400, 413, 500):
                raise
            if len(inputs) > 1:
                mid = len(inputs) // 2
                left = self._post_batch_resilient(client, url, inputs[:mid])
                right = self._post_batch_resilient(client, url, inputs[mid:])
                return left + right
            # Single input still failed (e.g. dense symbols/numbers exceeding n_ubatch/n_ctx):
            # progressively trim up to 4 times so indexing never aborts on one outlier chunk.
            text = inputs[0]
            for _ in range(4):
                if len(text) <= 256:
                    break
                text = text[: int(len(text) * 0.72)].rstrip()
                try:
                    return self._post_once(client, url, [text])
                except httpx.HTTPStatusError as retry_exc:
                    if retry_exc.response.status_code not in (400, 413, 500):
                        raise
            detail = exc.response.text.strip()[:300]
            raise RuntimeError(
                f"Ошибка эмбеддинга (HTTP {status}): {detail or str(exc)}"
            ) from exc

    def _post_once(
        self,
        client: httpx.Client,
        url: str,
        inputs: list[str],
    ) -> list[list[float]]:
        payload: dict[str, Any] = {
            "input": inputs,
            "encoding_format": self._emb_cfg.encoding_format,
        }
        response = client.post(url, json=payload)
        response.raise_for_status()
        body = response.json()

        data_items = sorted(body.get("data", []), key=lambda item: int(item.get("index", 0)))
        if len(data_items) != len(inputs):
            raise RuntimeError(
                f"Ожидалось {len(inputs)} эмбеддингов от сервера, получено {len(data_items)}."
            )
        return [l2_normalize(item["embedding"]) for item in data_items]
