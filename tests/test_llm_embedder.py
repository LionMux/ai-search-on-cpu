"""Tests for LlamaServerEmbedding, FastEmbedOnnx, LlamaServerLLM, Hardware, Trace."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import httpx
import pytest

from aisearch.adapters import config as adapters_config
from aisearch.adapters.embeddings import fastembed_onnx, llama_embedder
from aisearch.adapters.llm import llama_server
from aisearch.adapters.system import win_hardware
from aisearch.adapters.telemetry import trace_logger
from aisearch.domain import models


def test_embeddinggemma_rejects_fp16_quantizations() -> None:
    for bad_quant, bad_file in [("FP16", "embeddinggemma-2-FP16.gguf"), ("F16", "emb-F16.gguf")]:
        profile = models.EmbeddingProfile(
            model_id="embeddinggemma-2-fp16",
            display_name="EmbeddingGemma 2 FP16",
            dimension=768,
            max_tokens=8192,
            model_profile=models.ModelProfile(
                model_id="embeddinggemma-2-fp16",
                display_name="EmbeddingGemma 2 FP16",
                role=models.ModelRole.EMBEDDING,
                repo_id="unsloth/embeddinggemma-2-GGUF",
                filename=bad_file,
                quantization=bad_quant,
                estimated_ram_mb=600,
                estimated_disk_mb=600,
            ),
        )
        with pytest.raises(llama_embedder.ForbiddenQuantizationError):
            llama_embedder.LlamaServerEmbeddingProvider(profile)


def test_llama_embedder_applies_prefixes_and_l2_normalization() -> None:
    captured_inputs: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode("utf-8"))
        assert body["encoding_format"] == "float"
        captured_inputs.append(body["input"])
        data = [
            {"index": i, "embedding": [3.0, 4.0]}
            for i in range(len(body["input"]))
        ]
        return httpx.Response(200, json={"data": data})

    profile = models.EmbeddingProfile(
        model_id="custom-gguf-emb",
        display_name="Custom",
        dimension=2,
        max_tokens=512,
        query_prefix="q: ",
        passage_prefix="p: ",
        is_calibrated=False,
    )
    provider = llama_embedder.LlamaServerEmbeddingProvider(
        embedding_profile=profile,
        external_base_url="http://127.0.0.1:9999",
        http_transport=httpx.MockTransport(handler),
    )
    provider.start()
    q_vec = provider.embed_query("бюджет")
    d_vecs = provider.embed_documents(["строка 1", "строка 2"])

    assert captured_inputs[0] == ["q: бюджет"]
    assert captured_inputs[1] == ["p: строка 1", "p: строка 2"]
    assert pytest.approx(q_vec[0], rel=1e-5) == 0.6
    assert pytest.approx(q_vec[1], rel=1e-5) == 0.8
    assert len(d_vecs) == 2


def test_fastembed_onnx_enforces_e5_prefixes_and_normalizes() -> None:
    seen_texts: list[str] = []

    class _FakeTextEmbedding:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def embed(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            seen_texts.extend(texts)
            return [[0.0, 5.0] for _ in texts]

    raw_profile = models.EmbeddingProfile(
        model_id="intfloat/multilingual-e5-small",
        display_name="E5 Small",
        dimension=2,
        max_tokens=512,
        query_prefix="",
        passage_prefix="",
    )
    provider = fastembed_onnx.FastEmbedOnnxProvider(
        raw_profile,
        text_embedding_cls=_FakeTextEmbedding,
    )
    assert provider.profile.query_prefix == "query: "
    assert provider.profile.passage_prefix == "passage: "

    q_vec = provider.embed_query("налог")
    d_vecs = provider.embed_documents(["документ"])
    assert seen_texts == ["query: налог", "passage: документ"]
    assert q_vec == [0.0, 1.0]
    assert d_vecs == [[0.0, 1.0]]


def test_llama_server_sse_streaming_and_thinking_suppression() -> None:
    sse_body = (
        'data: {"choices": [{"delta": {"content": "Ответ "}, "finish_reason": null}]}\n\n'
        'data: {"choices": [{"delta": {"content": "[1]."}, "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": 12, "completion_tokens": 4}}\n\n'
        "data: [DONE]\n\n"
    )
    captured_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    provider = llama_server.LlamaServerLLMProvider(
        external_base_url="http://127.0.0.1:9998",
        http_transport=httpx.MockTransport(handler),
    )
    model = models.ModelProfile(
        model_id="gemma-4-e4b",
        display_name="Gemma 4 E4B",
        role=models.ModelRole.LLM,
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filename="gemma-4-E4B-it-Q4_K_M.gguf",
        quantization="Q4_K_M",
        estimated_ram_mb=5000,
        estimated_disk_mb=4800,
        suppress_thinking=True,
    )
    provider.start(model, models.LLMRuntimeConfig())
    deltas = list(
        provider.stream_generate(
            [models.ChatMessage(role="user", content="Тест")],
            models.GenerationConfig(temperature=0.05, suppress_thinking=True),
            models.CancelToken(),
        )
    )

    assert "".join(d.text for d in deltas) == "Ответ [1]."
    assert deltas[-1].is_finished is True
    kwargs_sent = captured_payloads[0]["chat_template_kwargs"]
    assert isinstance(kwargs_sent, dict)
    assert kwargs_sent.get("enable_thinking") is False


def test_win_hardware_probe_and_trace_logger_redacts_secrets(tmp_path: Path) -> None:
    probe = win_hardware.WindowsHardwareProbe()
    hw = probe.probe(tmp_path)
    assert hw.total_ram_mb > 0
    assert hw.physical_cores >= 1
    assert hw.free_disk_mb > 0

    t_cfg = adapters_config.TelemetryConfig(traces_dir=tmp_path, max_file_bytes=4096)
    logger = trace_logger.JsonlTraceLogger(t_cfg)
    trace = models.QueryTrace(
        trace_id="tr-secret-1",
        timestamp=datetime.now(),
        workspace_id="ws-1",
        query="Bearer supersecrettoken123 and hf_AbCdEfGhIjKlMnOpQr",
        active_source_ids=("src-1",),
        coverage=models.CoverageMetadata(1, 1, True),
        embedding_model_id="emb-1",
        llm_model_id="llm-1",
        is_calibrated=True,
        abstention_decision=models.AbstentionDecision.ANSWER,
        max_dense_score=0.85,
        hard_reject_threshold=0.35,
        answer_floor_threshold=0.52,
        top_candidates=(),
        verification_result=None,
    )
    logger.log_query_trace(trace)
    logger.log_ingestion_audit("ws-1", "src-1", "ok", {"hf_token": "hf_RealTokenValue12345"})

    raw_text = (tmp_path / t_cfg.trace_filename).read_text(encoding="utf-8")
    audit_text = (tmp_path / t_cfg.audit_filename).read_text(encoding="utf-8")
    assert "hf_AbCdEfGhIjKlMnOpQr" not in raw_text
    assert "supersecrettoken123" not in raw_text
    assert "hf_RealTokenValue12345" not in audit_text
    loaded = logger.get_query_trace("tr-secret-1")
    assert loaded is not None
    assert "[REDACTED]" in loaded.query


def test_llama_embedder_bisects_batch_on_http_500() -> None:
    """When /v1/embeddings returns 500 on a large batch, provider bisects and succeeds."""
    import json

    calls: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        calls.append(len(inputs))
        if len(inputs) > 2:
            return httpx.Response(500, text="input batch too large")
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0, 0.0, 0.0]}
                    for idx in range(len(inputs))
                ]
            },
        )

    profile = models.EmbeddingProfile(
        model_id="emb-test",
        display_name="Emb Test",
        dimension=4,
        max_tokens=2048,
    )
    provider = llama_embedder.LlamaServerEmbeddingProvider(
        embedding_profile=profile,
        external_base_url="http://127.0.0.1:9999",
        http_transport=httpx.MockTransport(_handler),
    )
    provider.start()
    vecs = provider.embed_documents(["a", "b", "c", "d"], batch_size=4)
    assert len(vecs) == 4
    assert calls == [4, 2, 2]


def test_llama_embedder_preferred_batch_size_and_keepalive_client_lifecycle() -> None:
    import json
    from concurrent.futures import ThreadPoolExecutor

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [3.0, 4.0]}
                    for idx in range(len(inputs))
                ]
            },
        )

    profile = models.EmbeddingProfile(
        model_id="emb-keepalive",
        display_name="Emb KeepAlive",
        dimension=2,
        max_tokens=2048,
    )
    emb_cfg = adapters_config.emb_config.EmbeddingsAdapterConfig(default_batch_size=12)
    provider = llama_embedder.LlamaServerEmbeddingProvider(
        embedding_profile=profile,
        emb_cfg=emb_cfg,
        external_base_url="http://127.0.0.1:9991",
        http_transport=httpx.MockTransport(_handler),
    )
    assert provider.preferred_batch_size == 12

    # Lazy client creation
    assert provider._client is None
    provider.start()
    assert provider._client is None

    # Thread-safe reuse of a single keep-alive httpx.Client
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda i: provider.embed_query(f"q{i}"), range(12)))
    assert len(results) == 12
    for vec in results:
        assert pytest.approx(vec[0], rel=1e-5) == 0.6
        assert pytest.approx(vec[1], rel=1e-5) == 0.8

    first_client = provider._client
    assert first_client is not None
    assert not first_client.is_closed

    provider.embed_documents(["doc1", "doc2"])
    assert provider._client is first_client

    # stop() closes and clears self._client even when external_base_url is set
    provider.stop()
    assert provider._client is None
    assert first_client.is_closed is True
    assert provider.is_running() is False

    # Recreates client after restart
    provider.start()
    provider.embed_query("after-restart")
    second_client = provider._client
    assert second_client is not None
    assert second_client is not first_client
    provider.stop()


def test_llama_embedder_recreates_client_when_base_url_changes() -> None:
    import json

    class _StubServerProcess:
        def __init__(self) -> None:
            self.base_url: str | None = "http://127.0.0.1:19001"
            self.active_model: models.ModelProfile | None = None
            self.stop_calls = 0

        def is_running(self) -> bool:
            return self.base_url is not None

        def start(self, model: models.ModelProfile, _cfg: models.LLMRuntimeConfig) -> None:
            self.active_model = model

        def stop(self) -> None:
            self.stop_calls += 1
            self.base_url = None

    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0]}
                    for idx in range(len(inputs))
                ]
            },
        )

    profile = models.EmbeddingProfile(
        model_id="emb-port-switch",
        display_name="Emb Port Switch",
        dimension=2,
        max_tokens=2048,
    )
    stub_srv = _StubServerProcess()
    provider = llama_embedder.LlamaServerEmbeddingProvider(
        embedding_profile=profile,
        process_manager=stub_srv,  # type: ignore[arg-type]
        http_transport=httpx.MockTransport(_handler),
    )

    provider.embed_query("first")
    client_1 = provider._client
    assert client_1 is not None
    assert not client_1.is_closed

    # Server restarts on a new port -> base_url changes -> old client closed, new created
    stub_srv.base_url = "http://127.0.0.1:19002"
    provider.embed_query("second")
    client_2 = provider._client
    assert client_2 is not None
    assert client_2 is not client_1
    assert client_1.is_closed is True
    assert not client_2.is_closed
    assert seen_urls == [
        "http://127.0.0.1:19001/v1/embeddings",
        "http://127.0.0.1:19002/v1/embeddings",
    ]

    provider.stop()
    assert provider._client is None
    assert client_2.is_closed is True
    assert stub_srv.stop_calls == 1
