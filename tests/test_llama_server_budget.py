"""Tests for Level-1 native llama-server reasoning budget forcing and SSE finish_reason."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from aisearch.adapters import config as adapters_config
from aisearch.adapters.llm import config as llm_config
from aisearch.adapters.llm import llama_server
from aisearch.application import lifecycle, model_manager
from aisearch.core import config as core_config
from aisearch.domain import models


def _sample_llm_profile(
    gguf_path: Path,
    suppress_thinking: bool = True,
) -> models.ModelProfile:
    return models.ModelProfile(
        model_id="gemma-4-test",
        display_name="Gemma 4 Test",
        role=models.ModelRole.LLM,
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filename=gguf_path.name,
        quantization="Q4_K_M",
        estimated_ram_mb=5400,
        estimated_disk_mb=4800,
        suppress_thinking=suppress_thinking,
        local_path=gguf_path,
    )


def test_build_command_adds_reasoning_budget_flags_for_llm(tmp_path: Path) -> None:
    mgr = llama_server.LlamaServerProcess()
    binary = tmp_path / "llama-server.exe"
    gguf = tmp_path / "model.gguf"
    model = _sample_llm_profile(gguf)

    default_msg = llm_config.DEFAULT_LLAMA_SERVER_CONFIG.default_reasoning_budget_message
    cfg_with_msg = models.LLMRuntimeConfig(
        reasoning_budget=512,
        reasoning_budget_message=default_msg,
    )
    cmd = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8080,
        threads=4,
        model=model,
        runtime_cfg=cfg_with_msg,
    )
    assert "--reasoning-budget" in cmd
    assert cmd[cmd.index("--reasoning-budget") + 1] == "512"
    assert "--reasoning-budget-message" in cmd
    assert (
        cmd[cmd.index("--reasoning-budget-message") + 1]
        == llm_config.DEFAULT_LLAMA_SERVER_CONFIG.default_reasoning_budget_message
    )

    cfg_no_msg = models.LLMRuntimeConfig(reasoning_budget=256, reasoning_budget_message="")
    cmd_no_msg = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8081,
        threads=4,
        model=model,
        runtime_cfg=cfg_no_msg,
    )
    assert cmd_no_msg[cmd_no_msg.index("--reasoning-budget") + 1] == "256"
    assert "--reasoning-budget-message" not in cmd_no_msg

    for disabled_budget in (-1, 0):
        cfg_disabled = models.LLMRuntimeConfig(
            reasoning_budget=disabled_budget,
            reasoning_budget_message="should not be emitted",
        )
        cmd_disabled = mgr._build_command(
            binary_path=binary,
            model_path=gguf,
            host="127.0.0.1",
            port=8082,
            threads=4,
            model=model,
            runtime_cfg=cfg_disabled,
        )
        assert "--reasoning-budget" not in cmd_disabled
        assert "--reasoning-budget-message" not in cmd_disabled


def test_build_command_omits_reasoning_budget_for_embedding_server(tmp_path: Path) -> None:
    mgr = llama_server.LlamaServerProcess()
    binary = tmp_path / "llama-server.exe"
    gguf = tmp_path / "emb.gguf"
    model = _sample_llm_profile(gguf)

    emb_cfg = models.LLMRuntimeConfig(
        is_embedding_server=True,
        reasoning_budget=512,
        reasoning_budget_message="must be ignored for embedder",
    )
    cmd = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8083,
        threads=4,
        model=model,
        runtime_cfg=emb_cfg,
    )
    assert "--embedding" in cmd
    assert "--reasoning-budget" not in cmd
    assert "--reasoning-budget-message" not in cmd
    assert "--parallel" in cmd
    assert cmd[cmd.index("--parallel") + 1] == "1"


def test_embedding_server_batch_ubatch_and_parallel_invariant(tmp_path: Path) -> None:
    default_cfg = llm_config.DEFAULT_LLAMA_SERVER_CONFIG
    assert default_cfg.embedding_ubatch_size >= 1024
    assert default_cfg.embedding_parallel_slots == 1

    binary = tmp_path / "llama-server.exe"
    gguf = tmp_path / "emb.gguf"
    model = _sample_llm_profile(gguf)

    # Default config with n_ctx=4096 -> 4096 >= 1024 >= 1024
    mgr_default = llama_server.LlamaServerProcess()
    cmd_default = mgr_default._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8084,
        threads=4,
        model=model,
        runtime_cfg=models.LLMRuntimeConfig(is_embedding_server=True, n_ctx=4096),
    )
    ctx_def = int(cmd_default[cmd_default.index("--ctx-size") + 1])
    b_def = int(cmd_default[cmd_default.index("-b") + 1])
    ub_def = int(cmd_default[cmd_default.index("-ub") + 1])
    assert ctx_def >= b_def >= ub_def
    assert ub_def == default_cfg.embedding_ubatch_size
    assert cmd_default[cmd_default.index("--parallel") + 1] == "1"

    # Small n_ctx (512) clamps both -b and -ub to 512, preserving n_ctx >= n_batch >= n_ubatch
    cmd_small = mgr_default._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8085,
        threads=4,
        model=model,
        runtime_cfg=models.LLMRuntimeConfig(is_embedding_server=True, n_ctx=512),
    )
    ctx_sm = int(cmd_small[cmd_small.index("--ctx-size") + 1])
    b_sm = int(cmd_small[cmd_small.index("-b") + 1])
    ub_sm = int(cmd_small[cmd_small.index("-ub") + 1])
    assert (ctx_sm, b_sm, ub_sm) == (512, 512, 512)

    # Large embedding_ubatch_size (2048 > default_batch_size 1024) bumps -b to preserve b >= ub
    custom_cfg = llm_config.LlamaServerConfig(
        default_batch_size=1024,
        embedding_ubatch_size=2048,
        embedding_parallel_slots=3,
    )
    mgr_custom = llama_server.LlamaServerProcess(server_cfg=custom_cfg)
    cmd_custom = mgr_custom._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8086,
        threads=4,
        model=model,
        runtime_cfg=models.LLMRuntimeConfig(is_embedding_server=True, n_ctx=4096),
    )
    ctx_cu = int(cmd_custom[cmd_custom.index("--ctx-size") + 1])
    b_cu = int(cmd_custom[cmd_custom.index("-b") + 1])
    ub_cu = int(cmd_custom[cmd_custom.index("-ub") + 1])
    assert ctx_cu >= b_cu >= ub_cu
    assert (ctx_cu, b_cu, ub_cu) == (4096, 2048, 2048)
    assert cmd_custom[cmd_custom.index("--parallel") + 1] == "3"


def test_model_manager_propagates_reasoning_budget_only_for_llm(tmp_path: Path) -> None:
    core_cfg = core_config.CoreConfig(paths=core_config.CorePathsConfig.from_root(tmp_path))
    adapters_cfg = adapters_config.AdaptersConfig.from_core(core_cfg)

    class _Probe:
        def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
            return models.HardwareInfo(
                16384, 12000, 10000, 4, 8, True, True, False, True, True, 50000
            )

        def check_compatibility(
            self,
            required_ram_mb: int,
            required_disk_mb: int,
            requires_avx2: bool,
            target_dir: Path | None = None,
        ) -> models.CompatibilityReport:
            return models.CompatibilityReport(True, True, True, True, required_ram_mb, 10000, 0.0)

    class _NoopDL:
        def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
            return "owner/repo", None

        def list_gguf_files(
            self, repo_id: str, hf_token: str | None = None
        ) -> list[models.HFRepoFile]:
            return []

        def download_model(self, *args: Any, **kwargs: Any) -> Path:
            return tmp_path / "m.gguf"

    probe = _Probe()
    svc = model_manager.ModelManagerService(
        adapters_cfg=adapters_cfg,
        hardware_probe=probe,
        downloader=_NoopDL(),
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe),
    )

    llm_rt = svc.build_llm_runtime_config(svc.get_llm_profile("gemma-4-e4b-q4_k_m"))
    assert llm_rt.is_embedding_server is False
    assert llm_rt.n_ctx == adapters_cfg.llama_server.default_n_ctx
    assert llm_rt.reasoning_budget == adapters_cfg.llama_server.default_reasoning_budget
    assert (
        llm_rt.reasoning_budget_message
        == adapters_cfg.llama_server.default_reasoning_budget_message
    )

    emb_rt = svc.build_embedding_runtime_config(svc.get_embedding_profile("embeddinggemma-2-q8_0"))
    assert emb_rt.is_embedding_server is True
    assert emb_rt.reasoning_budget == -1
    assert emb_rt.reasoning_budget_message == ""


def test_stream_generate_preserves_length_finish_reason_across_done() -> None:
    sse_body = (
        'data: {"choices": [{"delta": {"reasoning_content": "План"}, "finish_reason": null}]}\n\n'
        'data: {"choices": [{"delta": {"content": "Часть "}, "finish_reason": null}]}\n\n'
        'data: {"choices": [{"delta": {"content": "ответа"}, "finish_reason": null}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}\n\n'
        "data: [DONE]\n\n"
    )
    provider = llama_server.LlamaServerLLMProvider(
        external_base_url="http://127.0.0.1:9997",
        http_transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, content=sse_body.encode("utf-8"))
        ),
    )
    provider.start(_sample_llm_profile(Path("model.gguf")), models.LLMRuntimeConfig())
    deltas = list(
        provider.stream_generate(
            [models.ChatMessage(role="user", content="Вопрос")],
            models.GenerationConfig(suppress_thinking=False),
            models.CancelToken(),
        )
    )

    assert "".join(d.text for d in deltas) == "Часть ответа"
    assert "".join(d.reasoning_text for d in deltas) == "План"
    assert deltas[-1].is_finished is True
    assert deltas[-1].finish_reason == "length"
    assert all(d.finish_reason != "stop" for d in deltas)


def test_stream_generate_preserves_length_across_trailing_usage_and_done() -> None:
    sse_body = (
        'data: {"choices": [{"delta": {"content": "Обрыв"}, "finish_reason": "length"}]}\n\n'
        'data: {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 512}}\n\n'
        "data: [DONE]\n\n"
    )
    provider = llama_server.LlamaServerLLMProvider(
        external_base_url="http://127.0.0.1:9996",
        http_transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, content=sse_body.encode("utf-8"))
        ),
    )
    provider.start(_sample_llm_profile(Path("model.gguf")), models.LLMRuntimeConfig())
    deltas = list(
        provider.stream_generate(
            [models.ChatMessage(role="user", content="Вопрос")],
            models.GenerationConfig(suppress_thinking=True),
            models.CancelToken(),
        )
    )

    assert deltas[-1].is_finished is True
    assert deltas[-1].finish_reason == "length"
    assert deltas[-1].completion_tokens == 512
    assert all(d.finish_reason != "stop" for d in deltas)


def test_stream_generate_emits_stop_on_done_without_prior_finish() -> None:
    sse_body = (
        'data: {"choices": [{"delta": {"content": "Ок"}, "finish_reason": null}]}\n\n'
        "data: [DONE]\n\n"
    )
    provider = llama_server.LlamaServerLLMProvider(
        external_base_url="http://127.0.0.1:9995",
        http_transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, content=sse_body.encode("utf-8"))
        ),
    )
    provider.start(_sample_llm_profile(Path("model.gguf")), models.LLMRuntimeConfig())
    deltas = list(
        provider.stream_generate(
            [models.ChatMessage(role="user", content="Тест")],
            models.GenerationConfig(suppress_thinking=True),
            models.CancelToken(),
        )
    )

    assert "".join(d.text for d in deltas) == "Ок"
    assert deltas[-1].is_finished is True
    assert deltas[-1].finish_reason == "stop"


def test_stream_generate_payload_thinking_toggle_and_per_request_budget() -> None:
    captured: list[dict[str, Any]] = []
    sse_body = (
        'data: {"choices": [{"delta": {"content": "Ответ"}, "finish_reason": "stop"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    provider = llama_server.LlamaServerLLMProvider(
        external_base_url="http://127.0.0.1:9994",
        http_transport=httpx.MockTransport(_handler),
    )
    # Even when ModelProfile.suppress_thinking=False, gen_cfg.suppress_thinking=True wins.
    provider.start(
        _sample_llm_profile(Path("model.gguf"), suppress_thinking=False),
        models.LLMRuntimeConfig(),
    )

    list(
        provider.stream_generate(
            [models.ChatMessage(role="user", content="1")],
            models.GenerationConfig(suppress_thinking=True, reasoning_budget=256),
            models.CancelToken(),
        )
    )
    list(
        provider.stream_generate(
            [models.ChatMessage(role="user", content="2")],
            models.GenerationConfig(suppress_thinking=False, reasoning_budget=384),
            models.CancelToken(),
        )
    )
    list(
        provider.stream_generate(
            [models.ChatMessage(role="user", content="3")],
            models.GenerationConfig(suppress_thinking=False, reasoning_budget=None),
            models.CancelToken(),
        )
    )

    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}
    assert "reasoning_budget_tokens" not in captured[0]

    assert captured[1]["chat_template_kwargs"] == {"enable_thinking": True, "thinking": True}
    assert captured[1]["reasoning_budget_tokens"] == 384

    assert captured[2]["chat_template_kwargs"] == {"enable_thinking": True, "thinking": True}
    assert "reasoning_budget_tokens" not in captured[2]


def test_active_runtime_config_and_explicit_n_ctx_on_16gb_host(tmp_path: Path) -> None:
    core_cfg = core_config.CoreConfig(paths=core_config.CorePathsConfig.from_root(tmp_path))
    adapters_cfg = adapters_config.AdaptersConfig.from_core(core_cfg)

    class _Probe16GB:
        def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
            _ = target_dir
            return models.HardwareInfo(
                16384, 12000, 10000, 6, 12, True, True, False, True, True, 50000
            )

        def check_compatibility(
            self,
            required_ram_mb: int,
            required_disk_mb: int,
            requires_avx2: bool,
            target_dir: Path | None = None,
        ) -> models.CompatibilityReport:
            _ = (required_disk_mb, requires_avx2, target_dir)
            return models.CompatibilityReport(True, True, True, True, required_ram_mb, 10000, 0.0)

    class _NoopDL:
        def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
            return "owner/repo", None

        def list_gguf_files(
            self, repo_id: str, hf_token: str | None = None
        ) -> list[models.HFRepoFile]:
            return []

        def download_model(self, *args: Any, **kwargs: Any) -> Path:
            return tmp_path / "m.gguf"

    probe = _Probe16GB()
    svc = model_manager.ModelManagerService(
        adapters_cfg=adapters_cfg,
        hardware_probe=probe,
        downloader=_NoopDL(),
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe),
    )
    profile = svc.get_llm_profile("gemma-4-e4b-q4_k_m")
    # Default (n_ctx=None) clamps on 16GB host; explicit n_ctx=8192 is preserved
    rt_default = svc.build_llm_runtime_config(profile)
    assert rt_default.n_ctx == adapters_cfg.llama_server.default_n_ctx
    rt_explicit = svc.build_llm_runtime_config(profile, n_ctx=8192, reasoning_budget=256)
    assert rt_explicit.n_ctx == 8192
    assert rt_explicit.reasoning_budget == 256

    provider = llama_server.LlamaServerLLMProvider(external_base_url="http://127.0.0.1:9993")
    assert provider.active_runtime_config() is None
    provider.start(profile, rt_explicit)
    active = provider.active_runtime_config()
    assert active is not None
    assert active.n_ctx == 8192
    provider.stop()
    assert provider.active_runtime_config() is None
