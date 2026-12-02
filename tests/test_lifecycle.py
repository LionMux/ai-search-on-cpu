"""Tests for ModelLifecycleManager: EffectiveRAMBudget, phase locks, and Windows spawn OCR."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from aisearch.application import lifecycle
from aisearch.domain import models


def _spawn_echo_worker(value: str, delay_s: float = 0.0) -> str:
    """Top-level picklable worker function for Windows spawn ProcessPoolExecutor tests."""
    if delay_s > 0:
        time.sleep(delay_s)
    return f"ok:{value}"


class _FakeHardwareProbe:
    def __init__(self, total_ram_mb: int, available_ram_mb: int, free_disk_mb: int = 50000) -> None:
        self.total_ram_mb = total_ram_mb
        self.available_ram_mb = available_ram_mb
        self.free_disk_mb = free_disk_mb

    def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
        budget = max(0, min(self.available_ram_mb - 1500, self.total_ram_mb - 4000))
        return models.HardwareInfo(
            total_ram_mb=self.total_ram_mb,
            available_ram_mb=self.available_ram_mb,
            effective_ram_budget_mb=budget,
            physical_cores=6,
            logical_cores=12,
            has_avx=True,
            has_avx2=True,
            has_avx512=False,
            llama_avx2_compatible=True,
            onnx_avx2_compatible=True,
            free_disk_mb=self.free_disk_mb,
        )

    def check_compatibility(
        self,
        required_ram_mb: int,
        required_disk_mb: int,
        requires_avx2: bool,
        target_dir: Path | None = None,
    ) -> models.CompatibilityReport:
        info = self.probe(target_dir)
        ram_ok = required_ram_mb <= info.effective_ram_budget_mb
        return models.CompatibilityReport(
            is_compatible=ram_ok,
            ram_ok=ram_ok,
            avx2_ok=True,
            disk_ok=True,
            required_ram_mb=required_ram_mb,
            effective_ram_budget_mb=info.effective_ram_budget_mb,
            deficit_gb=round(max(0, required_ram_mb - info.effective_ram_budget_mb) / 1024.0, 2),
        )


class _FakeLLMProvider:
    def __init__(self) -> None:
        self.running = False
        self.model_id: str | None = None
        self.stop_calls = 0
        self.start_calls: list[str] = []

    def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
        self.running = True
        self.model_id = model.model_id
        self.start_calls.append(model.model_id)

    def stop(self) -> None:
        self.running = False
        self.model_id = None
        self.stop_calls += 1

    def is_running(self) -> bool:
        return self.running

    def active_model_id(self) -> str | None:
        return self.model_id

    def stream_generate(
        self,
        messages: Sequence[models.ChatMessage],
        gen_cfg: models.GenerationConfig,
        cancel: models.CancelToken,
    ) -> Iterator[models.TokenDelta]:
        yield models.TokenDelta(text="ok", is_finished=True)


class _FakeEmbedder:
    def __init__(self, model_id: str, ram_mb: int) -> None:
        self._profile = models.EmbeddingProfile(
            model_id=model_id,
            display_name=model_id,
            dimension=768,
            max_tokens=512,
            model_profile=models.ModelProfile(
                model_id=model_id,
                display_name=model_id,
                role=models.ModelRole.EMBEDDING,
                repo_id="org/repo",
                filename="emb.gguf",
                quantization="Q8_0",
                estimated_ram_mb=ram_mb,
                estimated_disk_mb=300,
            ),
        )
        self.started = False
        self.stop_calls = 0

    @property
    def profile(self) -> models.EmbeddingProfile:
        return self._profile

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False
        self.stop_calls += 1

    def embed_query(self, text: str) -> list[float]:
        return [1.0]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        return [[1.0] for _ in texts]


def _llm_profile(model_id: str, ram_mb: int) -> models.ModelProfile:
    return models.ModelProfile(
        model_id=model_id,
        display_name=model_id,
        role=models.ModelRole.LLM,
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filename=f"{model_id}.gguf",
        quantization="Q4_K_M",
        estimated_ram_mb=ram_mb,
        estimated_disk_mb=4800,
    )


def test_effective_ram_budget_and_insufficient_ram_refusal() -> None:
    # 16 GB PC with 9000 MB free -> min(9000 - 1500, 16384 - 4000) = 7500 MB
    probe = _FakeHardwareProbe(total_ram_mb=16384, available_ram_mb=9000)
    mgr = lifecycle.DefaultModelLifecycleManager(hardware_probe=probe)
    assert mgr.effective_ram_budget_mb() == 7500
    assert mgr.is_low_ram_host() is True

    # Low free RAM (5000 MB -> budget 3500 MB) must refuse a 5400 MB LLM
    tight_probe = _FakeHardwareProbe(total_ram_mb=16384, available_ram_mb=5000)
    tight_llm = _FakeLLMProvider()
    tight_mgr = lifecycle.DefaultModelLifecycleManager(tight_probe, tight_llm)
    with pytest.raises(lifecycle.InsufficientRAMError) as exc_info:
        tight_mgr.ensure_llm_ready(_llm_profile("gemma-4-e4b", 5400), models.LLMRuntimeConfig())
    assert exc_info.value.budget_mb == 3500
    assert exc_info.value.required_mb == 5400
    assert not tight_llm.is_running()


def test_phase_locking_and_low_ram_stops_llm_before_indexing() -> None:
    probe = _FakeHardwareProbe(total_ram_mb=16384, available_ram_mb=10000)
    llm = _FakeLLMProvider()
    mgr = lifecycle.DefaultModelLifecycleManager(probe, llm)

    mgr.ensure_llm_ready(_llm_profile("gemma-4-e4b", 5400), models.LLMRuntimeConfig())
    assert llm.is_running()

    mgr.enter_phase(models.Phase.CHAT)
    with pytest.raises(lifecycle.PhaseConflictError):
        mgr.enter_phase(models.Phase.INDEXING)
    mgr.release_phase(models.Phase.CHAT)
    assert mgr.current_phase() == models.Phase.IDLE

    # Entering INDEXING on 16 GB host synchronously stops running llama-server.exe
    mgr.enter_phase(models.Phase.INDEXING)
    assert llm.is_running() is False
    assert llm.stop_calls == 1

    # CHAT can preempt active INDEXING (pausing background indexing), then restore INDEXING
    mgr.enter_phase(models.Phase.CHAT, required_ram_mb=5400)
    assert mgr.current_phase() == models.Phase.CHAT
    mgr.release_phase(models.Phase.CHAT)
    assert mgr.current_phase() == models.Phase.INDEXING

    mgr.release_phase(models.Phase.INDEXING)
    assert mgr.current_phase() == models.Phase.IDLE


def test_model_switching_and_stop_all() -> None:
    probe = _FakeHardwareProbe(total_ram_mb=32768, available_ram_mb=24000)
    llm = _FakeLLMProvider()
    mgr = lifecycle.DefaultModelLifecycleManager(probe, llm)
    assert mgr.is_low_ram_host() is False

    p1 = _llm_profile("gemma-4-e2b", 3200)
    p2 = _llm_profile("gemma-4-e4b", 5400)
    mgr.ensure_llm_ready(p1, models.LLMRuntimeConfig())
    # Re-ensuring the same active model should not restart it
    mgr.ensure_llm_ready(p1, models.LLMRuntimeConfig())
    assert llm.start_calls == ["gemma-4-e2b"]

    # Switching to another LLM stops previous one first
    mgr.ensure_llm_ready(p2, models.LLMRuntimeConfig())
    assert llm.stop_calls == 1
    assert llm.active_model_id() == "gemma-4-e4b"

    emb1 = _FakeEmbedder("emb-1", 400)
    emb2 = _FakeEmbedder("emb-2", 500)
    mgr.ensure_embedder_ready(emb1)
    assert emb1.started
    mgr.ensure_embedder_ready(emb2)
    assert emb1.stop_calls == 1
    assert emb2.started

    mgr.stop_all()
    assert not llm.is_running()
    assert emb2.stop_calls == 1
    assert mgr.current_phase() == models.Phase.IDLE


def test_run_isolated_ocr_spawn_success_and_cancellation() -> None:
    probe = _FakeHardwareProbe(total_ram_mb=16384, available_ram_mb=11000)
    llm = _FakeLLMProvider()
    mgr = lifecycle.DefaultModelLifecycleManager(probe, llm)
    mgr.ensure_llm_ready(_llm_profile("gemma-4-e2b", 3200), models.LLMRuntimeConfig())

    res = mgr.run_isolated_ocr(_spawn_echo_worker, "page1", timeout_s=15.0)
    assert res == "ok:page1"
    # On 16 GB host isolated OCR must have stopped running LLM first
    assert llm.is_running() is False

    cancelled = models.CancelToken()
    cancelled.cancel()
    with pytest.raises(models.OperationCancelledError):
        mgr.run_isolated_ocr(_spawn_echo_worker, "page2", cancel=cancelled)


class _RuntimeAwareFakeLLMProvider(_FakeLLMProvider):
    def __init__(self) -> None:
        super().__init__()
        self.runtime_cfg: models.LLMRuntimeConfig | None = None
        self.started_cfgs: list[models.LLMRuntimeConfig] = []

    def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
        super().start(model, runtime_cfg)
        self.runtime_cfg = runtime_cfg
        self.started_cfgs.append(runtime_cfg)

    def stop(self) -> None:
        super().stop()
        self.runtime_cfg = None

    def active_runtime_config(self) -> models.LLMRuntimeConfig | None:
        return self.runtime_cfg


def test_ensure_llm_ready_restarts_only_when_n_ctx_changes() -> None:
    probe = _FakeHardwareProbe(total_ram_mb=32768, available_ram_mb=24000)
    llm = _RuntimeAwareFakeLLMProvider()
    mgr = lifecycle.DefaultModelLifecycleManager(probe, llm)
    profile = _llm_profile("gemma-4-e4b", 5400)

    rt_4k = models.LLMRuntimeConfig(n_ctx=4096)
    rt_8k = models.LLMRuntimeConfig(n_ctx=8192)

    mgr.ensure_llm_ready(profile, rt_4k)
    assert llm.stop_calls == 0
    assert [c.n_ctx for c in llm.started_cfgs] == [4096]

    # Same n_ctx -> no restart
    mgr.ensure_llm_ready(profile, models.LLMRuntimeConfig(n_ctx=4096))
    assert llm.stop_calls == 0
    assert len(llm.started_cfgs) == 1

    # Different n_ctx -> stops and restarts with updated runtime_cfg
    mgr.ensure_llm_ready(profile, rt_8k)
    assert llm.stop_calls == 1
    assert [c.n_ctx for c in llm.started_cfgs] == [4096, 8192]

    # restart_llm_if_n_ctx_changed returns False when unchanged, True when changed
    assert mgr.restart_llm_if_n_ctx_changed(profile, models.LLMRuntimeConfig(n_ctx=8192)) is False
    assert mgr.restart_llm_if_n_ctx_changed(profile, models.LLMRuntimeConfig(n_ctx=6144)) is True
    assert llm.stop_calls == 2
    assert llm.started_cfgs[-1].n_ctx == 6144

    # Non-aware _FakeLLMProvider keeps working without restarts on same model
    legacy_llm = _FakeLLMProvider()
    legacy_mgr = lifecycle.DefaultModelLifecycleManager(probe, legacy_llm)
    legacy_mgr.ensure_llm_ready(profile, rt_4k)
    legacy_mgr.ensure_llm_ready(profile, rt_8k)
    assert legacy_llm.stop_calls == 0
    assert legacy_mgr.restart_llm_if_n_ctx_changed(profile, rt_8k) is False
