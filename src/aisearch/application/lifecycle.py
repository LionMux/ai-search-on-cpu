"""Execution phase lock, RAM budget gating, and Windows spawn OCR worker lifecycle."""

from __future__ import annotations

import contextlib
import multiprocessing
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, TypeVar

from aisearch.application import config
from aisearch.domain import models
from aisearch.ports import interfaces

_T = TypeVar("_T")


class InsufficientRAMError(RuntimeError):
    """Raised when required model RAM exceeds EffectiveRAMBudget on Windows."""

    def __init__(self, required_mb: int, budget_mb: int, message: str) -> None:
        super().__init__(message)
        self.required_mb = required_mb
        self.budget_mb = budget_mb
        self.deficit_gb = round(max(0, required_mb - budget_mb) / 1024.0, 2)


class PhaseConflictError(RuntimeError):
    """Raised when an incompatible execution phase is already locked."""


class DefaultModelLifecycleManager:
    """Implements ModelLifecycleManager with strict RAM budgeting and Windows spawn OCR."""

    def __init__(
        self,
        hardware_probe: interfaces.HardwareProbe,
        llm_provider: interfaces.LLMProvider | None = None,
        lifecycle_cfg: config.LifecycleConfig = config.DEFAULT_APPLICATION_CONFIG.lifecycle,
    ) -> None:
        self._probe = hardware_probe
        self._llm = llm_provider
        self._cfg = lifecycle_cfg
        self._lock = threading.RLock()
        self._phase = models.Phase.IDLE
        self._indexing_active = False
        self._chat_active = False
        self._chat_idle_event = threading.Event()
        self._chat_idle_event.set()
        self._active_embedder: interfaces.EmbeddingProvider | None = None
        self._ocr_executor: ProcessPoolExecutor | None = None
        self._session_ocr_executor: ProcessPoolExecutor | None = None
        self._session_ocr_workers: int = 1

    @property
    def ocr_page_timeout_s(self) -> float:
        """Return per-page timeout for isolated Windows spawn OCR."""
        return self._cfg.ocr_page_timeout_s

    def current_phase(self) -> models.Phase:
        """Return the currently active execution phase."""
        with self._lock:
            return self._phase

    def effective_ram_budget_mb(self) -> int:
        """Compute min(available_ram_mb - 1500, total_ram_mb - 4000) safely."""
        hw = self._probe.probe()
        budget = min(
            hw.available_ram_mb - self._cfg.available_headroom_mb,
            hw.total_ram_mb - self._cfg.os_reserve_mb,
        )
        return max(0, budget)

    def is_low_ram_host(self) -> bool:
        """Return True when total physical RAM is below the 32 GB threshold (e.g., 16 GB PC)."""
        hw = self._probe.probe()
        return hw.total_ram_mb < self._cfg.high_ram_threshold_mb

    def enter_phase(self, phase: models.Phase, required_ram_mb: int = 0) -> None:
        """Acquire a lifecycle phase, allowing CHAT to preempt/pause ongoing INDEXING."""
        with self._lock:
            allow_chat_during_indexing = (
                phase == models.Phase.CHAT and self._phase == models.Phase.INDEXING
            )
            if self._phase not in (models.Phase.IDLE, phase) and not allow_chat_during_indexing:
                raise PhaseConflictError(
                    self._cfg.phase_conflict_msg.format(
                        requested=phase.value,
                        current=self._phase.value,
                    )
                )

            if phase == models.Phase.INDEXING and self.is_low_ram_host():
                # On 16 GB machines, stop llama-server.exe synchronously before heavy OCR/indexing
                self.stop_llm()

            if allow_chat_during_indexing and self.is_low_ram_host():
                # Reclaim OCR worker RAM on 16 GB hosts before launching LLM for chat
                self._shutdown_session_ocr_executor(force_kill=True)

            if required_ram_mb > 0:
                self._assert_ram_budget(required_ram_mb)

            if phase == models.Phase.INDEXING:
                self._indexing_active = True
            elif phase == models.Phase.CHAT:
                self._chat_active = True
                self._chat_idle_event.clear()

            self._phase = phase

    def release_phase(self, phase: models.Phase) -> None:
        """Release the specified phase lock and resume paused indexing if applicable."""
        with self._lock:
            if phase == models.Phase.INDEXING:
                self._indexing_active = False
            elif phase == models.Phase.CHAT:
                self._chat_active = False
                self._chat_idle_event.set()

            if self._phase == phase:
                if self._chat_active:
                    self._phase = models.Phase.CHAT
                elif self._indexing_active:
                    self._phase = models.Phase.INDEXING
                else:
                    self._phase = models.Phase.IDLE

    def wait_if_chat_active(self, cancel: models.CancelToken | None = None) -> None:
        """Pause background indexing workers cooperatively while an LLM chat response runs."""
        while not self._chat_idle_event.is_set():
            if cancel is not None:
                cancel.raise_if_cancelled()
            self._chat_idle_event.wait(timeout=0.2)

    @contextlib.contextmanager
    def ocr_pool_session(self, max_workers: int = 1) -> Iterator[None]:
        """Keep a reusable Windows spawn OCR pool open for the duration of indexing."""
        workers = max(1, int(max_workers))
        with self._lock:
            self._session_ocr_workers = workers
        try:
            yield
        finally:
            with self._lock:
                self._shutdown_session_ocr_executor(force_kill=True)
                self._session_ocr_workers = 1

    def cancel_ocr_pool(self) -> None:
        """Immediately terminate any active OCR worker processes on user cancellation."""
        with self._lock:
            self._shutdown_session_ocr_executor(force_kill=True)
            self._shutdown_ocr_executor(force_kill=True)

    def ensure_llm_ready(
        self,
        profile: models.ModelProfile,
        runtime_cfg: models.LLMRuntimeConfig,
    ) -> None:
        """Ensure llama-server.exe is running the requested LLM within EffectiveRAMBudget."""
        if self._llm is None:
            raise RuntimeError("LLMProvider не настроен в ModelLifecycleManager.")
        with self._lock:
            if self._llm.is_running() and self._llm.active_model_id() == profile.model_id:
                return
            if self._llm.is_running():
                self._llm.stop()

            self._assert_ram_budget(profile.estimated_ram_mb)
            self._llm.start(profile, runtime_cfg)

    def ensure_embedder_ready(self, embedder: interfaces.EmbeddingProvider) -> None:
        """Ensure the requested embedding provider is ready within EffectiveRAMBudget."""
        with self._lock:
            if self._active_embedder is not None and self._active_embedder is not embedder:
                with contextlib.suppress(Exception):
                    self._active_embedder.stop()
                self._active_embedder = None

            mp = embedder.profile.model_profile
            required_mb = mp.estimated_ram_mb if mp is not None else 0
            if required_mb > 0:
                self._assert_ram_budget(required_mb)

            embedder.start()
            self._active_embedder = embedder

    def stop_embedder(self) -> None:
        """Stop the active embedding provider if loaded."""
        with self._lock:
            if self._active_embedder is not None:
                with contextlib.suppress(Exception):
                    self._active_embedder.stop()
                self._active_embedder = None

    def stop_llm(self) -> None:
        """Synchronously stop the active LLM process and reclaim OS memory."""
        with self._lock:
            if self._llm is not None:
                with contextlib.suppress(Exception):
                    self._llm.stop()

    def stop_all(self) -> None:
        """Stop all managed model runtimes and OCR worker processes cleanly on shutdown."""
        with self._lock:
            self.stop_llm()
            self.stop_embedder()
            self._shutdown_session_ocr_executor(force_kill=True)
            self._shutdown_ocr_executor(force_kill=True)
            self._indexing_active = False
            self._chat_active = False
            self._chat_idle_event.set()
            self._phase = models.Phase.IDLE

    def run_isolated_ocr(
        self,
        worker_fn: Callable[..., _T],
        *args: Any,
        timeout_s: float | None = None,
        cancel: models.CancelToken | None = None,
    ) -> _T:
        """Execute a picklable OCR function in an isolated Windows spawn worker process."""
        if cancel is not None:
            cancel.raise_if_cancelled()

        self.wait_if_chat_active(cancel)

        if self.is_low_ram_host():
            self.stop_llm()

        effective_timeout = timeout_s or self._cfg.ocr_page_timeout_s
        use_session_pool = False
        with self._lock:
            if self._indexing_active:
                if self._session_ocr_executor is None:
                    mp_ctx = multiprocessing.get_context("spawn")
                    self._session_ocr_executor = ProcessPoolExecutor(
                        max_workers=self._session_ocr_workers,
                        mp_context=mp_ctx,
                    )
                executor = self._session_ocr_executor
                use_session_pool = True
            else:
                mp_ctx = multiprocessing.get_context("spawn")
                executor = ProcessPoolExecutor(
                    max_workers=self._cfg.ocr_worker_max_workers,
                    mp_context=mp_ctx,
                )
                self._ocr_executor = executor

        try:
            future = executor.submit(worker_fn, *args)
            while True:
                if cancel is not None and cancel.is_cancelled():
                    self._terminate_executor_processes(executor)
                    if use_session_pool:
                        with self._lock:
                            if self._session_ocr_executor is executor:
                                self._session_ocr_executor = None
                        executor.shutdown(wait=False, cancel_futures=True)
                    raise models.OperationCancelledError("OCR отменён пользователем.")
                try:
                    return future.result(timeout=min(0.5, effective_timeout))
                except FuturesTimeoutError:
                    effective_timeout -= 0.5
                    if effective_timeout <= 0:
                        self._terminate_executor_processes(executor)
                        raise TimeoutError(
                            f"Превышен таймаут изолированного OCR-воркера ({timeout_s} с)."
                        ) from None
        finally:
            if not use_session_pool:
                with self._lock:
                    if self._ocr_executor is executor:
                        self._ocr_executor = None
                executor.shutdown(wait=False, cancel_futures=True)

    def _assert_ram_budget(self, required_ram_mb: int) -> None:
        budget_mb = self.effective_ram_budget_mb()
        if required_ram_mb > budget_mb:
            deficit_gb = max(0.0, (required_ram_mb - budget_mb) / 1024.0)
            raise InsufficientRAMError(
                required_mb=required_ram_mb,
                budget_mb=budget_mb,
                message=self._cfg.ram_deficit_msg.format(
                    required_gb=required_ram_mb / 1024.0,
                    budget_gb=budget_mb / 1024.0,
                    deficit_gb=deficit_gb,
                ),
            )

    def _shutdown_session_ocr_executor(self, force_kill: bool = False) -> None:
        if self._session_ocr_executor is not None:
            if force_kill:
                self._terminate_executor_processes(self._session_ocr_executor)
            self._session_ocr_executor.shutdown(wait=False, cancel_futures=True)
            self._session_ocr_executor = None

    def _shutdown_ocr_executor(self, force_kill: bool = False) -> None:
        if self._ocr_executor is not None:
            if force_kill:
                self._terminate_executor_processes(self._ocr_executor)
            self._ocr_executor.shutdown(wait=False, cancel_futures=True)
            self._ocr_executor = None

    @staticmethod
    def _terminate_executor_processes(executor: ProcessPoolExecutor) -> None:
        processes = getattr(executor, "_processes", None)
        if not isinstance(processes, dict):
            return
        for proc in list(processes.values()):
            with contextlib.suppress(Exception):
                if proc.is_alive():
                    proc.terminate()
