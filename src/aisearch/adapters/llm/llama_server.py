"""Managed llama-server.exe subprocess and SSE streaming LLMProvider adapter."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import mimetypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import psutil

from aisearch.adapters import config as adapters_config
from aisearch.adapters.llm import config
from aisearch.domain import models

_LOGGER = logging.getLogger(__name__)


def resolve_physical_cores(requested_threads: int = 0) -> int:
    """Return physical CPU core count without SMT unless a positive override is given."""
    if requested_threads > 0:
        return requested_threads
    physical = psutil.cpu_count(logical=False)
    if physical and physical > 0:
        return int(physical)
    logical = os.cpu_count() or 2
    return max(1, logical // 2)


def allocate_ephemeral_port(host: str = config.LOCALHOST) -> int:
    """Bind an ephemeral localhost TCP socket and return an available port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.listen(1)
        addr = sock.getsockname()
        return int(addr[1])


def find_llama_server_binary(
    runtime_executable: Path | None = None,
    server_cfg: config.LlamaServerConfig = config.DEFAULT_LLAMA_SERVER_CONFIG,
) -> Path:
    """Locate llama-server.exe deterministically across standard and configured paths."""
    candidates: list[Path] = []
    if runtime_executable is not None:
        candidates.append(runtime_executable)

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / server_cfg.local_binary_path)
        candidates.append(exe_dir.parent.parent / server_cfg.local_binary_path)

    candidates.append(Path.cwd() / server_cfg.local_binary_path)

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / config.APP_DATA_BIN_SUBPATH)

    for exe_name in config.EXECUTABLE_NAMES:
        which_path = shutil.which(exe_name)
        if which_path:
            candidates.append(Path(which_path))

    if server_cfg.explicit_binary_path is not None:
        candidates.append(server_cfg.explicit_binary_path)

    checked: list[str] = []
    for candidate in candidates:
        resolved = candidate.expanduser()
        checked.append(str(resolved))
        if resolved.is_file():
            return resolved.resolve()

    raise FileNotFoundError(
        server_cfg.binary_not_found_msg.format(checked=", ".join(checked))
    )


class LlamaServerProcess:
    """Shared subprocess lifecycle, ring-buffered logging, and health monitor for llama-server."""

    def __init__(
        self,
        server_cfg: config.LlamaServerConfig = config.DEFAULT_LLAMA_SERVER_CONFIG,
    ) -> None:
        self._cfg = server_cfg
        self._lock = threading.RLock()
        self._process: subprocess.Popen[bytes] | None = None
        self._log_thread: threading.Thread | None = None
        self._log_buffer: deque[str] = deque(maxlen=server_cfg.log_ring_buffer_lines)
        self._base_url: str | None = None
        self._active_model: models.ModelProfile | None = None
        self._active_runtime_cfg: models.LLMRuntimeConfig | None = None
        self._active_response: httpx.Response | None = None
        self._http_client: httpx.Client | None = None

    @property
    def base_url(self) -> str | None:
        """Return the base HTTP URL of the active server, if running."""
        return self._base_url

    @property
    def active_model(self) -> models.ModelProfile | None:
        """Return the loaded ModelProfile, if any."""
        return self._active_model

    @property
    def active_runtime_cfg(self) -> models.LLMRuntimeConfig | None:
        """Return the LLMRuntimeConfig used to launch the active server, if any."""
        return self._active_runtime_cfg

    def recent_logs(self) -> list[str]:
        """Return a snapshot of recent stdout/stderr lines from the ring buffer."""
        with self._lock:
            return list(self._log_buffer)

    def is_running(self) -> bool:
        """Return True if the subprocess is alive and responds cleanly to /health."""
        with self._lock:
            proc = self._process
            url = self._base_url
        if proc is None or url is None or proc.poll() is not None:
            return False
        try:
            with httpx.Client(timeout=self._cfg.http_connect_timeout_s) as client:
                resp = client.get(f"{url}{self._cfg.health_endpoint}")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def start(
        self,
        model: models.ModelProfile,
        runtime_cfg: models.LLMRuntimeConfig,
    ) -> None:
        """Launch llama-server.exe with deterministic lookup and wait until /health returns 200."""
        self.stop()

        model_path = self._resolve_model_path(model)
        binary_path = find_llama_server_binary(runtime_cfg.executable_path, self._cfg)
        host = runtime_cfg.host or config.LOCALHOST
        port = runtime_cfg.port if runtime_cfg.port > 0 else allocate_ephemeral_port(host)
        threads = resolve_physical_cores(runtime_cfg.threads)

        cmd = self._build_command(
            binary_path=binary_path,
            model_path=model_path,
            host=host,
            port=port,
            threads=threads,
            model=model,
            runtime_cfg=runtime_cfg,
        )

        creation_flags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        started_at = time.perf_counter()
        with self._lock:
            self._log_buffer.clear()
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(binary_path.parent),
                creationflags=creation_flags,
            )
            self._base_url = f"http://{host}:{port}"
            self._active_model = model
            self._active_runtime_cfg = runtime_cfg
            self._log_thread = threading.Thread(
                target=self._drain_output,
                args=(self._process,),
                name="llama-server-logs",
                daemon=True,
            )
            self._log_thread.start()

        try:
            self._wait_until_healthy(runtime_cfg.startup_timeout_s)
        except Exception:
            self.stop()
            raise
        startup_ms = (time.perf_counter() - started_at) * 1000.0
        _LOGGER.info(
            "llama-server ready model=%s port=%s threads=%d startup_ms=%.1f",
            model.model_id,
            port,
            threads,
            startup_ms,
        )

    def stop(self) -> None:
        """Cancel active HTTP streams, terminate llama-server.exe, and kill after timeout."""
        with self._lock:
            active_resp = self._active_response
            self._active_response = None
            http_client = self._http_client
            self._http_client = None
            proc = self._process
            log_thread = self._log_thread
            self._process = None
            self._log_thread = None
            self._base_url = None
            self._active_model = None
            self._active_runtime_cfg = None

        if active_resp is not None:
            with contextlib.suppress(Exception):
                active_resp.close()

        if http_client is not None:
            with contextlib.suppress(Exception):
                http_client.close()

        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                try:
                    proc.terminate()
                    proc.wait(timeout=self._cfg.stop_timeout_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=self._cfg.kill_wait_timeout_s)

        if proc is not None and proc.stdout is not None:
            with contextlib.suppress(OSError):
                proc.stdout.close()

        if log_thread is not None and log_thread.is_alive():
            log_thread.join(timeout=1.0)

    def register_active_stream(
        self,
        client: httpx.Client | None,
        response: httpx.Response | None,
    ) -> None:
        """Track the active streaming client/response so stop() can abort it immediately."""
        with self._lock:
            self._http_client = client
            self._active_response = response

    def _resolve_model_path(self, model: models.ModelProfile) -> Path:
        if model.local_path is None:
            raise FileNotFoundError(
                f"У модели '{model.model_id}' не задан локальный путь к GGUF."
            )
        path = model.local_path
        if not path.is_file():
            raise FileNotFoundError(f"Файл модели не найден: {path}")
        return path

    def _build_command(
        self,
        binary_path: Path,
        model_path: Path,
        host: str,
        port: int,
        threads: int,
        model: models.ModelProfile,
        runtime_cfg: models.LLMRuntimeConfig,
    ) -> list[str]:
        n_ctx = runtime_cfg.n_ctx if runtime_cfg.n_ctx > 0 else self._cfg.default_n_ctx
        cmd = [
            str(binary_path),
            "-m",
            str(model_path),
            "--host",
            host,
            "--port",
            str(port),
            "--ctx-size",
            str(n_ctx),
            "--threads",
            str(threads),
            "--threads-batch",
            str(threads),
        ]

        if runtime_cfg.is_embedding_server:
            emb_ubatch = min(n_ctx, max(1, self._cfg.embedding_ubatch_size))
            emb_batch = min(n_ctx, max(emb_ubatch, self._cfg.default_batch_size))
            parallel_slots = max(1, self._cfg.embedding_parallel_slots)
            cmd.extend([
                "--embedding",
                "--embd-normalize",
                "2",
                "--parallel",
                str(parallel_slots),
                "-b",
                str(emb_batch),
                "-ub",
                str(emb_ubatch),
            ])
            return cmd

        cmd.extend([
            "-ctk",
            runtime_cfg.cache_type_k or self._cfg.default_kv_cache_type,
            "-ctv",
            runtime_cfg.cache_type_v or self._cfg.default_kv_cache_type,
            "-fa",
            self._cfg.default_flash_attn,
            "-b",
            str(self._cfg.default_batch_size),
            "-ub",
            str(self._cfg.default_ubatch_size),
        ])
        if runtime_cfg.cache_prompt:
            cmd.append("--cache-prompt")
        else:
            cmd.append("--no-cache-prompt")

        kwargs_dict = self.build_chat_template_kwargs(
            suppress_thinking=runtime_cfg.suppress_thinking and model.suppress_thinking,
            custom_kwargs=runtime_cfg.chat_template_kwargs,
        )
        if kwargs_dict:
            cmd.extend(["--chat-template-kwargs", json.dumps(kwargs_dict, ensure_ascii=False)])

        if runtime_cfg.reasoning_budget > 0:
            cmd.extend([
                self._cfg.cli_reasoning_budget_flag,
                str(runtime_cfg.reasoning_budget),
            ])
            if runtime_cfg.reasoning_budget_message:
                cmd.extend([
                    self._cfg.cli_reasoning_budget_message_flag,
                    runtime_cfg.reasoning_budget_message,
                ])

        if runtime_cfg.mmproj_path is not None and runtime_cfg.mmproj_path.is_file():
            adapters_llama = adapters_config.DEFAULT_ADAPTERS_CONFIG.llama_server
            img_max_tokens = (
                runtime_cfg.image_max_tokens
                if runtime_cfg.image_max_tokens > 0
                else adapters_llama.default_image_max_tokens
            )
            cmd.extend([
                adapters_llama.cli_mmproj_flag,
                str(runtime_cfg.mmproj_path),
                adapters_llama.cli_image_max_tokens_flag,
                str(img_max_tokens),
            ])

        return cmd

    def build_chat_template_kwargs(
        self,
        suppress_thinking: bool,
        custom_kwargs: tuple[tuple[str, str], ...] = (),
    ) -> dict[str, Any]:
        """Build chat_template_kwargs dictionary for CLI and request JSON payloads."""
        result: dict[str, Any] = {}
        if suppress_thinking:
            for key, value in self._cfg.default_thinking_kwargs:
                result[key] = value
        for key, raw_val in custom_kwargs:
            lowered = raw_val.strip().lower()
            if lowered == "false":
                result[key] = False
            elif lowered == "true":
                result[key] = True
            else:
                result[key] = raw_val
        return result

    def _drain_output(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdout is None:
            return
        try:
            for raw_line in iter(proc.stdout.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    with self._lock:
                        self._log_buffer.append(text)
        except OSError:
            pass

    def _wait_until_healthy(self, timeout_s: float) -> None:
        deadline = time.monotonic() + max(1.0, timeout_s)
        url = f"{self._base_url}{self._cfg.health_endpoint}"
        timeout = httpx.Timeout(self._cfg.http_connect_timeout_s)

        with httpx.Client(timeout=timeout) as client:
            while time.monotonic() < deadline:
                proc = self._process
                if proc is None:
                    raise RuntimeError(self._cfg.server_not_running_msg)
                exit_code = proc.poll()
                if exit_code is not None:
                    logs = "\n".join(self.recent_logs()[-30:])
                    _LOGGER.error(
                        "llama-server exited early with code %s. Recent output:\n%s",
                        exit_code,
                        logs,
                    )
                    raise RuntimeError(
                        self._cfg.process_exited_early_msg.format(code=exit_code, logs=logs)
                    )
                try:
                    response = client.get(url)
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(self._cfg.startup_poll_interval_s)

        logs = "\n".join(self.recent_logs()[-30:])
        _LOGGER.error(
            "llama-server startup timed out after %.1fs. Recent output:\n%s",
            timeout_s,
            logs,
        )
        raise TimeoutError(
            self._cfg.startup_timeout_msg.format(timeout_s=timeout_s, logs=logs)
        )


class LlamaServerLLMProvider:
    """LLMProvider implementation streaming SSE completions from llama-server.exe."""

    def __init__(
        self,
        server_cfg: config.LlamaServerConfig = config.DEFAULT_LLAMA_SERVER_CONFIG,
        process_manager: LlamaServerProcess | None = None,
        external_base_url: str | None = None,
        http_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._cfg = server_cfg
        self._server = process_manager or LlamaServerProcess(server_cfg)
        self._external_base_url = external_base_url.rstrip("/") if external_base_url else None
        self._http_transport = http_transport
        self._external_model_id: str | None = None
        self._external_runtime_cfg: models.LLMRuntimeConfig | None = None

    def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
        """Start llama-server.exe with the requested LLM model and runtime configuration."""
        if self._external_base_url is not None:
            self._external_model_id = model.model_id
            self._external_runtime_cfg = runtime_cfg
            return
        self._server.start(model, runtime_cfg)

    def stop(self) -> None:
        """Synchronously stop the llama-server.exe process and release RAM."""
        if self._external_base_url is not None:
            self._external_model_id = None
            self._external_runtime_cfg = None
            return
        self._server.stop()

    def is_running(self) -> bool:
        """Return True if the underlying LLM server is alive and healthy."""
        if self._external_base_url is not None:
            return self._external_model_id is not None
        return self._server.is_running()

    def active_model_id(self) -> str | None:
        """Return the model_id currently loaded by this provider."""
        if self._external_base_url is not None:
            return self._external_model_id
        active = self._server.active_model
        return active.model_id if active is not None else None

    def active_runtime_config(self) -> models.LLMRuntimeConfig | None:
        """Return the LLMRuntimeConfig active on the running server, if any."""
        if self._external_base_url is not None:
            return self._external_runtime_cfg
        return self._server.active_runtime_cfg

    def recent_logs(self) -> list[str]:
        """Return recent stdout/stderr lines from the managed llama-server process."""
        return self._server.recent_logs()

    def stream_generate(
        self,
        messages: Sequence[models.ChatMessage],
        gen_cfg: models.GenerationConfig,
        cancel: models.CancelToken,
    ) -> Iterator[models.TokenDelta]:
        """Stream completion token deltas via SSE with cooperative cancellation."""
        cancel.raise_if_cancelled()
        base_url = self._external_base_url or self._server.base_url
        if not base_url:
            raise RuntimeError(self._cfg.server_not_running_msg)

        model_id = self.active_model_id() or "local-llm"
        suppress_thinking = bool(gen_cfg.suppress_thinking)
        allow_images = self._is_vision_allowed()
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [self._serialize_chat_message(m, allow_images) for m in messages],
            "stream": True,
            "cache_prompt": True,
            "temperature": gen_cfg.temperature,
            "max_tokens": gen_cfg.max_tokens,
            "top_p": gen_cfg.top_p,
        }
        if gen_cfg.stop_sequences:
            payload["stop"] = list(gen_cfg.stop_sequences)

        kwargs_dict = self._server.build_chat_template_kwargs(suppress_thinking=suppress_thinking)
        if not suppress_thinking:
            for key, value in self._cfg.default_enable_thinking_kwargs:
                kwargs_dict[key] = value
        if kwargs_dict:
            payload["chat_template_kwargs"] = kwargs_dict

        if (
            not suppress_thinking
            and gen_cfg.reasoning_budget is not None
            and gen_cfg.reasoning_budget > 0
        ):
            payload[self._cfg.payload_reasoning_budget_key] = gen_cfg.reasoning_budget

        timeout = httpx.Timeout(
            self._cfg.http_request_timeout_s,
            connect=self._cfg.http_connect_timeout_s,
        )
        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if self._http_transport is not None:
            client_kwargs["transport"] = self._http_transport

        url = f"{base_url}{self._cfg.chat_completions_endpoint}"
        with (
            httpx.Client(**client_kwargs) as client,
            client.stream("POST", url, json=payload) as response,
        ):
            self._server.register_active_stream(client, response)
            try:
                if response.status_code >= 400:
                    err_body = response.read().decode("utf-8", errors="replace").strip()[:400]
                    raise RuntimeError(
                        f"Ошибка LLM-сервера (HTTP {response.status_code}): {err_body}"
                    )
                seen_finish_reason: str | None = None
                emitted_finished = False
                for line in response.iter_lines():
                    if cancel.is_cancelled():
                        response.close()
                        raise models.OperationCancelledError(
                            "Генерация отменена пользователем."
                        )
                    if not line or not line.startswith("data:"):
                        continue
                    raw_data = line[5:].strip()
                    if raw_data == "[DONE]":
                        if not emitted_finished:
                            resolved_reason = (
                                seen_finish_reason or self._cfg.default_finish_reason
                            )
                            yield models.TokenDelta(
                                text="",
                                is_finished=True,
                                finish_reason=resolved_reason,
                            )
                        break
                    delta = self._parse_sse_chunk(raw_data)
                    if delta is not None:
                        if delta.finish_reason is not None:
                            seen_finish_reason = delta.finish_reason
                        elif delta.is_finished and seen_finish_reason is not None:
                            delta = models.TokenDelta(
                                text=delta.text,
                                is_finished=True,
                                finish_reason=seen_finish_reason,
                                prompt_tokens=delta.prompt_tokens,
                                completion_tokens=delta.completion_tokens,
                                reasoning_text=delta.reasoning_text,
                            )
                        if delta.is_finished:
                            emitted_finished = True
                        yield delta
            finally:
                self._server.register_active_stream(None, None)

    def _is_vision_allowed(self) -> bool:
        if self._external_base_url is not None:
            ext_rt = self._external_runtime_cfg
            if ext_rt is not None and ext_rt.mmproj_path is not None:
                return ext_rt.mmproj_path.is_file()
            return True
        rt = self._server.active_runtime_cfg
        return bool(rt is not None and rt.mmproj_path is not None and rt.mmproj_path.is_file())

    @staticmethod
    def _serialize_chat_message(
        msg: models.ChatMessage,
        allow_images: bool,
    ) -> dict[str, Any]:
        if not allow_images or not msg.image_paths:
            return {"role": msg.role, "content": msg.content}
        allowed_exts = adapters_config.DEFAULT_ADAPTERS_CONFIG.parsers.image_extensions
        image_parts: list[dict[str, Any]] = []
        for raw_path in msg.image_paths:
            img_path = Path(raw_path)
            if not img_path.is_file() or img_path.suffix.lower() not in allowed_exts:
                continue
            mime_type, _ = mimetypes.guess_type(img_path.name)
            resolved_mime = (
                mime_type if (mime_type and mime_type.startswith("image/")) else "image/png"
            )
            encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
            image_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{resolved_mime};base64,{encoded}"},
            })
        if not image_parts:
            return {"role": msg.role, "content": msg.content}
        return {
            "role": msg.role,
            "content": [{"type": "text", "text": msg.content}, *image_parts],
        }

    @staticmethod
    def _parse_sse_chunk(raw_data: str) -> models.TokenDelta | None:
        try:
            event = json.loads(raw_data)
        except json.JSONDecodeError:
            return None

        usage = event.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")

        choices = event.get("choices") or []
        if not choices:
            if prompt_tokens is not None or completion_tokens is not None:
                return models.TokenDelta(
                    text="",
                    is_finished=True,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            return None

        choice = choices[0]
        delta_obj = choice.get("delta") or {}
        content = delta_obj.get("content") or ""
        reasoning = delta_obj.get("reasoning_content") or delta_obj.get("reasoning") or ""
        raw_finish_reason = choice.get("finish_reason")
        finish_reason = str(raw_finish_reason) if raw_finish_reason else None
        is_finished = finish_reason is not None

        if (
            not content
            and not reasoning
            and not is_finished
            and prompt_tokens is None
            and completion_tokens is None
        ):
            return None

        return models.TokenDelta(
            text=str(content),
            is_finished=is_finished,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_text=str(reasoning),
        )
