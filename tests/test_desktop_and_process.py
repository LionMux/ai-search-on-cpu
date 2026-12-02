"""Tests for pywebview desktop launcher and llama-server subprocess management."""

from __future__ import annotations

import io
import json
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from aisearch.adapters.llm import config as llm_config
from aisearch.adapters.llm import llama_server
from aisearch.application import facade as app_facade
from aisearch.domain import models
from aisearch.ui import config as ui_config
from aisearch.ui import desktop


class _FakeLifecycleManager:
    def __init__(self) -> None:
        self.stop_calls = 0

    def stop_all(self) -> None:
        self.stop_calls += 1


class _StubDesktopFacade:
    def __init__(self, tmp_path: Path) -> None:
        self.lifecycle_manager = _FakeLifecycleManager()
        self.shutdown_calls = 0
        self.ws = models.Workspace(
            workspace_id="global",
            name="Global Knowledge Base",
            mode=models.WorkspaceMode.GLOBAL,
            root_path=tmp_path / "global_docs",
            db_path=tmp_path / "workspace.db",
            created_at=datetime.now(),
        )

    def init_global_workspace(self) -> models.Workspace:
        return self.ws

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.lifecycle_manager.stop_all()


class _FakeEventSlot:
    def __init__(self) -> None:
        self.handlers: list[Any] = []

    def __iadd__(self, handler: Any) -> _FakeEventSlot:
        self.handlers.append(handler)
        return self

    def fire(self) -> None:
        for handler in list(self.handlers):
            handler()


class _FakeWebviewWindow:
    def __init__(self, dialog_results: list[Any]) -> None:
        self.events = SimpleNamespace(closed=_FakeEventSlot())
        self._dialog_results = list(dialog_results)
        self.dialog_modes: list[Any] = []

    def create_file_dialog(self, mode: Any) -> Any:
        self.dialog_modes.append(mode)
        if self._dialog_results:
            return self._dialog_results.pop(0)
        return None


def _extract_meta_token(html: str) -> str:
    marker = '<meta name="app-token" content="'
    assert marker in html
    return html.split(marker, 1)[1].split('"', 1)[0]


def test_bind_ephemeral_socket_returns_loopback_socket_and_positive_port() -> None:
    sock, port = desktop._bind_ephemeral_socket("127.0.0.1")
    try:
        assert isinstance(sock, socket.socket)
        assert port > 0
        bound_host, bound_port = sock.getsockname()
        assert bound_host == "127.0.0.1"
        assert bound_port == port
    finally:
        sock.close()


def test_wait_for_server_succeeds_and_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubServer:
        def __init__(self, flip_after: int | None) -> None:
            self._flip_after = flip_after
            self._checks = 0
            self.started = flip_after == 0

        def tick(self) -> None:
            self._checks += 1
            if self._flip_after is not None and self._checks >= self._flip_after:
                self.started = True

    monkeypatch.setattr(desktop.time, "sleep", lambda _s: None)

    ready_srv = _StubServer(flip_after=0)
    desktop._wait_for_server(ready_srv, timeout_seconds=1.0)  # type: ignore[arg-type]

    delayed_srv = _StubServer(flip_after=2)
    monkeypatch.setattr(desktop.time, "sleep", lambda _s: delayed_srv.tick())
    desktop._wait_for_server(delayed_srv, timeout_seconds=2.0)  # type: ignore[arg-type]
    assert delayed_srv.started is True

    stuck_srv = _StubServer(flip_after=None)
    ticks = iter([0.0, 0.01, 0.2])
    monkeypatch.setattr(desktop.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(desktop.time, "sleep", lambda _s: None)
    with pytest.raises(TimeoutError):
        desktop._wait_for_server(stuck_srv, timeout_seconds=0.1)  # type: ignore[arg-type]


def test_launch_desktop_serves_ui_picker_and_shuts_down_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facade = _StubDesktopFacade(tmp_path)
    picked_dir = tmp_path / "docs_folder"
    picked_dir.mkdir()
    fake_window = _FakeWebviewWindow(dialog_results=[[str(picked_dir)], []])
    captured: dict[str, Any] = {}

    def _fake_create_window(**kwargs: Any) -> _FakeWebviewWindow:
        captured["window_kwargs"] = kwargs
        return fake_window

    def _fake_start() -> None:
        url = str(captured["window_kwargs"]["url"])
        resp_index = httpx.get(url, timeout=5.0)
        assert resp_index.status_code == 200
        assert "__APP_TOKEN__" not in resp_index.text
        token = _extract_meta_token(resp_index.text)
        assert len(token) >= 16
        captured["token"] = token

        base_url = url.rstrip("/")
        resp_unauth = httpx.get(f"{base_url}/api/health", timeout=5.0)
        assert resp_unauth.status_code == 403

        headers = {"X-App-Token": token}
        resp_health = httpx.get(f"{base_url}/api/health", headers=headers, timeout=5.0)
        assert resp_health.status_code == 200
        assert resp_health.json() == {"status": "ok"}

        resp_pick_ok = httpx.post(
            f"{base_url}/api/workspace/pick-folder",
            headers=headers,
            timeout=5.0,
        )
        assert resp_pick_ok.status_code == 200
        assert resp_pick_ok.json() == {"cancelled": False, "path": str(picked_dir)}

        resp_pick_cancel = httpx.post(
            f"{base_url}/api/workspace/pick-folder",
            headers=headers,
            timeout=5.0,
        )
        assert resp_pick_cancel.status_code == 200
        assert resp_pick_cancel.json() == {"cancelled": True, "path": None}

        fake_window.events.closed.fire()
        assert facade.lifecycle_manager.stop_calls == 1

    monkeypatch.setattr(desktop.webview, "create_window", _fake_create_window)
    monkeypatch.setattr(desktop.webview, "start", _fake_start)

    exit_code = desktop.launch_desktop(
        facade=facade,  # type: ignore[arg-type]
        window_cfg=ui_config.DesktopWindowConfig(title="Test UI"),
        server_cfg=ui_config.ServerConfig(startup_timeout_seconds=5.0),
    )

    assert exit_code == 0
    assert captured["window_kwargs"]["title"] == "Test UI"
    assert str(captured["window_kwargs"]["url"]).startswith("http://127.0.0.1:")
    assert facade.lifecycle_manager.stop_calls == 1
    assert facade.shutdown_calls == 0
    assert len(fake_window.dialog_modes) == 2


def test_launch_desktop_owns_facade_and_handles_none_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned_facade = _StubDesktopFacade(tmp_path)
    monkeypatch.setattr(
        app_facade.ApplicationFacade,
        "create_default",
        classmethod(lambda _cls, root_dir=None: owned_facade),
    )
    monkeypatch.setattr(
        desktop.webview,
        "create_window",
        lambda **_kwargs: _FakeWebviewWindow([]),
    )
    monkeypatch.setattr(desktop.webview, "start", lambda: None)

    assert desktop.main(["--ignored"]) == 0
    assert owned_facade.shutdown_calls == 1

    none_facade = _StubDesktopFacade(tmp_path)
    monkeypatch.setattr(desktop.webview, "create_window", lambda **_kwargs: None)
    with pytest.raises(RuntimeError, match="pywebview"):
        desktop.launch_desktop(facade=none_facade)  # type: ignore[arg-type]
    assert none_facade.lifecycle_manager.stop_calls == 1


def test_resolve_physical_cores_and_ephemeral_port(monkeypatch: pytest.MonkeyPatch) -> None:
    assert llama_server.resolve_physical_cores(6) == 6

    monkeypatch.setattr(llama_server.psutil, "cpu_count", lambda logical=False: 4)
    assert llama_server.resolve_physical_cores(0) == 4

    monkeypatch.setattr(llama_server.psutil, "cpu_count", lambda logical=False: None)
    monkeypatch.setattr(llama_server.os, "cpu_count", lambda: 8)
    assert llama_server.resolve_physical_cores(0) == 4

    monkeypatch.setattr(llama_server.os, "cpu_count", lambda: 1)
    assert llama_server.resolve_physical_cores(0) == 1

    port = llama_server.allocate_ephemeral_port()
    assert 1 <= port <= 65535


def test_find_llama_server_binary_hits_and_missing_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_bin = tmp_path / "runtime" / "llama-server.exe"
    runtime_bin.parent.mkdir(parents=True)
    runtime_bin.write_bytes(b"exe")
    found_runtime = llama_server.find_llama_server_binary(runtime_executable=runtime_bin)
    assert found_runtime == runtime_bin.resolve()

    explicit_bin = tmp_path / "explicit" / "llama-server.exe"
    explicit_bin.parent.mkdir(parents=True)
    explicit_bin.write_bytes(b"exe")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(llama_server.shutil, "which", lambda _name: None)

    cfg_hit = llm_config.LlamaServerConfig(explicit_binary_path=explicit_bin)
    assert llama_server.find_llama_server_binary(server_cfg=cfg_hit) == explicit_bin.resolve()

    which_bin = tmp_path / "path_dir" / "llama-server.exe"
    which_bin.parent.mkdir(parents=True)
    which_bin.write_bytes(b"exe")
    monkeypatch.setattr(
        llama_server.shutil,
        "which",
        lambda exe: str(which_bin) if exe == "llama-server.exe" else None,
    )
    assert llama_server.find_llama_server_binary() == which_bin.resolve()
    monkeypatch.setattr(llama_server.shutil, "which", lambda _name: None)

    missing_runtime = tmp_path / "missing_runtime.exe"
    missing_explicit = tmp_path / "missing_explicit.exe"
    appdata_dir = tmp_path / "appdata"
    monkeypatch.setenv("LOCALAPPDATA", str(appdata_dir))
    cfg_miss = llm_config.LlamaServerConfig(explicit_binary_path=missing_explicit)

    with pytest.raises(FileNotFoundError) as exc_info:
        llama_server.find_llama_server_binary(
            runtime_executable=missing_runtime,
            server_cfg=cfg_miss,
        )
    message = str(exc_info.value)
    assert str(missing_runtime) in message
    assert str(missing_explicit) in message
    assert str(appdata_dir / llm_config.APP_DATA_BIN_SUBPATH) in message


def _sample_model(gguf_path: Path, suppress_thinking: bool = True) -> models.ModelProfile:
    return models.ModelProfile(
        model_id="qwen-test",
        display_name="Qwen Test",
        role=models.ModelRole.LLM,
        repo_id="test/repo",
        filename=gguf_path.name,
        quantization="Q4_K_M",
        estimated_ram_mb=1024,
        estimated_disk_mb=1024,
        suppress_thinking=suppress_thinking,
        local_path=gguf_path,
    )


def test_build_command_for_llm_and_embedding_server(tmp_path: Path) -> None:
    mgr = llama_server.LlamaServerProcess()
    binary = tmp_path / "llama-server.exe"
    gguf = tmp_path / "model.gguf"
    model = _sample_model(gguf, suppress_thinking=True)

    llm_cfg = models.LLMRuntimeConfig(
        host="127.0.0.1",
        port=8080,
        n_ctx=8192,
        threads=4,
        cache_type_k="q4_0",
        cache_type_v="q8_0",
        cache_prompt=True,
        suppress_thinking=True,
        chat_template_kwargs=(("flag_true", "true"), ("flag_false", "FALSE"), ("mode", "fast")),
    )
    cmd_llm = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8080,
        threads=4,
        model=model,
        runtime_cfg=llm_cfg,
    )
    assert cmd_llm[:12] == [
        str(binary),
        "-m",
        str(gguf),
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--ctx-size",
        "8192",
        "--threads",
        "4",
        "--threads-batch",
    ]
    assert "-ctk" in cmd_llm and cmd_llm[cmd_llm.index("-ctk") + 1] == "q4_0"
    assert "-ctv" in cmd_llm and cmd_llm[cmd_llm.index("-ctv") + 1] == "q8_0"
    assert "--cache-prompt" in cmd_llm
    assert "--chat-template-kwargs" in cmd_llm
    parsed_kwargs = json.loads(cmd_llm[cmd_llm.index("--chat-template-kwargs") + 1])
    assert parsed_kwargs == {
        "enable_thinking": False,
        "thinking": False,
        "flag_true": True,
        "flag_false": False,
        "mode": "fast",
    }

    no_cache_cfg = models.LLMRuntimeConfig(
        n_ctx=0,
        cache_type_k="",
        cache_type_v="",
        cache_prompt=False,
        suppress_thinking=False,
    )
    cmd_plain = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8081,
        threads=2,
        model=model,
        runtime_cfg=no_cache_cfg,
    )
    assert cmd_plain[cmd_plain.index("--ctx-size") + 1] == str(mgr._cfg.default_n_ctx)
    assert cmd_plain[cmd_plain.index("-ctk") + 1] == mgr._cfg.default_kv_cache_type
    assert "--no-cache-prompt" in cmd_plain
    assert "--chat-template-kwargs" not in cmd_plain

    emb_cfg = models.LLMRuntimeConfig(is_embedding_server=True)
    cmd_emb = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8082,
        threads=2,
        model=model,
        runtime_cfg=emb_cfg,
    )
    assert "--embedding" in cmd_emb
    assert "--embd-normalize" in cmd_emb
    assert "--parallel" in cmd_emb
    assert cmd_emb[cmd_emb.index("--parallel") + 1] == str(
        max(1, mgr._cfg.embedding_parallel_slots)
    )
    emb_ctx = int(cmd_emb[cmd_emb.index("--ctx-size") + 1])
    emb_b = int(cmd_emb[cmd_emb.index("-b") + 1])
    emb_ub = int(cmd_emb[cmd_emb.index("-ub") + 1])
    assert emb_ctx >= emb_b >= emb_ub
    assert emb_ub == min(emb_ctx, mgr._cfg.embedding_ubatch_size)
    assert "-ctk" not in cmd_emb
    assert "--cache-prompt" not in cmd_emb
    assert "--chat-template-kwargs" not in cmd_emb


class _FakePopen:
    def __init__(
        self,
        stdout_bytes: bytes = b"init ok\nready\r\n",
        poll_sequence: list[int | None] | None = None,
        wait_side_effect: list[Any] | None = None,
    ) -> None:
        self.stdout = io.BytesIO(stdout_bytes)
        self._poll_sequence = list(poll_sequence) if poll_sequence is not None else []
        self._wait_side_effect = list(wait_side_effect) if wait_side_effect is not None else []
        self.terminated = False
        self.killed = False
        self.wait_timeouts: list[float | None] = []
        self._alive = True

    def poll(self) -> int | None:
        if self._poll_sequence:
            val = self._poll_sequence.pop(0)
            if val is not None:
                self._alive = False
            return val
        return None if self._alive else 0

    def terminate(self) -> None:
        self.terminated = True
        if not self._wait_side_effect:
            self._alive = False

    def kill(self) -> None:
        self.killed = True
        self._alive = False

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeouts.append(timeout)
        if self._wait_side_effect:
            outcome = self._wait_side_effect.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return int(outcome)
        return 0


def _make_fake_httpx_client_cls(outcomes: list[Any]) -> type[Any]:
    queue_outcomes = list(outcomes)

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def get(self, _url: str) -> Any:
            item = queue_outcomes.pop(0) if queue_outcomes else SimpleNamespace(status_code=200)
            if isinstance(item, BaseException):
                raise item
            return item

    return _FakeClient


def test_llama_server_process_start_logs_health_and_graceful_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"exe")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    model = _sample_model(gguf)

    fake_proc = _FakePopen(stdout_bytes=b"boot line 1\n\nboot line 2\r\n")
    popen_calls: list[tuple[list[str], str]] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
        popen_calls.append((cmd, str(kwargs["cwd"])))
        return fake_proc

    client_cls = _make_fake_httpx_client_cls([
        httpx.ConnectError("starting"),
        SimpleNamespace(status_code=503),
        SimpleNamespace(status_code=200),
        SimpleNamespace(status_code=200),
        SimpleNamespace(status_code=503),
        httpx.ConnectError("gone"),
    ])

    monkeypatch.setattr(llama_server.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(llama_server.httpx, "Client", client_cls)
    monkeypatch.setattr(llama_server.time, "sleep", lambda _s: None)

    cfg = llm_config.LlamaServerConfig(
        explicit_binary_path=binary,
        startup_poll_interval_s=0.01,
    )
    mgr = llama_server.LlamaServerProcess(server_cfg=cfg)
    mgr.start(
        model=model,
        runtime_cfg=models.LLMRuntimeConfig(executable_path=binary, port=0, threads=2),
    )

    assert len(popen_calls) == 1
    assert popen_calls[0][1] == str(binary.parent)
    assert mgr.base_url is not None and mgr.base_url.startswith("http://127.0.0.1:")
    assert mgr.active_model == model

    if mgr._log_thread is not None:
        mgr._log_thread.join(timeout=1.0)
    assert mgr.recent_logs() == ["boot line 1", "boot line 2"]

    assert mgr.is_running() is True
    assert mgr.is_running() is False
    assert mgr.is_running() is False

    active_client = SimpleNamespace(closed=False)
    active_resp = SimpleNamespace(closed=False)
    active_client.close = lambda: setattr(active_client, "closed", True)
    active_resp.close = lambda: setattr(active_resp, "closed", True)
    mgr.register_active_stream(active_client, active_resp)  # type: ignore[arg-type]

    mgr.stop()
    assert active_resp.closed is True
    assert active_client.closed is True
    assert fake_proc.terminated is True
    assert fake_proc.killed is False
    assert fake_proc.stdout.closed is True
    assert mgr.base_url is None
    assert mgr.active_model is None
    assert mgr.is_running() is False


def test_llama_server_process_early_exit_timeout_and_kill_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"exe")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    model = _sample_model(gguf)
    cfg = llm_config.LlamaServerConfig(explicit_binary_path=binary, startup_poll_interval_s=0.01)
    mgr = llama_server.LlamaServerProcess(server_cfg=cfg)

    with pytest.raises(FileNotFoundError):
        mgr._resolve_model_path(
            models.ModelProfile(
                model_id="no-path",
                display_name="No Path",
                role=models.ModelRole.LLM,
                repo_id="r",
                filename="f.gguf",
                quantization="Q4_K_M",
                estimated_ram_mb=100,
                estimated_disk_mb=100,
                local_path=None,
            )
        )
    with pytest.raises(FileNotFoundError):
        mgr._resolve_model_path(_sample_model(tmp_path / "absent.gguf"))

    crashed_proc = _FakePopen(stdout_bytes=b"bad gguf header\n", poll_sequence=[7])
    monkeypatch.setattr(llama_server.subprocess, "Popen", lambda _cmd, **_kw: crashed_proc)
    monkeypatch.setattr(llama_server.httpx, "Client", _make_fake_httpx_client_cls([]))
    monkeypatch.setattr(llama_server.time, "sleep", lambda _s: None)

    with pytest.raises(RuntimeError, match="7"):
        mgr.start(
            model=model,
            runtime_cfg=models.LLMRuntimeConfig(executable_path=binary, port=18080),
        )
    assert mgr.base_url is None
    assert mgr.active_model is None

    hung_proc = _FakePopen(
        stdout_bytes=b"still loading\n",
        wait_side_effect=[subprocess.TimeoutExpired(cmd="llama-server", timeout=5.0), 0],
    )
    monkeypatch.setattr(llama_server.subprocess, "Popen", lambda _cmd, **_kw: hung_proc)
    monkeypatch.setattr(
        llama_server.httpx,
        "Client",
        _make_fake_httpx_client_cls([SimpleNamespace(status_code=503)]),
    )
    ticks = iter([0.0, 0.2, 2.5])
    monkeypatch.setattr(llama_server.time, "monotonic", lambda: next(ticks))

    with pytest.raises(TimeoutError):
        mgr.start(
            model=model,
            runtime_cfg=models.LLMRuntimeConfig(
                executable_path=binary,
                port=18081,
                startup_timeout_s=1.0,
            ),
        )
    assert hung_proc.terminated is True
    assert hung_proc.killed is True
    assert len(hung_proc.wait_timeouts) == 2
    assert mgr.base_url is None
