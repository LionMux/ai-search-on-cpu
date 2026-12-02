"""pywebview desktop launcher hosting the local loopback FastAPI server."""

from __future__ import annotations

import contextlib
import multiprocessing
import secrets
import socket
import sys
import threading
import time
import traceback
from collections.abc import Sequence
from pathlib import Path

import uvicorn
import webview
from loguru import logger

from aisearch.adapters.telemetry import app_logging
from aisearch.application import facade as app_facade
from aisearch.core import config as core_config
from aisearch.ui import config as ui_config
from aisearch.ui import server as ui_server


def _bind_ephemeral_socket(host: str) -> tuple[socket.socket, int]:
    """Bind a TCP socket on loopback port 0 and return (socket, assigned_port)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    sock.listen(64)
    port = int(sock.getsockname()[1])
    return sock, port


def _wait_for_server(server_obj: uvicorn.Server, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not server_obj.started:
        if time.monotonic() >= deadline:
            raise TimeoutError("Локальный сервер UI не успел запуститься вовремя.")
        time.sleep(0.05)


def launch_desktop(
    facade: app_facade.ApplicationFacade | None = None,
    root_dir: Path | None = None,
    window_cfg: ui_config.DesktopWindowConfig = ui_config.DEFAULT_WINDOW_CONFIG,
    server_cfg: ui_config.ServerConfig = ui_config.DEFAULT_SERVER_CONFIG,
    messages_cfg: ui_config.UIMessagesConfig = ui_config.DEFAULT_UI_MESSAGES,
) -> int:
    """Start loopback FastAPI + pywebview window and ensure clean lifecycle shutdown."""
    owns_facade = facade is None
    active_facade = facade or app_facade.ApplicationFacade.create_default(root_dir=root_dir)
    token = secrets.token_urlsafe(server_cfg.token_num_bytes)

    sock, port = _bind_ephemeral_socket(server_cfg.host)
    window_holder: list[webview.Window] = []

    def _pick_folder() -> Path | None:
        if not window_holder:
            return None
        win = window_holder[0]
        folder_mode = getattr(
            getattr(webview, "FileDialog", None),
            "FOLDER",
            getattr(webview, "FOLDER_DIALOG", 20),
        )
        result = win.create_file_dialog(folder_mode)
        if result and len(result) > 0:
            return Path(str(result[0]))
        return None

    def _pick_files() -> list[Path]:
        if not window_holder:
            return []
        win = window_holder[0]
        open_mode = getattr(
            getattr(webview, "FileDialog", None),
            "OPEN",
            getattr(webview, "OPEN_DIALOG", 10),
        )
        result = win.create_file_dialog(open_mode, allow_multiple=True)
        if not result:
            return []
        return [Path(str(item)) for item in result]

    app = ui_server.create_app(
        facade=active_facade,
        app_token=token,
        server_cfg=server_cfg,
        messages_cfg=messages_cfg,
        folder_picker=_pick_folder,
        file_picker=_pick_files,
    )

    uv_config = uvicorn.Config(
        app=app,
        host=server_cfg.host,
        port=port,
        log_level="warning",
        access_log=False,
        log_config=None,
    )
    uv_server = uvicorn.Server(config=uv_config)
    uv_thread = threading.Thread(
        target=uv_server.run,
        kwargs={"sockets": [sock]},
        daemon=True,
    )
    uv_thread.start()

    shutdown_once = threading.Lock()
    shutdown_done = False

    def _shutdown_all() -> None:
        nonlocal shutdown_done
        with shutdown_once:
            if shutdown_done:
                return
            shutdown_done = True
            uv_server.should_exit = True
            try:
                if owns_facade:
                    active_facade.shutdown()
                else:
                    active_facade.lifecycle_manager.stop_all()
            finally:
                with contextlib.suppress(OSError):
                    sock.close()

    try:
        _wait_for_server(uv_server, server_cfg.startup_timeout_seconds)
        window = webview.create_window(
            title=window_cfg.title,
            url=f"http://{server_cfg.host}:{port}/",
            width=window_cfg.width,
            height=window_cfg.height,
            min_size=(window_cfg.min_width, window_cfg.min_height),
            confirm_close=window_cfg.confirm_close,
            text_select=window_cfg.text_select,
        )
        if window is None:
            raise RuntimeError("Не удалось создать окно pywebview.")
        window_holder.append(window)
        window.events.closed += _shutdown_all
        webview.start()
        return 0
    finally:
        _shutdown_all()
        uv_thread.join(timeout=3.0)


def _write_crash_log(exc: BaseException, root_dir: Path | None = None) -> Path | None:
    """Persist startup/runtime crashes for windowless frozen Windows builds."""
    with contextlib.suppress(Exception):
        paths = core_config.CorePathsConfig.from_root(root_dir)
        paths.traces_dir.mkdir(parents=True, exist_ok=True)
        crash_file = paths.traces_dir / "desktop_crash.log"
        crash_file.write_text(traceback.format_exc(), encoding="utf-8")
        return crash_file
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for launching the desktop UI (`python -m aisearch.ui.desktop` or `.exe`)."""
    multiprocessing.freeze_support()
    args_list = list(argv) if argv is not None else sys.argv[1:]
    root_dir: Path | None = None
    if "--root-dir" in args_list:
        idx = args_list.index("--root-dir")
        if idx + 1 < len(args_list):
            root_dir = Path(args_list[idx + 1])

    app_logging.configure_app_logging(root_dir=root_dir, enable_console=False)
    logger.info("Starting desktop UI (root_dir={})", root_dir)
    try:
        if root_dir is not None:
            return launch_desktop(root_dir=root_dir)
        return launch_desktop()
    except Exception as exc:
        logger.opt(exception=exc).critical("Desktop application crashed")
        _write_crash_log(exc, root_dir=root_dir)
        raise
    finally:
        app_logging.shutdown_app_logging()


if __name__ == "__main__":
    raise SystemExit(main())
