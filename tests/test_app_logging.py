"""Tests for centralized Loguru application logging and diagnostic bundle export."""

from __future__ import annotations

import logging
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from aisearch.adapters import config as adapters_config
from aisearch.adapters.telemetry import app_logging, trace_logger
from aisearch.ui import config as ui_config
from aisearch.ui import server as ui_server


def test_app_logging_intercepts_stdlib_redacts_secrets_and_handles_none_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traces_dir = tmp_path / "traces"
    cfg = adapters_config.TelemetryConfig(traces_dir=traces_dir)
    monkeypatch.setattr(sys, "stderr", None)

    orig_excepthook = sys.excepthook
    log_path = app_logging.configure_app_logging(
        telemetry_cfg=cfg,
        enable_console=True,
        enqueue=False,
    )
    try:
        assert log_path == traces_dir / cfg.app_log_filename
        logger.info("Using token hf_SecretAppToken123456")
        logging.getLogger("uvicorn.error").warning(
            "Header Authorization: Bearer super_secret_jwt_12345"
        )
        logging.getLogger("aisearch.sample").error("Adapter failure")
    finally:
        app_logging.shutdown_app_logging()

    assert sys.excepthook is orig_excepthook
    content = log_path.read_text(encoding="utf-8")
    assert "hf_SecretAppToken123456" not in content
    assert "super_secret_jwt_12345" not in content
    assert "[REDACTED]" in content
    assert "Adapter failure" in content
    assert "uvicorn.error" not in content or "Header Authorization" in content


def test_excepthook_logs_unhandled_exception_and_bundle_includes_app_log(
    tmp_path: Path,
) -> None:
    traces_dir = tmp_path / "traces"
    cfg = adapters_config.TelemetryConfig(traces_dir=traces_dir)

    orig_excepthook = sys.excepthook
    log_path = app_logging.configure_app_logging(
        telemetry_cfg=cfg,
        enable_console=False,
        enqueue=False,
    )
    try:
        try:
            raise RuntimeError("boom hf_UnhandledToken987654")
        except RuntimeError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)
    finally:
        app_logging.shutdown_app_logging()

    assert sys.excepthook is orig_excepthook
    (traces_dir / "desktop_crash.log").write_text(
        "Crash with Bearer crash_secret_token_99999\n",
        encoding="utf-8",
    )

    t_logger = trace_logger.JsonlTraceLogger(telemetry_cfg=cfg)
    bundle_path = t_logger.export_diagnostic_bundle(tmp_path / "diag.zip")
    with zipfile.ZipFile(bundle_path, "r") as zf:
        names = set(zf.namelist())
        assert cfg.app_log_filename in names
        assert "desktop_crash.log" in names
        app_text = zf.read(cfg.app_log_filename).decode("utf-8")
        crash_text = zf.read("desktop_crash.log").decode("utf-8")

    assert "Unhandled exception" in app_text
    assert "hf_UnhandledToken987654" not in app_text
    assert "crash_secret_token_99999" not in crash_text
    assert "[REDACTED]" in crash_text
    assert log_path.is_file()


def test_log_duration_and_http_timing_middleware(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    cfg = adapters_config.TelemetryConfig(traces_dir=traces_dir)
    log_path = app_logging.configure_app_logging(
        telemetry_cfg=cfg,
        enable_console=False,
        enqueue=False,
    )
    try:
        with app_logging.log_duration("sample_op", workspace="global"):
            pass

        with (
            pytest.raises(ValueError, match="bad"),
            app_logging.log_duration("broken_op", std_logger=logging.getLogger("aisearch.t")),
        ):
            raise ValueError("bad")

        stub_facade = SimpleNamespace(
            init_global_workspace=lambda: SimpleNamespace(workspace_id="global"),
            list_chats=lambda _ws=None: [],
        )
        app = ui_server.create_app(
            facade=stub_facade,  # type: ignore[arg-type]
            app_token="tok-123",
            server_cfg=ui_config.ServerConfig(slow_request_warn_ms=5000.0),
        )
        client = TestClient(app)
        headers = {"X-App-Token": "tok-123"}
        assert client.get("/api/health", headers=headers).status_code == 200
        assert client.get("/api/chats", headers=headers).status_code == 200
    finally:
        app_logging.shutdown_app_logging()

    content = log_path.read_text(encoding="utf-8")
    assert "sample_op completed in " in content
    assert "(workspace=global)" in content
    assert "broken_op failed after " in content
    assert "HTTP GET /api/chats -> 200 in " in content
    assert "HTTP GET /api/health ->" not in content


def test_app_logging_suppresses_httpx_info_and_resets_levels_on_reconfigure(
    tmp_path: Path,
) -> None:
    cfg_default = adapters_config.TelemetryConfig(traces_dir=tmp_path / "run1")
    cfg_unfiltered = adapters_config.TelemetryConfig(
        traces_dir=tmp_path / "run2",
        logger_levels=(),
    )

    try:
        log_path_1 = app_logging.configure_app_logging(
            telemetry_cfg=cfg_default,
            enable_console=False,
            enqueue=False,
        )
        assert logging.getLogger("httpx").level == logging.WARNING
        logging.getLogger("httpx").info("httpx info spam")
        logging.getLogger("httpcore").info("httpcore info spam")
        logging.getLogger("uvicorn.access").info("uvicorn access info spam")
        logging.getLogger("httpx").warning("httpx warning event")

        content_1 = log_path_1.read_text(encoding="utf-8")
        assert "httpx info spam" not in content_1
        assert "httpcore info spam" not in content_1
        assert "uvicorn access info spam" not in content_1
        assert "httpx warning event" in content_1

        # Reconfigure without prior shutdown: previously set logger levels must reset to NOTSET.
        log_path_2 = app_logging.configure_app_logging(
            telemetry_cfg=cfg_unfiltered,
            enable_console=False,
            enqueue=False,
        )
        assert logging.getLogger("httpx").level == logging.NOTSET
        assert logging.getLogger("httpcore").level == logging.NOTSET
        assert logging.getLogger("uvicorn.access").level == logging.NOTSET

        logging.getLogger("httpx").info("httpx info allowed after reset")
        content_2 = log_path_2.read_text(encoding="utf-8")
        assert "httpx info allowed after reset" in content_2
    finally:
        app_logging.shutdown_app_logging()

    for name in cfg_default.intercepted_loggers:
        ext_logger = logging.getLogger(name)
        assert ext_logger.level == logging.NOTSET
        assert ext_logger.propagate is True
        assert ext_logger.handlers == []
