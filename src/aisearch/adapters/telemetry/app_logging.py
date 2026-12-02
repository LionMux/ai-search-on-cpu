"""Centralized application logging backed by Loguru with stdlib interception."""

from __future__ import annotations

import contextlib
import inspect
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

from loguru import logger

from aisearch.adapters import config
from aisearch.adapters.telemetry import trace_logger
from aisearch.core import config as core_config

_SysExceptHook = Callable[
    [type[BaseException], BaseException, TracebackType | None], Any
]
_LOG_LOCK = threading.RLock()
_PREV_SYS_EXCEPTHOOK: _SysExceptHook | None = None
_PREV_THREAD_EXCEPTHOOK: Callable[[threading.ExceptHookArgs], Any] | None = None
_HOOKS_INSTALLED = False
_CONFIGURED_LOGGERS: set[str] = set()
_PREV_ROOT_LEVEL: int | None = None


class _InterceptHandler(logging.Handler):
    """Route standard library logging records (uvicorn, httpx, adapters) into Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame = inspect.currentframe()
        depth = 0
        while frame is not None and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def _resolve_telemetry_config(
    telemetry_cfg: config.TelemetryConfig | None,
    root_dir: Path | None,
) -> config.TelemetryConfig:
    if telemetry_cfg is not None:
        return telemetry_cfg
    if root_dir is not None:
        paths = core_config.CorePathsConfig.from_root(root_dir)
        return config.TelemetryConfig(traces_dir=paths.traces_dir)
    return config.DEFAULT_ADAPTERS_CONFIG.telemetry


def _install_excepthooks() -> None:
    global _PREV_SYS_EXCEPTHOOK, _PREV_THREAD_EXCEPTHOOK, _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    prev_sys = sys.excepthook
    prev_thread = threading.excepthook
    _PREV_SYS_EXCEPTHOOK = prev_sys
    _PREV_THREAD_EXCEPTHOOK = prev_thread

    def _sys_hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> Any:
        if not issubclass(exc_type, KeyboardInterrupt):
            logger.opt(exception=(exc_type, exc_value, exc_tb)).critical(
                "Unhandled exception"
            )
        return prev_sys(exc_type, exc_value, exc_tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> Any:
        if args.exc_value is not None and not issubclass(args.exc_type, KeyboardInterrupt):
            thread_name = args.thread.name if args.thread is not None else "unknown"
            logger.opt(exception=(args.exc_type, args.exc_value, args.exc_traceback)).critical(
                "Unhandled exception in thread '{}'",
                thread_name,
            )
        return prev_thread(args)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook
    _HOOKS_INSTALLED = True


def _reset_configured_loggers() -> None:
    """Reset handlers, propagation, and levels of previously configured stdlib loggers."""
    for logger_name in _CONFIGURED_LOGGERS:
        ext_logger = logging.getLogger(logger_name)
        ext_logger.handlers = [
            h for h in ext_logger.handlers if not isinstance(h, _InterceptHandler)
        ]
        ext_logger.propagate = True
        ext_logger.setLevel(logging.NOTSET)
    _CONFIGURED_LOGGERS.clear()


def _restore_excepthooks() -> None:
    global _PREV_SYS_EXCEPTHOOK, _PREV_THREAD_EXCEPTHOOK, _HOOKS_INSTALLED
    if not _HOOKS_INSTALLED:
        return
    if _PREV_SYS_EXCEPTHOOK is not None:
        sys.excepthook = _PREV_SYS_EXCEPTHOOK
    if _PREV_THREAD_EXCEPTHOOK is not None:
        threading.excepthook = _PREV_THREAD_EXCEPTHOOK
    _PREV_SYS_EXCEPTHOOK = None
    _PREV_THREAD_EXCEPTHOOK = None
    _HOOKS_INSTALLED = False


def configure_app_logging(
    telemetry_cfg: config.TelemetryConfig | None = None,
    *,
    root_dir: Path | None = None,
    enable_console: bool = False,
    console_level: str = "WARNING",
    enqueue: bool = True,
    install_excepthooks: bool = True,
) -> Path:
    """Configure rotating Loguru file logging, secret redaction, and stdlib interception."""
    resolved = _resolve_telemetry_config(telemetry_cfg, root_dir)
    traces_dir = Path(resolved.traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)
    log_path = traces_dir / resolved.app_log_filename
    placeholder = resolved.redacted_placeholder

    with _LOG_LOCK:
        logger.remove()

        def _patch_record(record: Any) -> None:
            record["message"] = trace_logger.redact_text(str(record["message"]), placeholder)

        logger.configure(patcher=_patch_record)
        logger.add(
            log_path,
            level=resolved.app_log_level,
            format=resolved.app_log_format,
            rotation=resolved.app_log_rotation,
            retention=resolved.app_log_retention,
            compression=resolved.app_log_compression,
            encoding="utf-8",
            enqueue=enqueue,
            backtrace=True,
            diagnose=resolved.app_log_diagnose,
        )

        # Windowed PyInstaller builds (console=False) set sys.stderr to None on Windows.
        if enable_console and sys.stderr is not None:
            logger.add(
                sys.stderr,
                level=console_level,
                format=resolved.app_log_format,
                enqueue=False,
                backtrace=True,
                diagnose=resolved.app_log_diagnose,
            )

        global _PREV_ROOT_LEVEL
        root_logger = logging.getLogger()
        if _PREV_ROOT_LEVEL is None:
            _PREV_ROOT_LEVEL = root_logger.level

        _reset_configured_loggers()

        intercept = _InterceptHandler()
        logging.basicConfig(handlers=[intercept], level=logging.INFO, force=True)
        for logger_name in resolved.intercepted_loggers:
            ext_logger = logging.getLogger(logger_name)
            ext_logger.setLevel(logging.NOTSET)
            ext_logger.handlers = [intercept]
            ext_logger.propagate = False
            _CONFIGURED_LOGGERS.add(logger_name)

        for logger_name, level_name in resolved.logger_levels:
            logging.getLogger(logger_name).setLevel(level_name)
            _CONFIGURED_LOGGERS.add(logger_name)

        if install_excepthooks:
            _install_excepthooks()

    return log_path


def shutdown_app_logging() -> None:
    """Flush queued Loguru messages, detach sinks, and restore global exception hooks."""
    global _PREV_ROOT_LEVEL
    with _LOG_LOCK:
        logger.complete()
        logger.remove()
        _reset_configured_loggers()
        root_logger = logging.getLogger()
        root_logger.handlers = [
            h for h in root_logger.handlers if not isinstance(h, _InterceptHandler)
        ]
        if _PREV_ROOT_LEVEL is not None:
            root_logger.setLevel(_PREV_ROOT_LEVEL)
            _PREV_ROOT_LEVEL = None
        _restore_excepthooks()


@contextlib.contextmanager
def log_duration(
    operation: str,
    *,
    std_logger: logging.Logger | None = None,
    **fields: Any,
) -> Iterator[None]:
    """Measure elapsed wall-clock time of an operation and log it in milliseconds."""
    started_at = time.perf_counter()
    details = " ".join(f"{k}={v}" for k, v in fields.items())
    suffix = f" ({details})" if details else ""
    try:
        yield
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if std_logger is not None:
            std_logger.warning(
                "%s failed after %.1f ms%s: %s",
                operation,
                elapsed_ms,
                suffix,
                exc,
            )
        else:
            logger.warning("{} failed after {:.1f} ms{}: {}", operation, elapsed_ms, suffix, exc)
        raise
    else:
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if std_logger is not None:
            std_logger.info("%s completed in %.1f ms%s", operation, elapsed_ms, suffix)
        else:
            logger.info("{} completed in {:.1f} ms{}", operation, elapsed_ms, suffix)
