"""Configuration dataclasses and UI/API constants for the desktop interface."""

import sys
from dataclasses import dataclass
from pathlib import Path


def _resolve_static_dir() -> Path:
    """Resolve UI static assets directory for both source and frozen PyInstaller builds."""
    local = Path(__file__).resolve().parent / "static"
    if local.is_dir():
        return local
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(str(meipass)) / "aisearch" / "ui" / "static"
        if bundled.is_dir():
            return bundled
    return local


@dataclass(frozen=True)
class DesktopWindowConfig:
    """Configuration for the pywebview desktop window."""

    title: str = "AI Search on CPU"
    width: int = 1280
    height: int = 820
    min_width: int = 960
    min_height: int = 640
    confirm_close: bool = False
    text_select: bool = True


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the local loopback FastAPI + SSE server."""

    host: str = "127.0.0.1"
    token_header: str = "X-App-Token"
    token_num_bytes: int = 32
    sse_heartbeat_seconds: float = 15.0
    static_dir: Path = _resolve_static_dir()
    index_filename: str = "index.html"
    startup_timeout_seconds: float = 10.0
    onnx_multimodal_backend: str = "onnx_multimodal_gemma"
    fastembed_backend: str = "fastembed"
    default_crop_mime_type: str = "image/png"
    crop_cache_control: str = "private, max-age=300"
    slow_request_warn_ms: float = 1000.0
    timing_skip_paths: tuple[str, ...] = ("/api/health",)
    low_ram_warning_threshold_mb: int = 18432


@dataclass(frozen=True)
class UIMessagesConfig:
    """Localized status labels and warnings rendered by the UI and API."""

    chat_locked_hint: str = (
        "Добавьте и проиндексируйте хотя бы один активный документ для разблокировки чата."
    )
    incomplete_coverage_template: str = (
        "Проиндексировано {indexed} из {total} активных источников. "
        "Ответы строятся по готовым документам."
    )
    uncalibrated_embedder_warning: str = (
        "Выбранный сторонний эмбеддер не имеет калиброванных порогов Abstention Gate "
        "(возможен сдвиг отсечения)."
    )
    status_searching: str = "Поиск по источникам..."
    status_generating: str = "Проверка источников..."
    status_verifying: str = "Сверка цитат..."
    status_verified: str = "Проверено"
    status_partial_mismatch: str = "Проверено с предупреждением"
    status_unverified_retract: str = "Отказ: утверждения не подтверждены источниками"
    status_abstained: str = "Недостаточно данных в выбранных документах"
    status_extractive_fallback: str = "Пограничная уверенность: показаны дословные фрагменты"
    embedder_rebuild_warning: str = (
        "Смена модели эмбеддингов потребует пересборки векторного индекса "
        "из сохранённого кэша текста (OCR не повторяется)."
    )
    auth_error_detail: str = "Недействительный или отсутствующий токен сессии X-App-Token."
    folder_dialog_title: str = "Выберите папку с документами"
    settings_saved: str = "Настройки сохранены."
    settings_saved_restarted: str = (
        "Настройки сохранены. LLM-сервер перезапущен с новым размером контекста."
    )
    settings_conflict_chat_active: str = (
        "Нельзя изменить настройки во время активного ответа в чате. "
        "Дождитесь завершения или остановите генерацию."
    )
    settings_ram_warning_16gb: str = (
        "На системах с 16 ГБ ОЗУ контекст 6144–8192 токенов увеличивает расход памяти "
        "под KV-кэш и может замедлить работу; смена n_ctx перезапускает llama-server."
    )


DEFAULT_WINDOW_CONFIG = DesktopWindowConfig()
DEFAULT_SERVER_CONFIG = ServerConfig()
DEFAULT_UI_MESSAGES = UIMessagesConfig()
