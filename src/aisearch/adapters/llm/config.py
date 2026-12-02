"""Typed configuration defaults for the llama-server.exe LLM adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

APP_DATA_BIN_SUBPATH = Path("AISearchCPU") / "bin" / "llama-server.exe"
LOCAL_BIN_REL_PATH = Path("data") / "bin" / "llama-server.exe"
EXECUTABLE_NAMES = ("llama-server.exe", "llama-server")
LOCALHOST = "127.0.0.1"


@dataclass(frozen=True)
class LlamaServerConfig:
    """Configuration for locating, launching, querying, and stopping llama-server.exe."""

    local_binary_path: Path = LOCAL_BIN_REL_PATH
    explicit_binary_path: Path | None = None
    health_endpoint: str = "/health"
    chat_completions_endpoint: str = "/v1/chat/completions"
    embeddings_endpoint: str = "/v1/embeddings"
    startup_poll_interval_s: float = 0.2
    http_request_timeout_s: float = 300.0
    http_connect_timeout_s: float = 5.0
    stop_timeout_s: float = 5.0
    kill_wait_timeout_s: float = 2.0
    log_ring_buffer_lines: int = 200
    default_n_ctx: int = 4096
    default_kv_cache_type: str = "q8_0"
    default_flash_attn: str = "on"
    default_batch_size: int = 1024
    default_ubatch_size: int = 512
    embedding_ubatch_size: int = 1024
    embedding_parallel_slots: int = 1
    default_thinking_kwargs: tuple[tuple[str, bool], ...] = (
        ("enable_thinking", False),
        ("thinking", False),
    )
    default_enable_thinking_kwargs: tuple[tuple[str, bool], ...] = (
        ("enable_thinking", True),
        ("thinking", True),
    )
    default_reasoning_budget: int = 512
    default_reasoning_budget_message: str = (
        "\nАнализ завершён. Перехожу к точному структурированному ответу со ссылками."
    )
    cli_reasoning_budget_flag: str = "--reasoning-budget"
    cli_reasoning_budget_message_flag: str = "--reasoning-budget-message"
    payload_reasoning_budget_key: str = "reasoning_budget_tokens"
    default_finish_reason: str = "stop"
    binary_not_found_msg: str = (
        "Не найден исполняемый файл llama-server.exe. Проверены пути: {checked}"
    )
    process_exited_early_msg: str = (
        "Процесс llama-server.exe завершился до готовности (код {code}). Лог:\n{logs}"
    )
    startup_timeout_msg: str = (
        "Превышено время ожидания запуска llama-server.exe ({timeout_s} с). Лог:\n{logs}"
    )
    server_not_running_msg: str = "Сервер llama-server.exe не запущен."


DEFAULT_LLAMA_SERVER_CONFIG = LlamaServerConfig()
