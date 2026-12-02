"""Configuration constants, exit codes, and display strings for the Headless CLI."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CLIConfig:
    """Configuration for aisearch-cli output formatting and exit codes."""

    prog_name: str = "aisearch-cli"
    description: str = "Локальный CPU-RAG ассистент по документам (Headless CLI)"
    default_format: str = "table"
    supported_formats: tuple[str, str] = ("table", "json")
    max_table_cell_chars: int = 64
    exit_ok: int = 0
    exit_error: int = 1
    exit_insufficient_ram: int = 2
    exit_abstained: int = 3
    exit_not_found: int = 4


@dataclass(frozen=True)
class CLIMessagesConfig:
    """User-facing CLI messages and table headers."""

    no_sources: str = "Источники в активном рабочем пространстве не найдены."
    no_models: str = "Профили моделей не найдены."
    no_traces: str = "Записи трассировки не найдены."
    chat_locked_error: str = (
        "Чат заблокирован: нет ни одного активного проиндексированного источника."
    )
    abstained_header: str = "Отказ от ответа (Abstention Gate):"
    extractive_header: str = "Пограничная зона (дословные фрагменты):"
    sources_indexed_ok: str = "Индексация завершена."
    settings_restarted_note: str = "LLM-сервер перезапущен из-за изменения n_ctx."


DEFAULT_CLI_CONFIG = CLIConfig()
DEFAULT_CLI_MESSAGES = CLIMessagesConfig()
