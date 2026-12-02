"""Typed configuration defaults for Hugging Face GGUF discovery and downloads."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HFDownloaderConfig:
    """HTTP, disk-safety, and resumable download settings for Hugging Face GGUF weights."""

    hf_base_url: str = "https://huggingface.co"
    hf_tree_api_template: str = "https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true"
    hf_resolve_url_template: str = "https://huggingface.co/{repo_id}/resolve/main/{filename}"
    part_suffix: str = ".part"
    chunk_size_bytes: int = 1024 * 1024
    disk_safety_multiplier: float = 1.2
    http_timeout_s: float = 60.0
    http_connect_timeout_s: float = 15.0
    max_retries: int = 2
    user_agent: str = "AISearchCPU/0.1"
    insufficient_disk_msg: str = (
        "Недостаточно свободного места на диске в '{target_dir}': требуется {required_mb} МБ "
        "(с запасом 1.2x), доступно {free_mb} МБ."
    )
    sha256_mismatch_msg: str = (
        "Ошибка проверки SHA-256 для файла '{filename}': ожидалось {expected}, получено {actual}."
    )
    missing_shards_msg: str = (
        "Неполный набор split-GGUF шардов для '{filename}': найдено {found} из {expected}."
    )
    invalid_relpath_msg: str = "Небезопасный относительный путь файла: '{filename}'."
    empty_files_list_msg: str = "Список файлов для скачивания не должен быть пустым."
    cancelled_msg: str = "Загрузка модели отменена пользователем."


DEFAULT_HF_DOWNLOADER_CONFIG = HFDownloaderConfig()
