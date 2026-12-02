"""Typed configuration schemas and defaults for the core RAG domain logic."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "AI Search on CPU"
APP_DIR_NAME = "AISearchCPU"
DEFAULT_WORKSPACE_ID = "global"
DEFAULT_WORKSPACE_NAME = "Global Knowledge Base"
SUPPORTED_DOCUMENT_EXTENSIONS = frozenset({
    ".pdf",
    ".docx",
    ".xlsx",
    ".md",
    ".txt",
    ".csv",
    ".log",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
})
IGNORED_FILENAME_PREFIXES = ("~$", ".~")
IGNORED_EXTENSIONS = frozenset({".tmp", ".part", ".lock"})

ALLOWED_N_CTX: tuple[int, ...] = (4096, 6144, 8192)
MIN_TEMPERATURE: float = 0.0
MAX_TEMPERATURE: float = 1.0
MIN_MAX_TOKENS: int = 128
MAX_MAX_TOKENS: int = 4096
MIN_REASONING_BUDGET: int = 0
MAX_REASONING_BUDGET: int = 2048


@dataclass(frozen=True)
class CorePathsConfig:
    """Resolved filesystem paths for data, models, workspaces, and traces."""

    project_root: Path
    data_dir: Path
    global_docs_dir: Path
    models_dir: Path
    llm_models_dir: Path
    embedding_models_dir: Path
    ocr_models_dir: Path
    workspaces_dir: Path
    traces_dir: Path
    bin_dir: Path

    @classmethod
    def from_root(cls, root_dir: Path | None = None) -> CorePathsConfig:
        """Build path configuration rooted at project_root/data or LOCALAPPDATA fallback."""
        if root_dir is not None:
            project_root = root_dir.resolve()
            data_dir = project_root / "data"
        else:
            project_root, data_dir = cls._resolve_default_data_dir()
        models_dir = data_dir / "models"
        return cls(
            project_root=project_root,
            data_dir=data_dir,
            global_docs_dir=data_dir / "global_docs",
            models_dir=models_dir,
            llm_models_dir=models_dir / "llm",
            embedding_models_dir=models_dir / "embeddings",
            ocr_models_dir=models_dir / "ocr",
            workspaces_dir=data_dir / "workspaces",
            traces_dir=data_dir / "traces",
            bin_dir=data_dir / "bin",
        )

    @staticmethod
    def _resolve_default_data_dir() -> tuple[Path, Path]:
        """Resolve data_dir for source runs and PyInstaller frozen executables."""
        cwd_root = Path.cwd().resolve()
        candidates: list[Path] = []
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            candidates.append(exe_dir)
            candidates.append(cwd_root)
            repo_parent = exe_dir.parent.parent
            if (repo_parent / "data" / "bin").exists() or (
                repo_parent / "data" / "models"
            ).exists():
                candidates.append(repo_parent)
        else:
            candidates.append(cwd_root)

        for root in candidates:
            local_data = root / "data"
            if local_data.exists():
                return root, local_data

        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return cwd_root, Path(local_app_data) / APP_DIR_NAME
        return cwd_root, cwd_root / "data"


@dataclass(frozen=True)
class ChunkingConfig:
    """Deterministic text chunking and token-estimation settings."""

    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 180
    min_chunk_chars: int = 60
    chunking_version: str = "v1"
    chars_per_token_estimate: float = 3.5


@dataclass(frozen=True)
class SearchConfig:
    """Hybrid dense + FTS5 BM25 retrieval and RRF fusion parameters."""

    rrf_k: int = 60
    top_k_dense: int = 20
    top_k_bm25: int = 20
    top_k_final: int = 6
    max_context_chunks_tokens_16gb: int = 1200
    max_context_chunks_tokens_32gb: int = 1500


@dataclass(frozen=True)
class MemoryBudgetConfig:
    """Windows RAM safety reserves and disk space checks."""

    os_reserve_mb: int = 4000
    available_headroom_mb: int = 1500
    ram_budget_ratio: float = 0.85
    high_ram_threshold_mb: int = 24000
    disk_safety_multiplier: float = 1.2


@dataclass(frozen=True)
class CitationVerifierConfig:
    """Rules, thresholds, and messages for deterministic citation verification."""

    min_entity_length: int = 2
    min_sentence_length: int = 4
    ignore_capitalized_words: frozenset[str] = frozenset({
        "В", "Во", "На", "По", "Из", "За", "К", "Ко", "От", "До", "При", "Для", "Без",
        "Про", "Под", "Над", "Между", "Через", "После", "Перед", "Согласно", "Если",
        "Хотя", "Также", "Однако", "Таким", "Образом", "Кроме", "Всего", "Итого",
        "Вместе", "Далее", "Ниже", "Выше", "Здесь", "Там", "Это", "Этот", "Эта", "Эти",
        "Данные", "Документ", "Документы", "Источник", "Источники", "Таблица", "Раздел",
        "Глава", "Пункт", "Статья", "Лист", "Страница", "Ответ", "Информация",
        "The", "A", "An", "In", "On", "At", "By", "For", "From", "With", "Without",
        "According", "Based", "However", "Therefore", "Thus", "Also", "Additionally",
        "Furthermore", "Note", "See", "Section", "Table", "Page", "Document", "Source",
        "Answer", "This", "That", "These", "Those", "There", "Here", "If", "When",
    })
    abbreviations: frozenset[str] = frozenset({
        "г.", "гг.", "руб.", "коп.", "тыс.", "млн.", "млрд.", "стр.", "с.", "п.", "пп.",
        "ст.", "ч.", "гл.", "рис.", "табл.", "т.д.", "т.п.", "т.е.", "др.", "пр.",
        "ул.", "д.", "кв.", "обл.", "р-н.", "им.", "тел.", "факс.",
        "аббр.", "англ.", "лат.", "нем.", "фр.", "напр.", "см.", "ср.", "прил.", "прим.",
        "ред.", "изд.", "опр.", "яз.",
        "e.g.", "i.e.", "etc.", "vs.", "fig.", "sec.", "no.", "nos.", "pp.", "p.", "st.",
        "dr.", "mr.", "mrs.", "ms.", "inc.", "ltd.", "corp.",
    })
    verified_message_ru: str = "Проверено: все утверждения подтверждены цитатами из источников."
    partial_mismatch_message_ru: str = (
        "Частичное совпадение: некоторые утверждения или числа не подтверждены в цитатах."
    )
    unverified_retract_message_ru: str = (
        "Проверка источников не пройдена: ответ отклонён, так как ключевые факты не подтверждены "
        "фрагментами активных документов."
    )
    unverified_inline_warning_ru: str = "[Не подтверждено источником]"
    stemmer_ru_lang: str = "russian"
    stemmer_en_lang: str = "english"
    stem_min_length: int = 4
    inherit_paragraph_citations: bool = True
    min_paraphrase_stem_overlap: float = 0.35
    mask_latex_math: bool = True
    ignore_stem_stopwords: frozenset[str] = frozenset({
        "в", "во", "на", "по", "из", "за", "к", "ко", "от", "до", "при", "для", "без",
        "про", "под", "над", "между", "через", "после", "перед", "и", "а", "но", "или",
        "да", "не", "ни", "же", "ли", "бы", "то", "что", "чтобы", "как", "когда", "где",
        "если", "хотя", "также", "однако", "поэтому", "затем", "далее", "причем", "причём",
        "кроме", "того", "этого", "этот", "эта", "это", "эти", "тем", "его", "ее", "её",
        "их", "он", "она", "оно", "они", "все", "всё", "быть", "является", "может", "будет",
        "так", "уже", "еще", "ещё", "только", "лишь", "очень", "более", "менее", "таким",
        "образом", "например", "значит", "следовательно", "согласно", "вместе", "выше", "ниже",
        "the", "a", "an", "in", "on", "at", "by", "for", "from", "with", "without", "to",
        "of", "and", "or", "but", "not", "is", "are", "was", "were", "be", "been", "being",
        "as", "that", "this", "these", "those", "it", "its", "they", "their", "if", "when",
        "while", "also", "however", "thus", "therefore", "then", "moreover", "furthermore",
        "can", "may", "will", "would", "could", "should", "such", "into", "about", "than",
    })


@dataclass(frozen=True)
class ThinkingGuardConfig:
    """Thresholds, markers, and labels for loop detection, thought eviction, and continuation."""

    max_reasoning_chars: int = 2400
    ngram_words: int = 6
    max_ngram_repeats: int = 3
    min_chars_for_loop_check: int = 240
    compact_plan_max_chars: int = 550
    continuation_tail_chars: int = 900
    max_continuations: int = 2
    overlap_probe_chars: int = 120
    min_overlap_chars: int = 4
    min_word_boundary_overlap_chars: int = 2
    max_plan_lines: int = 6
    min_plan_line_chars: int = 12
    plan_jaccard_dedup_threshold: float = 0.8
    min_latex_block_chars: int = 10
    long_latex_block_chars: int = 24
    reason_none: str = ""
    reason_loop_detected: str = "loop_detected"
    reason_budget_exceeded: str = "budget_exceeded"
    latex_formula_markers: tuple[str, ...] = (
        "=",
        "+",
        "-",
        "/",
        "\\frac",
        "\\sum",
        "\\sqrt",
        "\\approx",
        "\\le",
        "\\ge",
        "\\cdot",
        "\\times",
    )
    self_correction_markers: tuple[str, ...] = (
        "self-correction",
        "self correction",
        "let me re-read",
        "let me reread",
        "let me double-check",
        "let me double check",
        "wait, let me",
        "final check:",
        "перепроверю ещё раз",
        "перепроверю еще раз",
    )
    noise_line_prefixes: tuple[str, ...] = (
        "wait",
        "let me re-read",
        "let me reread",
        "let me check",
        "let me double",
        "let me verify",
        "let's re-read",
        "let's reread",
        "let's double",
        "let's check again",
        "hmm",
        "hold on",
        "self-correction",
        "self correction",
        "final check",
        "double check",
        "double-check",
        "re-read",
        "reread",
        "подождите",
        "погодите",
        "стоп",
        "проверим еще раз",
        "проверим ещё раз",
        "перепроверим",
        "самопроверка",
        "финальная проверка",
    )
    noise_substrings: tuple[str, ...] = (
        "self-correction",
        "self correction",
        "let me re-read",
        "let me reread",
        "let me check again",
        "let me double check",
        "let me double-check",
        "wait, let me",
        "wait a second",
        "final check",
        "перепроверю ещё раз",
        "перепроверю еще раз",
        "давай перечитаю",
        "подожди, проверю",
    )
    markdown_strip_chars: str = "*_`#>-•—– \t"
    ellipsis: str = "..."


@dataclass(frozen=True)
class CoreConfig:
    """Aggregated configuration object for core services."""

    paths: CorePathsConfig = field(default_factory=CorePathsConfig.from_root)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    memory: MemoryBudgetConfig = field(default_factory=MemoryBudgetConfig)
    verifier: CitationVerifierConfig = field(default_factory=CitationVerifierConfig)
    thinking_guard: ThinkingGuardConfig = field(default_factory=ThinkingGuardConfig)


DEFAULT_CORE_CONFIG = CoreConfig()
