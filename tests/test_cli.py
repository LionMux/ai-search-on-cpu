"""Tests for Headless CLI (`aisearch-cli`) commands, JSON/table output, and exit codes."""

from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from aisearch.application import lifecycle
from aisearch.cli import config as cli_config
from aisearch.cli import formatters
from aisearch.cli import main as cli_main
from aisearch.domain import models


def _make_candidate(
    chunk_id: int = 1,
    source_name: str = "doc.txt",
    page_number: int | None = 2,
) -> models.RetrievalCandidate:
    chunk = models.SourceChunk(
        chunk_id=chunk_id,
        source_id="src-1",
        workspace_id="global",
        chunk_index=0,
        text="Бюджет равен 500 тыс. руб.",
        span=models.EvidenceSpan(page_number=page_number, char_start=0, char_end=26),
        chunking_version="v1",
        source_name=source_name,
        relative_path=source_name,
    )
    return models.RetrievalCandidate(
        chunk=chunk,
        dense_score=0.812,
        bm25_score=4.25,
        rrf_score=0.0321,
        rank_dense=1,
        rank_bm25=1,
    )


class _FakeCliFacade:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.ws = models.Workspace(
            workspace_id="global",
            name="Global Knowledge Base",
            mode=models.WorkspaceMode.GLOBAL,
            root_path=tmp_path / "global_docs",
            db_path=tmp_path / "workspace.db",
            created_at=datetime.now(),
            active_embedding_model_id="embeddinggemma-2-q8_0",
            active_llm_model_id="gemma-4-e4b-q4_k_m",
        )
        self.source = models.SourceDocument(
            source_id="src-1",
            workspace_id="global",
            file_path=tmp_path / "doc.txt",
            relative_path="doc.txt",
            file_name="doc.txt",
            extension=".txt",
            size_bytes=42,
            mtime_ns=1,
            file_sha256="a" * 64,
            enabled=True,
            status=models.SourceStatus.INDEXED,
        )
        self.trace = models.QueryTrace(
            trace_id="tr-cli-1",
            timestamp=datetime.now(),
            workspace_id="global",
            query="Какой бюджет?",
            active_source_ids=("src-1",),
            coverage=models.CoverageMetadata(1, 1, True),
            embedding_model_id="embeddinggemma-2-q8_0",
            llm_model_id="gemma-4-e4b-q4_k_m",
            is_calibrated=True,
            abstention_decision=models.AbstentionDecision.ANSWER,
            max_dense_score=0.81,
            hard_reject_threshold=0.34,
            answer_floor_threshold=0.50,
            top_candidates=(),
            verification_result=models.CitationCheckResult(
                verdict=models.VerificationVerdict.VERIFIED,
                sentences=(),
                cited_chunk_ids=(1,),
                verified_count=1,
                total_checked_count=1,
            ),
            ttft_ms=120.0,
            total_ms=340.0,
            tokens_per_sec=18.5,
        )
        self.abstain_next = False
        self.compat_ok = True
        self.workspaces_override: list[models.Workspace] | None = None
        self.extra_workspaces: dict[str, models.Workspace] = {}
        self.sources_override: list[models.SourceDocument] | None = None
        self.progress_events: list[models.IndexingProgressEvent] = []
        self.embedding_presets: list[models.EmbeddingProfile] = []
        self.repo_files: list[models.HFRepoFile] = []
        self.traces_override: list[models.QueryTrace] | None = None
        self.next_response: models.RagResponse | None = None
        self.last_gen_cfg: models.GenerationConfig | None = None
        self.list_sources_calls = 0
        self.scan_sources_calls = 0
        self.empty_summary_sources = False

    def init_global_workspace(self) -> models.Workspace:
        return self.ws

    def get_workspace(self, workspace_id: str) -> models.Workspace | None:
        if workspace_id == "global":
            return self.ws
        return self.extra_workspaces.get(workspace_id)

    def list_workspaces(self) -> list[models.Workspace]:
        if self.workspaces_override is not None:
            return list(self.workspaces_override)
        return [self.ws]

    def open_custom_workspace(self, folder_path: Path, name: str | None = None) -> models.Workspace:
        return models.Workspace(
            workspace_id="ws-custom",
            name=name or folder_path.name,
            mode=models.WorkspaceMode.CUSTOM_FOLDER,
            root_path=folder_path,
            db_path=self.root / "workspace.db",
            created_at=datetime.now(),
        )

    def scan_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        self.scan_sources_calls += 1
        if self.sources_override is not None:
            return list(self.sources_override)
        return [self.source]

    def list_sources(self, workspace_id: str) -> list[models.SourceDocument]:
        self.list_sources_calls += 1
        if self.sources_override is not None:
            return list(self.sources_override)
        return [self.source]

    def toggle_source(self, source_id: str, enabled: bool) -> models.SourceDocument:
        self.source = models.SourceDocument(
            source_id=self.source.source_id,
            workspace_id=self.source.workspace_id,
            file_path=self.source.file_path,
            relative_path=self.source.relative_path,
            file_name=self.source.file_name,
            extension=self.source.extension,
            size_bytes=self.source.size_bytes,
            mtime_ns=self.source.mtime_ns,
            file_sha256=self.source.file_sha256,
            enabled=enabled,
            status=self.source.status,
        )
        return self.source

    def index_workspace(
        self,
        workspace_id: str,
        on_progress: Any = None,
        rescan: bool = True,
        retry_failed: bool = False,
    ) -> models.DatabaseCoverageSummary:
        if on_progress is not None:
            for ev in self.progress_events:
                on_progress(ev)
        return self.get_db_summary(workspace_id)

    def get_db_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
        sources = () if self.empty_summary_sources else (self.source,)
        return models.DatabaseCoverageSummary(
            workspace_id=workspace_id,
            total_sources=len(sources),
            enabled_sources=1 if (sources and self.source.enabled) else 0,
            indexed_enabled_sources=1 if (sources and self.source.enabled) else 0,
            pending_enabled_sources=0,
            stale_enabled_sources=0,
            failed_enabled_sources=0,
            total_chunks=2 if sources else 0,
            active_embedding_model_id="embeddinggemma-2-q8_0",
            active_vector_index_id="idx-1",
            chat_unlocked=bool(sources) and self.source.enabled,
            is_complete=bool(sources) and self.source.enabled,
            sources=sources,
        )

    def prune_inactive_indexes(self, workspace_id: str) -> int:
        return 1

    def list_llm_presets(self) -> list[models.ModelProfile]:
        return [
            models.ModelProfile(
                model_id="gemma-4-e4b-q4_k_m",
                display_name="Gemma 4 E4B",
                role=models.ModelRole.LLM,
                repo_id="unsloth/gemma-4-E4B-it-GGUF",
                filename="gemma-4-E4B-it-Q4_K_M.gguf",
                quantization="Q4_K_M",
                estimated_ram_mb=5400,
                estimated_disk_mb=4800,
            )
        ]

    def list_embedding_presets(self) -> list[models.EmbeddingProfile]:
        return list(self.embedding_presets)

    def get_hardware_info(self) -> models.HardwareInfo:
        return models.HardwareInfo(16384, 9000, 7500, 6, 12, True, True, False, True, True, 40000)

    def inspect_hf_repo(
        self, url_or_repo: str, hf_token: str | None = None
    ) -> list[models.HFRepoFile]:
        return list(self.repo_files)

    def download_hf_model(
        self,
        url_or_repo_or_preset: str,
        filename: str | None = None,
        role: models.ModelRole = models.ModelRole.LLM,
        hf_token: str | None = None,
    ) -> models.ModelProfile:
        local = self.root / (filename or "downloaded.gguf")
        local.write_bytes(b"gguf")
        return models.ModelProfile(
            model_id=url_or_repo_or_preset,
            display_name="Downloaded Model",
            role=role,
            repo_id="unsloth/test-GGUF",
            filename=filename or "downloaded.gguf",
            quantization="Q4_K_M",
            estimated_ram_mb=2048,
            estimated_disk_mb=1800,
            local_path=local,
        )

    def check_model_compatibility(
        self, model_id_or_profile: str, role: models.ModelRole = models.ModelRole.LLM
    ) -> models.CompatibilityReport:
        return models.CompatibilityReport(
            is_compatible=self.compat_ok,
            ram_ok=self.compat_ok,
            avx2_ok=True,
            disk_ok=True,
            required_ram_mb=5400,
            effective_ram_budget_mb=7500 if self.compat_ok else 3000,
            deficit_gb=0.0 if self.compat_ok else 2.34,
        )

    def select_llm_model(self, workspace_id: str, model_id: str) -> models.Workspace:
        self.ws = models.Workspace(
            workspace_id=self.ws.workspace_id,
            name=self.ws.name,
            mode=self.ws.mode,
            root_path=self.ws.root_path,
            db_path=self.ws.db_path,
            created_at=self.ws.created_at,
            active_embedding_model_id=self.ws.active_embedding_model_id,
            active_llm_model_id=model_id,
        )
        return self.ws

    def select_embedding_model(
        self, workspace_id: str, model_id: str
    ) -> tuple[models.Workspace, str | None]:
        return self.ws, "Индекс будет пересобран."

    def ask(
        self,
        workspace_id: str,
        query: str,
        gen_cfg: models.GenerationConfig | None = None,
        react_mode: bool = False,
        enable_thinking: bool = False,
    ) -> models.RagResponse:
        self.last_gen_cfg = gen_cfg
        self.last_react_mode = react_mode
        self.last_enable_thinking = enable_thinking
        if self.next_response is not None:
            return self.next_response
        if self.abstain_next:
            return models.RagResponse(
                trace_id="tr-cli-abs",
                answer_text="Недостаточно данных.",
                decision=models.AbstentionDecision.ABSTAIN,
                candidates=(),
                verification=None,
                coverage=models.CoverageMetadata(1, 1, True),
            )
        return models.RagResponse(
            trace_id="tr-cli-1",
            answer_text="Бюджет равен 500 тыс. руб. [1].",
            decision=models.AbstentionDecision.ANSWER,
            candidates=(),
            verification=models.CitationCheckResult(
                verdict=models.VerificationVerdict.VERIFIED,
                sentences=(),
                cited_chunk_ids=(1,),
                verified_count=1,
                total_checked_count=1,
            ),
            coverage=models.CoverageMetadata(1, 1, True),
        )

    def get_trace(self, trace_id: str) -> models.QueryTrace | None:
        return self.trace if trace_id == "tr-cli-1" else None

    def list_recent_traces(self, limit: int = 20) -> list[models.QueryTrace]:
        if self.traces_override is not None:
            return list(self.traces_override)[:limit]
        return [self.trace]


def _run(argv: list[str], facade: _FakeCliFacade) -> int:
    return cli_main.run_cli(argv, facade=facade)  # type: ignore[arg-type]


def test_cli_json_and_table_commands_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)

    # Workspace init
    assert _run(["--format", "json", "workspace", "--init-global"], facade) == 0
    ws_json = json.loads(capsys.readouterr().out)
    assert ws_json["workspace_id"] == "global"

    # Sources list, toggle, index
    assert _run(["--format", "json", "sources", "list", "--scan"], facade) == 0
    assert json.loads(capsys.readouterr().out)["sources"][0]["source_id"] == "src-1"

    assert _run(["--format", "json", "sources", "toggle", "src-1", "--disable"], facade) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is False
    _run(["--format", "json", "sources", "toggle", "src-1", "--enable"], facade)
    capsys.readouterr()

    assert _run(["--format", "json", "sources", "index"], facade) == 0
    assert json.loads(capsys.readouterr().out)["chat_unlocked"] is True

    # Models list, check (insufficient RAM -> 2), select
    assert _run(["--format", "json", "models", "list"], facade) == 0
    assert json.loads(capsys.readouterr().out)["models"][0]["model_id"] == "gemma-4-e4b-q4_k_m"

    facade.compat_ok = False
    assert _run(["--format", "json", "models", "check", "gemma-4-e4b-q4_k_m"], facade) == 2
    capsys.readouterr()

    rc_sel = _run(
        ["--format", "json", "models", "select", "embeddinggemma-2-q8_0", "--role", "embedding"],
        facade,
    )
    assert rc_sel == 0
    assert "пересобран" in json.loads(capsys.readouterr().out)["warning"]

    # Ask (verified -> 0, fail-on-abstain -> exit_abstained=3)
    assert _run(["--format", "json", "ask", "Какой бюджет?"], facade) == 0
    ask_json = json.loads(capsys.readouterr().out)
    assert ask_json["decision"] == "ANSWER"
    assert ask_json["verification"]["verdict"] == "VERIFIED"

    facade.abstain_next = True
    rc_abs = _run(["--format", "json", "ask", "Неизвестное?", "--fail-on-abstain"], facade)
    assert rc_abs == 3
    capsys.readouterr()

    # DB summary & prune
    assert _run(["--format", "table", "db", "summary"], facade) == 0
    assert "Workspace: global" in capsys.readouterr().out
    assert _run(["--format", "json", "db", "prune"], facade) == 0
    assert json.loads(capsys.readouterr().out)["dropped_indexes"] == 1

    # Diagnose trace (found -> 0, missing -> exit_not_found=4)
    assert _run(["--format", "json", "diagnose", "trace", "tr-cli-1"], facade) == 0
    assert json.loads(capsys.readouterr().out)["trace"]["trace_id"] == "tr-cli-1"
    assert _run(["--format", "json", "diagnose", "trace", "missing"], facade) == 4
    capsys.readouterr()

    # InsufficientRAMError mapped to exit code 2
    def _raise_ram(*_a: Any, **_kw: Any) -> Any:
        raise lifecycle.InsufficientRAMError(6000, 3000, "No RAM")

    facade.ask = _raise_ram  # type: ignore[method-assign]
    assert _run(["--format", "json", "ask", "test"], facade) == 2


def test_workspace_list_open_and_resolve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)

    # --list json
    assert _run(["--format", "json", "workspace", "--list"], facade) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["workspaces"][0]["workspace_id"] == "global"

    # --list table
    assert _run(["--format", "table", "workspace", "--list"], facade) == 0
    table_out = capsys.readouterr().out
    assert "Global Knowledge Base" in table_out
    assert "ID" in table_out

    # --list empty falls back to global workspace table
    facade.workspaces_override = []
    assert _run(["--format", "table", "workspace", "--list"], facade) == 0
    empty_out = capsys.readouterr().out
    assert "global" in empty_out

    # --open <dir> --name
    custom_dir = tmp_path / "custom_docs"
    custom_dir.mkdir()
    assert _run(
        ["--format", "table", "workspace", "--open", str(custom_dir), "--name", "Project X"],
        facade,
    ) == 0
    open_out = capsys.readouterr().out
    assert "ws-custom" in open_out
    assert "Project X" in open_out

    # Default resolve by existing folder path
    assert _run(["--format", "table", "workspace", "--workspace", str(custom_dir)], facade) == 0
    resolved_dir_out = capsys.readouterr().out
    assert "ws-custom" in resolved_dir_out

    # Default resolve by known workspace ID from get_workspace
    facade.extra_workspaces["ws-extra"] = facade.open_custom_workspace(custom_dir, name="Extra WS")
    assert _run(["--format", "table", "workspace", "--workspace", "ws-extra"], facade) == 0
    assert "Extra WS" in capsys.readouterr().out

    # Unknown workspace raises KeyError -> exit_not_found (4)
    assert _run(
        ["--format", "table", "workspace", "--workspace", "nonexistent-ws-id"],
        facade,
    ) == cli_config.DEFAULT_CLI_CONFIG.exit_not_found
    err = capsys.readouterr().err
    assert "Error:" in err


def test_sources_list_toggle_and_index_progress(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)

    # sources list without --scan in table mode
    assert _run(["--format", "table", "sources", "list"], facade) == 0
    out = capsys.readouterr().out
    assert facade.list_sources_calls == 1
    assert facade.scan_sources_calls == 0
    assert "doc.txt" in out

    # sources list when empty
    facade.sources_override = []
    assert _run(["--format", "table", "sources", "list"], facade) == 0
    assert cli_config.DEFAULT_CLI_MESSAGES.no_sources in capsys.readouterr().out
    facade.sources_override = None

    # sources toggle in table mode
    assert _run(["--format", "table", "sources", "toggle", "src-1", "--disable"], facade) == 0
    toggle_out = capsys.readouterr().out
    assert "OFF" in toggle_out

    # sources index progress stderr (total_chunks > 0 priority, total_pages > 0, and message)
    facade.progress_events = [
        models.IndexingProgressEvent(
            workspace_id="global",
            source_id="src-0",
            file_name="vec.pdf",
            stage="embedding",
            current_page=2,
            total_pages=5,
            processed_chunks=4,
            total_chunks=10,
            percent=90.2,
            status=models.SourceStatus.INDEXING_TEXT,
            message="Векторы 4/10: vec.pdf",
        ),
        models.IndexingProgressEvent(
            workspace_id="global",
            source_id="src-1",
            file_name="scan.pdf",
            stage="ocr",
            current_page=2,
            total_pages=5,
            status=models.SourceStatus.OCR_RUNNING,
        ),
        models.IndexingProgressEvent(
            workspace_id="global",
            source_id="src-2",
            file_name="notes.txt",
            stage="extract",
            total_pages=0,
            status=models.SourceStatus.INDEXING_TEXT,
            message="chunking text",
        ),
    ]
    assert _run(["--format", "table", "sources", "index"], facade) == 0
    captured = capsys.readouterr()
    assert "[vec.pdf] embedding: 4/10 (90.2%)" in captured.err
    assert "[scan.pdf] ocr: 2/5" in captured.err
    assert "[notes.txt] INDEXING_TEXT: chunking text" in captured.err
    assert "Workspace: global" in captured.out

    # --quiet suppresses stderr progress lines
    assert _run(["--format", "table", "sources", "index", "--quiet"], facade) == 0
    assert capsys.readouterr().err == ""


def test_models_list_check_download_and_select(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)
    emb_local = tmp_path / "emb.gguf"
    emb_local.write_bytes(b"gguf")
    facade.embedding_presets = [
        models.EmbeddingProfile(
            model_id="embeddinggemma-2-q8_0",
            display_name="EmbeddingGemma 2",
            dimension=768,
            max_tokens=2048,
            model_profile=models.ModelProfile(
                model_id="embeddinggemma-2-q8_0",
                display_name="EmbeddingGemma 2",
                role=models.ModelRole.EMBEDDING,
                repo_id="unsloth/embeddinggemma",
                filename="emb.gguf",
                quantization="Q8_0",
                estimated_ram_mb=600,
                estimated_disk_mb=400,
                local_path=emb_local,
            ),
        )
    ]

    # models list table (all roles) & --role embedding
    assert _run(["--format", "table", "models", "list"], facade) == 0
    list_all = capsys.readouterr().out
    assert "gemma-4-e4b-q4_k_m" in list_all
    assert "embeddinggemma-2-q8_0" in list_all
    assert "yes" in list_all

    assert _run(["--format", "table", "models", "list", "--role", "embedding"], facade) == 0
    list_emb = capsys.readouterr().out
    assert "embeddinggemma-2-q8_0" in list_emb
    assert "gemma-4-e4b-q4_k_m" not in list_emb

    # empty models formatting
    assert formatters.format_models([], "table") == cli_config.DEFAULT_CLI_MESSAGES.no_models

    # models check --repo (json & table)
    facade.repo_files = [
        models.HFRepoFile(filename="model-Q4_K_M.gguf", quantization="Q4_K_M", size_bytes=2 << 30),
        models.HFRepoFile(
            filename="model-Q8_0-00001-of-00002.gguf",
            quantization="Q8_0",
            size_bytes=4 << 30,
            is_split=True,
        ),
    ]
    assert _run(["--format", "json", "models", "check", "--repo", "unsloth/test"], facade) == 0
    repo_json = json.loads(capsys.readouterr().out)
    assert len(repo_json["files"]) == 2

    assert _run(["--format", "table", "models", "check", "--repo", "unsloth/test"], facade) == 0
    repo_table = capsys.readouterr().out
    assert "single" in repo_table
    assert "split" in repo_table

    # models check <model_id> table output
    assert _run(["--format", "table", "models", "check", "gemma-4-e4b-q4_k_m"], facade) == 0
    assert "PASS" in capsys.readouterr().out

    # models check missing arg error -> exit code 1
    assert _run(["--format", "table", "models", "check"], facade) == 1
    assert "Error:" in capsys.readouterr().err

    # models download (json & table)
    assert _run(["--format", "json", "models", "download", "unsloth/test"], facade) == 0
    assert json.loads(capsys.readouterr().out)["model_id"] == "unsloth/test"

    assert _run(["--format", "table", "models", "download", "unsloth/test"], facade) == 0
    assert "Downloaded: unsloth/test" in capsys.readouterr().out

    # models select llm (json & table)
    assert _run(
        ["--format", "json", "models", "select", "gemma-4-e4b-q4_k_m", "--role", "llm"],
        facade,
    ) == 0
    assert json.loads(capsys.readouterr().out)["active_llm_model_id"] == "gemma-4-e4b-q4_k_m"

    assert _run(
        ["--format", "table", "models", "select", "gemma-4-e4b-q4_k_m", "--role", "llm"],
        facade,
    ) == 0
    assert "gemma-4-e4b-q4_k_m" in capsys.readouterr().out

    # models select embedding (table with warning in stderr)
    assert _run(
        ["--format", "table", "models", "select", "embeddinggemma-2-q8_0", "--role", "embedding"],
        facade,
    ) == 0
    sel_emb = capsys.readouterr()
    assert "global" in sel_emb.out
    assert "Warning: Индекс будет пересобран." in sel_emb.err


def test_ask_table_output_with_sources_and_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)
    facade.next_response = models.RagResponse(
        trace_id="tr-rich-1",
        answer_text="Бюджет 500 тыс. руб. [1].",
        decision=models.AbstentionDecision.ANSWER,
        candidates=(
            _make_candidate(chunk_id=1, source_name="budget.pdf", page_number=3),
            _make_candidate(chunk_id=2, source_name="notes.txt", page_number=None),
        ),
        verification=models.CitationCheckResult(
            verdict=models.VerificationVerdict.VERIFIED,
            sentences=(),
            cited_chunk_ids=(1,),
            verified_count=1,
            total_checked_count=1,
        ),
        coverage=models.CoverageMetadata(1, 2, False),
        diagnostics_summary="Diagnostics: dense=0.812 ttft=110ms",
        uncalibrated_warning=True,
    )

    rc = _run(
        [
            "--format",
            "table",
            "ask",
            "Какой бюджет?",
            "--temperature",
            "0.2",
            "--max-tokens",
            "256",
        ],
        facade,
    )
    assert rc == 0
    assert facade.last_gen_cfg is not None
    assert facade.last_gen_cfg.temperature == 0.2
    assert facade.last_gen_cfg.max_tokens == 256

    out = capsys.readouterr().out
    assert "Trace ID: tr-rich-1" in out
    assert "Verification: VERIFIED" in out
    assert "Warning: active embedding profile is uncalibrated." in out
    assert "Sources:" in out
    assert "[1] budget.pdf (p.3)" in out
    assert "[2] notes.txt (-)" in out
    assert "Diagnostics: dense=0.812 ttft=110ms" in out


def test_db_empty_summary_and_prune_table(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)
    facade.empty_summary_sources = True

    assert _run(["--format", "table", "db", "summary"], facade) == 0
    sum_out = capsys.readouterr().out
    assert cli_config.DEFAULT_CLI_MESSAGES.no_sources in sum_out

    assert _run(["--format", "table", "db", "prune"], facade) == 0
    assert "Pruned inactive vector indexes: 1" in capsys.readouterr().out


def test_diagnose_trace_list_table_and_latest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)
    facade.trace = models.QueryTrace(
        trace_id="tr-cli-1",
        timestamp=datetime.now(),
        workspace_id="global",
        query="Какой бюджет?",
        active_source_ids=("src-1",),
        coverage=models.CoverageMetadata(1, 1, True),
        embedding_model_id="embeddinggemma-2-q8_0",
        llm_model_id="gemma-4-e4b-q4_k_m",
        is_calibrated=True,
        abstention_decision=models.AbstentionDecision.ANSWER,
        max_dense_score=0.81,
        hard_reject_threshold=0.34,
        answer_floor_threshold=0.50,
        top_candidates=(_make_candidate(),),
        verification_result=facade.trace.verification_result,
        ttft_ms=120.0,
        total_ms=340.0,
        tokens_per_sec=18.5,
    )

    # --list json
    assert _run(["--format", "json", "diagnose", "trace", "--list", "--limit", "5"], facade) == 0
    assert json.loads(capsys.readouterr().out)["traces"][0]["trace_id"] == "tr-cli-1"

    # --list table
    assert _run(["--format", "table", "diagnose", "trace", "--list"], facade) == 0
    list_table = capsys.readouterr().out
    assert "Trace ID" in list_table
    assert "tr-cli-1" in list_table

    # --list table empty
    facade.traces_override = []
    assert _run(["--format", "table", "diagnose", "trace", "--list"], facade) == 0
    assert cli_config.DEFAULT_CLI_MESSAGES.no_traces in capsys.readouterr().out

    # latest trace without trace_id when empty
    assert _run(["--format", "table", "diagnose", "trace"], facade) == 0
    assert cli_config.DEFAULT_CLI_MESSAGES.no_traces in capsys.readouterr().out

    # latest trace without trace_id when present (table with top_candidates)
    facade.traces_override = None
    assert _run(["--format", "table", "diagnose", "trace"], facade) == 0
    trace_out = capsys.readouterr().out
    assert "Trace ID: tr-cli-1" in trace_out
    assert "doc.txt" in trace_out


def test_error_handling_and_formatter_edge_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facade = _FakeCliFacade(tmp_path)

    # Generic Exception -> exit code 1 + table stderr output
    def _raise_generic(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom")

    facade.ask = _raise_generic  # type: ignore[method-assign]
    assert _run(["--format", "table", "ask", "test"], facade) == 1
    assert "Error: boom" in capsys.readouterr().err

    # NotFound (FileNotFoundError) -> exit code 4
    def _raise_not_found(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("missing file")

    facade.list_sources = _raise_not_found  # type: ignore[method-assign]
    assert _run(["--format", "json", "sources", "list"], facade) == 4
    assert "missing file" in json.loads(capsys.readouterr().err)["error"]

    # _parse_role edge cases
    assert cli_main._parse_role("ocr") == models.ModelRole.OCR
    with pytest.raises(ValueError, match="Неизвестная роль"):
        cli_main._parse_role("unknown")

    # Formatters edge cases: truncation, Enum JSON, unsupported JSON type
    long_table = formatters.render_table(["Col"], [["x" * 20]], max_cell=8)
    assert "…" in long_table

    class _Color(Enum):
        RED = "red"

    assert json.loads(formatters.to_json({"color": _Color.RED}))["color"] == "red"
    with pytest.raises(TypeError, match="not JSON serializable"):
        formatters.to_json({"bad": object()})


class _FakeCliFacadeWithSettings(_FakeCliFacade):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.runtime_settings = models.RuntimeSettings(
            n_ctx=4096,
            max_tokens=None,
            reasoning_budget=512,
            temperature=0.05,
            response_style=models.ResponseStyle.COHERENT,
        )
        self.last_n_ctx: int | None = None

    def get_runtime_settings(self) -> models.RuntimeSettings:
        return self.runtime_settings

    def update_runtime_settings(
        self,
        *,
        n_ctx: int | None = None,
        max_tokens: int | None = None,
        reasoning_budget: int | None = None,
        temperature: float | None = None,
        response_style: str | models.ResponseStyle | None = None,
    ) -> tuple[models.RuntimeSettings, bool]:
        self.runtime_settings = models.RuntimeSettings(
            n_ctx=n_ctx if n_ctx is not None else self.runtime_settings.n_ctx,
            max_tokens=max_tokens,
            reasoning_budget=(
                reasoning_budget
                if reasoning_budget is not None
                else self.runtime_settings.reasoning_budget
            ),
            temperature=(
                temperature if temperature is not None else self.runtime_settings.temperature
            ),
            response_style=(
                models.ResponseStyle.normalize(response_style)
                if response_style is not None
                else self.runtime_settings.response_style
            ),
        )
        return self.runtime_settings, False

    def ask(
        self,
        workspace_id: str,
        query: str,
        gen_cfg: models.GenerationConfig | None = None,
        react_mode: bool = False,
        enable_thinking: bool = False,
        n_ctx: int | None = None,
    ) -> models.RagResponse:
        self.last_n_ctx = n_ctx
        return super().ask(
            workspace_id,
            query,
            gen_cfg=gen_cfg,
            react_mode=react_mode,
            enable_thinking=enable_thinking,
        )


def test_ask_partial_override_and_style_n_ctx_flags(tmp_path: Path) -> None:
    facade = _FakeCliFacadeWithSettings(tmp_path)

    # Partial --temperature must not set max_tokens to None
    assert _run(["--format", "json", "ask", "Вопрос", "--temperature", "0.15"], facade) == 0
    assert facade.last_gen_cfg is not None
    assert facade.last_gen_cfg.temperature == 0.15
    assert facade.last_gen_cfg.max_tokens == 1024
    assert facade.last_gen_cfg.max_tokens_override is None
    assert facade.last_gen_cfg.response_style == models.ResponseStyle.COHERENT

    # --style strict, --n-ctx, --reasoning-budget, --reasoning
    rc = _run(
        [
            "--format",
            "json",
            "ask",
            "Вопрос",
            "--style",
            "strict",
            "--n-ctx",
            "6144",
            "--reasoning-budget",
            "256",
            "--reasoning",
        ],
        facade,
    )
    assert rc == 0
    assert facade.last_n_ctx == 6144
    assert facade.last_gen_cfg is not None
    assert facade.last_gen_cfg.response_style == models.ResponseStyle.EXTRACTIVE
    assert facade.last_gen_cfg.reasoning_budget == 256
    assert facade.last_gen_cfg.suppress_thinking is False


def test_settings_cli_and_sqlite_facade_persistence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from aisearch.application import facade as app_facade

    facade1 = app_facade.ApplicationFacade.create_default(root_dir=tmp_path)
    try:
        assert cli_main.run_cli(["--format", "json", "settings", "show"], facade=facade1) == 0
        shown = json.loads(capsys.readouterr().out)
        assert shown["settings"]["n_ctx"] == 4096
        assert shown["settings"]["max_tokens"] is None
        assert shown["settings"]["response_style"] == "coherent"

        rc_set = cli_main.run_cli(
            [
                "--format",
                "json",
                "settings",
                "set",
                "--n-ctx",
                "6144",
                "--max-tokens",
                "1800",
                "--reasoning-budget",
                "256",
                "--temperature",
                "0.15",
                "--style",
                "extractive",
            ],
            facade=facade1,
        )
        assert rc_set == 0
        updated_out = json.loads(capsys.readouterr().out)
        assert updated_out["settings"]["n_ctx"] == 6144
        assert updated_out["settings"]["max_tokens"] == 1800
        assert updated_out["settings"]["reasoning_budget"] == 256
        assert updated_out["settings"]["temperature"] == 0.15
        assert updated_out["settings"]["response_style"] == "extractive"
        assert updated_out["restarted_llm"] is False
    finally:
        facade1.shutdown()

    # Re-open from the same SQLite DB to verify persistence
    facade2 = app_facade.ApplicationFacade.create_default(root_dir=tmp_path)
    try:
        persisted = facade2.get_runtime_settings()
        assert persisted == models.RuntimeSettings(
            n_ctx=6144,
            max_tokens=1800,
            reasoning_budget=256,
            temperature=0.15,
            response_style=models.ResponseStyle.EXTRACTIVE,
        )
        assert (
            cli_main.run_cli(
                ["--format", "table", "settings", "set", "--max-tokens-auto"],
                facade=facade2,
            )
            == 0
        )
        table_out = capsys.readouterr().out
        assert "Auto" in table_out
        assert facade2.get_runtime_settings().max_tokens is None
    finally:
        facade2.shutdown()
