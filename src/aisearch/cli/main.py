"""Modular Headless CLI (`aisearch-cli`) over ApplicationFacade."""

from __future__ import annotations

import argparse
import inspect
import multiprocessing
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from aisearch.adapters.telemetry import app_logging
from aisearch.application import facade as app_facade
from aisearch.application import lifecycle
from aisearch.cli import config as cli_config
from aisearch.cli import formatters
from aisearch.core import config as core_config
from aisearch.domain import models


def _parse_role(raw_role: str) -> models.ModelRole:
    norm = raw_role.strip().lower()
    if norm in ("llm", "chat"):
        return models.ModelRole.LLM
    if norm in ("embedding", "emb", "embedder"):
        return models.ModelRole.EMBEDDING
    if norm == "ocr":
        return models.ModelRole.OCR
    raise ValueError(f"Неизвестная роль модели: {raw_role}")


def _resolve_workspace(
    facade: app_facade.ApplicationFacade,
    workspace_arg: str,
) -> models.Workspace:
    if not workspace_arg or workspace_arg == core_config.DEFAULT_WORKSPACE_ID:
        return facade.init_global_workspace()
    existing = facade.get_workspace(workspace_arg)
    if existing is not None:
        return existing
    candidate_path = Path(workspace_arg)
    if candidate_path.is_dir():
        return facade.open_custom_workspace(candidate_path)
    raise KeyError(f"Рабочее пространство или папка не найдена: {workspace_arg}")


def _handle_workspace(
    args: argparse.Namespace,
    facade: app_facade.ApplicationFacade,
    out_format: str,
) -> int:
    if args.list_workspaces:
        workspaces = facade.list_workspaces()
        if out_format == "json":
            print(formatters.to_json({"workspaces": workspaces}))
        elif not workspaces:
            print(formatters.format_workspace(facade.init_global_workspace(), out_format))
        else:
            rows = [
                [
                    w.workspace_id,
                    w.name,
                    w.mode.value,
                    str(w.root_path),
                    w.active_llm_model_id or "-",
                    w.active_embedding_model_id or "-",
                ]
                for w in workspaces
            ]
            print(formatters.render_table(["ID", "Name", "Mode", "Path", "LLM", "Embedder"], rows))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok

    if args.open_path:
        ws = facade.open_custom_workspace(Path(args.open_path), name=args.name)
    elif args.init_global:
        ws = facade.init_global_workspace()
    else:
        ws = _resolve_workspace(facade, args.workspace)

    print(formatters.format_workspace(ws, out_format))
    return cli_config.DEFAULT_CLI_CONFIG.exit_ok


def _handle_sources(
    args: argparse.Namespace,
    facade: app_facade.ApplicationFacade,
    out_format: str,
) -> int:
    action = args.sources_action
    if action == "toggle":
        updated = facade.toggle_source(args.source_id, enabled=args.enabled)
        if out_format == "json":
            print(formatters.to_json(updated))
        else:
            print(formatters.format_sources([updated], out_format))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok

    ws = _resolve_workspace(facade, args.workspace)
    if action == "list":
        if args.scan:
            sources = facade.scan_sources(ws.workspace_id)
        else:
            sources = facade.list_sources(ws.workspace_id)
        print(formatters.format_sources(sources, out_format))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok

    if action == "index":
        def _on_progress(ev: models.IndexingProgressEvent) -> None:
            if out_format != "json" and not args.quiet:
                if ev.total_chunks > 0:
                    print(
                        f"[{ev.file_name}] {ev.stage}: "
                        f"{ev.processed_chunks}/{ev.total_chunks} ({ev.percent:.1f}%)",
                        file=sys.stderr,
                    )
                elif ev.total_pages > 0:
                    print(
                        f"[{ev.file_name}] {ev.stage}: {ev.current_page}/{ev.total_pages}",
                        file=sys.stderr,
                    )
                elif ev.message:
                    print(f"[{ev.file_name}] {ev.status.value}: {ev.message}", file=sys.stderr)

        summary = facade.index_workspace(
            ws.workspace_id,
            on_progress=_on_progress,
            rescan=not args.no_rescan,
            retry_failed=args.retry_failed,
        )
        print(formatters.format_db_summary(summary, out_format))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok

    raise ValueError(f"Неизвестное действие sources: {action}")


def _handle_models(
    args: argparse.Namespace,
    facade: app_facade.ApplicationFacade,
    out_format: str,
) -> int:
    action = args.models_action
    ws = _resolve_workspace(facade, args.workspace)

    if action == "list":
        role_filter = _parse_role(args.role) if args.role else None
        profiles: list[models.ModelProfile] = []
        if role_filter in (None, models.ModelRole.LLM):
            profiles.extend(facade.list_llm_presets())
        if role_filter in (None, models.ModelRole.EMBEDDING):
            for emb in facade.list_embedding_presets():
                if emb.model_profile is not None:
                    profiles.append(emb.model_profile)
        print(
            formatters.format_models(
                profiles,
                out_format,
                active_llm_id=ws.active_llm_model_id,
                active_emb_id=ws.active_embedding_model_id,
            )
        )
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok

    if action == "check":
        role = _parse_role(args.role)
        hw = facade.get_hardware_info()
        if args.repo:
            files = facade.inspect_hf_repo(args.repo, hf_token=args.token)
            if out_format == "json":
                print(formatters.to_json({"hardware": hw, "files": files}))
            else:
                rows = [
                    [
                        f.filename,
                        f.quantization,
                        f"{f.size_bytes / (1024**3):.2f} GB",
                        "split" if f.is_split else "single",
                    ]
                    for f in files
                ]
                print(formatters.render_table(["File", "Quant", "Size", "Type"], rows))
            return cli_config.DEFAULT_CLI_CONFIG.exit_ok

        if not args.model_id:
            raise ValueError("Укажите <model_id> или --repo <url_or_repo>.")
        report = facade.check_model_compatibility(args.model_id, role=role)
        print(formatters.format_compatibility(hw, report, out_format))
        return (
            cli_config.DEFAULT_CLI_CONFIG.exit_ok
            if report.is_compatible
            else cli_config.DEFAULT_CLI_CONFIG.exit_insufficient_ram
        )

    if action == "download":
        role = _parse_role(args.role)
        profile = facade.download_hf_model(
            url_or_repo_or_preset=args.target,
            filename=args.filename,
            role=role,
            hf_token=args.token,
        )
        if out_format == "json":
            print(formatters.to_json(profile))
        else:
            print(f"Downloaded: {profile.model_id} -> {profile.local_path}")
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok

    if action == "select":
        role = _parse_role(args.role)
        if role == models.ModelRole.LLM:
            updated = facade.select_llm_model(ws.workspace_id, args.model_id)
            print(formatters.format_workspace(updated, out_format))
            return cli_config.DEFAULT_CLI_CONFIG.exit_ok
        if role == models.ModelRole.EMBEDDING:
            updated, warning = facade.select_embedding_model(ws.workspace_id, args.model_id)
            if out_format == "json":
                print(formatters.to_json({"workspace": updated, "warning": warning}))
            else:
                print(formatters.format_workspace(updated, out_format))
                if warning:
                    print(f"Warning: {warning}", file=sys.stderr)
            return cli_config.DEFAULT_CLI_CONFIG.exit_ok
        raise ValueError(f"Выбор модели для роли {role.value} не поддерживается.")

    raise ValueError(f"Неизвестное действие models: {action}")


def _handle_ask(
    args: argparse.Namespace,
    facade: app_facade.ApplicationFacade,
    out_format: str,
) -> int:
    ws = _resolve_workspace(facade, args.workspace)
    get_settings_fn = getattr(facade, "get_runtime_settings", None)
    saved = get_settings_fn() if callable(get_settings_fn) else models.RuntimeSettings()
    eff_temp = args.temperature if args.temperature is not None else saved.temperature
    eff_max_override = args.max_tokens if args.max_tokens is not None else saved.max_tokens
    eff_budget = (
        args.reasoning_budget if args.reasoning_budget is not None else saved.reasoning_budget
    )
    eff_style = (
        models.ResponseStyle.normalize(args.style)
        if args.style is not None
        else saved.response_style
    )
    gen_cfg = models.GenerationConfig(
        temperature=eff_temp,
        max_tokens=eff_max_override or 1024,
        max_tokens_override=eff_max_override,
        suppress_thinking=not args.reasoning,
        reasoning_budget=eff_budget,
        response_style=eff_style,
    )
    ask_kwargs: dict[str, Any] = {
        "gen_cfg": gen_cfg,
        "react_mode": args.react,
        "enable_thinking": args.reasoning,
    }
    if "n_ctx" in inspect.signature(facade.ask).parameters:
        ask_kwargs["n_ctx"] = args.n_ctx
    response = facade.ask(
        ws.workspace_id,
        args.question,
        **ask_kwargs,
    )
    print(formatters.format_rag_response(response, out_format))
    if args.fail_on_abstain and response.decision == models.AbstentionDecision.ABSTAIN:
        return cli_config.DEFAULT_CLI_CONFIG.exit_abstained
    return cli_config.DEFAULT_CLI_CONFIG.exit_ok


def _handle_db(
    args: argparse.Namespace,
    facade: app_facade.ApplicationFacade,
    out_format: str,
) -> int:
    ws = _resolve_workspace(facade, args.workspace)
    if args.db_action == "summary":
        summary = facade.get_db_summary(ws.workspace_id)
        print(formatters.format_db_summary(summary, out_format))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok
    if args.db_action == "prune":
        dropped = facade.prune_inactive_indexes(ws.workspace_id)
        if out_format == "json":
            print(formatters.to_json({"workspace_id": ws.workspace_id, "dropped_indexes": dropped}))
        else:
            print(f"Pruned inactive vector indexes: {dropped}")
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok
    raise ValueError(f"Неизвестное действие db: {args.db_action}")


def _handle_diagnose(
    args: argparse.Namespace,
    facade: app_facade.ApplicationFacade,
    out_format: str,
) -> int:
    if args.diagnose_action == "trace":
        if args.list_recent:
            traces = facade.list_recent_traces(limit=args.limit)
            if out_format == "json":
                print(formatters.to_json({"traces": traces}))
            elif not traces:
                print(cli_config.DEFAULT_CLI_MESSAGES.no_traces)
            else:
                rows = [
                    [
                        t.trace_id,
                        t.abstention_decision.value,
                        t.verification_result.verdict.value if t.verification_result else "-",
                        f"{t.max_dense_score:.3f}",
                        t.query,
                    ]
                    for t in traces
                ]
                print(
                    formatters.render_table(
                        ["Trace ID", "Decision", "Verdict", "Max Dense", "Query"],
                        rows,
                    )
                )
            return cli_config.DEFAULT_CLI_CONFIG.exit_ok

        trace: models.QueryTrace | None
        if args.trace_id:
            trace = facade.get_trace(args.trace_id)
            if trace is None:
                print(formatters.format_trace(None, out_format))
                return cli_config.DEFAULT_CLI_CONFIG.exit_not_found
        else:
            recent = facade.list_recent_traces(limit=1)
            trace = recent[0] if recent else None
        print(formatters.format_trace(trace, out_format))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok
    raise ValueError(f"Неизвестное действие diagnose: {args.diagnose_action}")


def _handle_settings(
    args: argparse.Namespace,
    facade: app_facade.ApplicationFacade,
    out_format: str,
) -> int:
    if args.settings_action == "show":
        settings = facade.get_runtime_settings()
        print(formatters.format_runtime_settings(settings, out_format))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok
    if args.settings_action == "set":
        kwargs: dict[str, Any] = {}
        if args.n_ctx is not None:
            kwargs["n_ctx"] = args.n_ctx
        if args.max_tokens_auto:
            kwargs["max_tokens"] = None
        elif args.max_tokens is not None:
            kwargs["max_tokens"] = args.max_tokens
        if args.reasoning_budget is not None:
            kwargs["reasoning_budget"] = args.reasoning_budget
        if args.temperature is not None:
            kwargs["temperature"] = args.temperature
        if args.style is not None:
            kwargs["response_style"] = args.style
        updated, restarted = facade.update_runtime_settings(**kwargs)
        print(formatters.format_runtime_settings(updated, out_format, restarted_llm=restarted))
        return cli_config.DEFAULT_CLI_CONFIG.exit_ok
    raise ValueError(f"Неизвестное действие settings: {args.settings_action}")


def _make_common_parent() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--workspace",
        default=argparse.SUPPRESS,
        help="Workspace ID ('global') or custom folder path",
    )
    parent.add_argument(
        "--root-dir",
        default=argparse.SUPPRESS,
        help="Optional application root directory containing data/",
    )
    parent.add_argument(
        "--format",
        choices=cli_config.DEFAULT_CLI_CONFIG.supported_formats,
        default=argparse.SUPPRESS,
        help="Output format (table or json)",
    )
    return parent


def build_parser() -> argparse.ArgumentParser:
    """Build modular argparse CLI parser for aisearch-cli."""
    cfg = cli_config.DEFAULT_CLI_CONFIG
    common = _make_common_parent()

    parser = argparse.ArgumentParser(
        prog=cfg.prog_name,
        description=cfg.description,
    )
    parser.add_argument(
        "--workspace",
        default=core_config.DEFAULT_WORKSPACE_ID,
        help="Workspace ID ('global') or custom folder path",
    )
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Optional application root directory containing data/",
    )
    parser.add_argument(
        "--format",
        choices=cfg.supported_formats,
        default=cfg.default_format,
        help="Output format (table or json)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # workspace
    ws_p = subparsers.add_parser("workspace", parents=[common], help="Manage workspaces")
    ws_p.add_argument("--init-global", action="store_true", help="Initialize global workspace")
    ws_p.add_argument("--open", dest="open_path", help="Open custom folder workspace")
    ws_p.add_argument("--name", help="Optional custom workspace display name")
    ws_p.add_argument("--list", dest="list_workspaces", action="store_true", help="List workspaces")
    ws_p.set_defaults(handler=_handle_workspace)

    # sources
    src_p = subparsers.add_parser("sources", parents=[common], help="Manage sources and indexing")
    src_sub = src_p.add_subparsers(dest="sources_action", required=True)

    src_list = src_sub.add_parser("list", parents=[common], help="List workspace sources")
    src_list.add_argument("--scan", action="store_true", help="Rescan directory before listing")
    src_list.set_defaults(handler=_handle_sources)

    src_toggle = src_sub.add_parser("toggle", parents=[common], help="Enable/disable a source")
    src_toggle.add_argument("source_id", help="Source identifier")
    toggle_grp = src_toggle.add_mutually_exclusive_group(required=True)
    toggle_grp.add_argument("--enable", dest="enabled", action="store_true")
    toggle_grp.add_argument("--disable", dest="enabled", action="store_false")
    src_toggle.set_defaults(handler=_handle_sources)

    src_idx = src_sub.add_parser("index", parents=[common], help="Run two-stage indexing")
    src_idx.add_argument("--no-rescan", action="store_true", help="Skip folder rescan")
    src_idx.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry previously failed files",
    )
    src_idx.add_argument("--quiet", action="store_true", help="Suppress stderr progress lines")
    src_idx.set_defaults(handler=_handle_sources)

    # models
    mdl_p = subparsers.add_parser("models", parents=[common], help="Inspect, download, and select")
    mdl_sub = mdl_p.add_subparsers(dest="models_action", required=True)

    mdl_list = mdl_sub.add_parser("list", parents=[common], help="List model presets")
    mdl_list.add_argument("--role", choices=("llm", "embedding"), default=None)
    mdl_list.set_defaults(handler=_handle_models)

    mdl_check = mdl_sub.add_parser("check", parents=[common], help="Check RAM/AVX2/HF repo")
    mdl_check.add_argument("model_id", nargs="?", default=None, help="Preset or model ID")
    mdl_check.add_argument("--role", choices=("llm", "embedding"), default="llm")
    mdl_check.add_argument("--repo", default=None, help="Hugging Face repo ID or URL to inspect")
    mdl_check.add_argument("--token", default=None, help="Optional Hugging Face token")
    mdl_check.set_defaults(handler=_handle_models)

    mdl_dl = mdl_sub.add_parser("download", parents=[common], help="Download preset or HF GGUF")
    mdl_dl.add_argument("target", help="Preset ID or Hugging Face URL/repo")
    mdl_dl.add_argument("--filename", default=None, help="Specific GGUF filename or shard 1")
    mdl_dl.add_argument("--role", choices=("llm", "embedding"), default="llm")
    mdl_dl.add_argument("--token", default=None, help="Optional Hugging Face token")
    mdl_dl.set_defaults(handler=_handle_models)

    mdl_sel = mdl_sub.add_parser("select", parents=[common], help="Select active LLM/embedding")
    mdl_sel.add_argument("model_id", help="Model ID to activate")
    mdl_sel.add_argument("--role", choices=("llm", "embedding"), default="llm")
    mdl_sel.set_defaults(handler=_handle_models)

    # ask
    ask_p = subparsers.add_parser("ask", parents=[common], help="Ask a factual question")
    ask_p.add_argument("question", help="User question")
    ask_p.add_argument("--temperature", type=float, default=None)
    ask_p.add_argument("--max-tokens", type=int, default=None)
    ask_p.add_argument(
        "--style",
        choices=("coherent", "extractive", "strict"),
        default=None,
        help="Response synthesis style (coherent or extractive)",
    )
    ask_p.add_argument(
        "--n-ctx",
        type=int,
        choices=core_config.ALLOWED_N_CTX,
        default=None,
        help="Override LLM context window size",
    )
    ask_p.add_argument(
        "--reasoning-budget",
        type=int,
        default=None,
        help="Override per-query reasoning token budget",
    )
    ask_p.add_argument(
        "--react",
        action="store_true",
        help="Enable multi-hop ReAct retrieval loop",
    )
    ask_p.add_argument(
        "--reasoning",
        "--thinking",
        dest="reasoning",
        action="store_true",
        help="Enable model reasoning/thinking budget",
    )
    ask_p.add_argument(
        "--fail-on-abstain",
        action="store_true",
        help="Return non-zero exit code when Abstention Gate rejects the query",
    )
    ask_p.set_defaults(handler=_handle_ask)

    # db
    db_p = subparsers.add_parser("db", parents=[common], help="Database inspection & maintenance")
    db_sub = db_p.add_subparsers(dest="db_action", required=True)
    db_sum = db_sub.add_parser("summary", parents=[common], help="Show database coverage summary")
    db_sum.set_defaults(handler=_handle_db)
    db_prune = db_sub.add_parser("prune", parents=[common], help="Drop unused vec0 tables + VACUUM")
    db_prune.set_defaults(handler=_handle_db)

    # diagnose
    diag_p = subparsers.add_parser("diagnose", parents=[common], help="Diagnostic trace tools")
    diag_sub = diag_p.add_subparsers(dest="diagnose_action", required=True)
    diag_trace = diag_sub.add_parser("trace", parents=[common], help="Inspect QueryTrace JSONL")
    diag_trace.add_argument("trace_id", nargs="?", default=None, help="Trace ID (default: latest)")
    diag_trace.add_argument("--list", dest="list_recent", action="store_true")
    diag_trace.add_argument("--limit", type=int, default=20)
    diag_trace.set_defaults(handler=_handle_diagnose)

    # settings
    settings_p = subparsers.add_parser(
        "settings",
        parents=[common],
        help="View or update persisted runtime generation settings",
    )
    settings_sub = settings_p.add_subparsers(dest="settings_action", required=True)
    settings_show = settings_sub.add_parser("show", parents=[common], help="Show settings")
    settings_show.set_defaults(handler=_handle_settings)
    settings_set = settings_sub.add_parser("set", parents=[common], help="Update settings")
    settings_set.add_argument("--n-ctx", type=int, choices=core_config.ALLOWED_N_CTX, default=None)
    settings_set.add_argument("--max-tokens", type=int, default=None)
    settings_set.add_argument(
        "--max-tokens-auto",
        action="store_true",
        help="Reset max_tokens to Auto (AdaptiveContext)",
    )
    settings_set.add_argument("--reasoning-budget", type=int, default=None)
    settings_set.add_argument("--temperature", type=float, default=None)
    settings_set.add_argument(
        "--style",
        choices=("coherent", "extractive", "strict"),
        default=None,
    )
    settings_set.set_defaults(handler=_handle_settings)

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    facade: app_facade.ApplicationFacade | None = None,
) -> int:
    """Parse arguments, execute command via ApplicationFacade, and return exit code."""
    cfg = cli_config.DEFAULT_CLI_CONFIG
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_format: str = args.format

    owns_facade = facade is None
    active_facade = facade
    root_path = Path(args.root_dir) if args.root_dir else None
    if owns_facade:
        app_logging.configure_app_logging(root_dir=root_path, enable_console=False)
    try:
        if active_facade is None:
            active_facade = app_facade.ApplicationFacade.create_default(root_dir=root_path)
        handler = args.handler
        return int(handler(args, active_facade, out_format))
    except lifecycle.InsufficientRAMError as exc:
        logger.warning("CLI insufficient RAM: {}", exc)
        _print_error(str(exc), out_format)
        return cfg.exit_insufficient_ram
    except (KeyError, NotADirectoryError, FileNotFoundError) as exc:
        logger.warning("CLI resource not found: {}", exc)
        _print_error(str(exc), out_format)
        return cfg.exit_not_found
    except Exception as exc:
        logger.opt(exception=exc).error("CLI command failed")
        _print_error(str(exc), out_format)
        return cfg.exit_error
    finally:
        if owns_facade and active_facade is not None:
            active_facade.shutdown()
        if owns_facade:
            app_logging.shutdown_app_logging()


def _print_error(message: str, out_format: str) -> None:
    if out_format == "json":
        print(formatters.to_json({"error": message}), file=sys.stderr)
    else:
        print(f"Error: {message}", file=sys.stderr)


def main() -> int:
    """Console entrypoint registered as `aisearch-cli`."""
    multiprocessing.freeze_support()
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
