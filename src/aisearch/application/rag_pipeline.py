"""End-to-end RAG query pipeline: Hybrid Search -> Abstention Gate -> Stream -> Verify."""

from __future__ import annotations

import contextlib
import logging
import math
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import psutil

import aisearch.core.adaptive_context as adaptive_context
import aisearch.core.chunker as chunker
import aisearch.core.citation_verifier as citation_verifier
import aisearch.core.config as core_config
import aisearch.core.prompts as prompts
import aisearch.core.thinking_guard as thinking_guard
from aisearch.application import config, lifecycle
from aisearch.domain import models
from aisearch.ports import interfaces

_LOGGER = logging.getLogger(__name__)


class _PassCancelToken(models.CancelToken):
    """Local cancellation token linked to an upstream user CancelToken."""

    def __init__(self, parent: models.CancelToken) -> None:
        super().__init__()
        self._parent = parent

    def is_cancelled(self) -> bool:
        return super().is_cancelled() or self._parent.is_cancelled()

    def raise_if_cancelled(self, message: str = "Operation cancelled by user") -> None:
        self._parent.raise_if_cancelled(message)
        super().raise_if_cancelled(message)


@dataclass
class _GenerationState:
    """Mutable streaming accumulators shared across generation passes."""

    started_at: float
    first_token_ms: float | None = None
    token_chunks: list[str] = field(default_factory=list)
    reasoning_chunks: list[str] = field(default_factory=list)
    completion_tokens: int = 0
    last_finish_reason: str | None = None
    eviction_decision: thinking_guard.ThinkingGuardDecision | None = None


class RagPipeline:
    """Executes factual Q&A with calibrated abstention, extractive fallback, and verification."""

    def __init__(
        self,
        store: interfaces.KnowledgeStore,
        llm_provider: interfaces.LLMProvider,
        lifecycle_mgr: lifecycle.DefaultModelLifecycleManager,
        hardware_probe: interfaces.HardwareProbe,
        trace_logger: interfaces.TraceLogger | None = None,
        rag_cfg: config.RagPipelineConfig = config.DEFAULT_APPLICATION_CONFIG.rag,
        verifier: citation_verifier.CitationVerifier | None = None,
        text_chunker: chunker.TextChunker | None = None,
        prompt_templates: prompts.PromptTemplates = prompts.DEFAULT_PROMPT_TEMPLATES,
        thinking_guard_cfg: core_config.ThinkingGuardConfig | None = None,
    ) -> None:
        self._store = store
        self._llm = llm_provider
        self._lifecycle = lifecycle_mgr
        self._probe = hardware_probe
        self._trace_logger = trace_logger
        self._cfg = rag_cfg
        self._verifier = verifier or citation_verifier.CitationVerifier()
        self._chunker = text_chunker or chunker.TextChunker()
        self._templates = prompt_templates
        self._thinking_guard_cfg = thinking_guard_cfg or rag_cfg.thinking_guard

    def stream_ask(
        self,
        workspace: models.Workspace,
        query: str,
        embedder: interfaces.EmbeddingProvider,
        llm_profile: models.ModelProfile,
        runtime_cfg: models.LLMRuntimeConfig,
        gen_cfg: models.GenerationConfig | None = None,
        cancel: models.CancelToken | None = None,
        history: Sequence[models.ChatMessage] = (),
        react_mode: bool = False,
        enable_thinking: bool = False,
    ) -> Iterator[models.RagStreamEvent]:
        """Stream RAG events: search/gate -> token deltas -> deterministic citation check."""
        active_cancel = cancel or models.CancelToken()
        active_cancel.raise_if_cancelled()

        started_at = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]

        summary = self._store.get_coverage_summary(workspace.workspace_id)
        coverage = self._build_coverage_metadata(summary)
        active_source_ids = tuple(
            src.source_id
            for src in summary.sources
            if src.enabled and src.status == models.SourceStatus.INDEXED
        )

        if not summary.chat_unlocked or not active_source_ids:
            yield models.RagStreamEvent(
                event_type="abstain",
                text=self._cfg.chat_locked_msg,
                status_label=self._cfg.abstained_label,
                decision=models.AbstentionDecision.ABSTAIN,
                coverage=coverage,
                trace_id=trace_id,
            )
            return

        vec_index = self._resolve_ready_vector_index(
            workspace=workspace,
            embedder=embedder,
            summary=summary,
        )
        if vec_index is None:
            yield models.RagStreamEvent(
                event_type="abstain",
                text=self._cfg.index_rebuild_required_msg.format(
                    model_id=embedder.profile.model_id
                ),
                status_label=self._cfg.abstained_label,
                decision=models.AbstentionDecision.ABSTAIN,
                coverage=coverage,
                trace_id=trace_id,
            )
            return

        self._lifecycle.ensure_embedder_ready(embedder)
        emb_profile = embedder.profile
        thresholds = emb_profile.abstention_thresholds
        is_calibrated = emb_profile.is_calibrated and thresholds.is_calibrated
        lang = prompts.detect_query_language(query)
        response_style = models.ResponseStyle.normalize(
            gen_cfg.response_style if gen_cfg is not None else self._cfg.default_response_style
        )
        fts_preview_fn = getattr(self._store, "build_fts_query_preview", None)

        def _run_search_step(
            step_idx: int,
            step_query: str,
            rationale: str = "",
        ) -> tuple[list[models.RetrievalCandidate], models.RetrievalStep]:
            q_vec = embedder.embed_query(step_query)
            hits = list(
                self._store.hybrid_search(
                    workspace_id=workspace.workspace_id,
                    index_id=vec_index.index_id,
                    query=step_query,
                    query_vec=q_vec,
                    active_source_ids=active_source_ids,
                    top_k=max(self._cfg.top_k_final, 14),
                    top_k_dense=self._cfg.top_k_dense,
                    top_k_bm25=self._cfg.top_k_bm25,
                    rrf_k=self._cfg.rrf_k,
                )
            )
            step_max = max((c.dense_score for c in hits), default=0.0)
            fts_q = str(fts_preview_fn(step_query)) if callable(fts_preview_fn) else step_query
            step_info = models.RetrievalStep(
                step_index=step_idx,
                query=step_query,
                embedding_query=f"{emb_profile.query_prefix}{step_query}",
                fts_query=fts_q,
                found_count=len(hits),
                max_dense_score=step_max,
                rationale=rationale,
            )
            return hits, step_info

        retrieval_started = time.perf_counter()
        initial_query = adaptive_context.enrich_followup_query(query, history)
        initial_hits, step1 = _run_search_step(1, initial_query)
        steps: list[models.RetrievalStep] = [step1]
        merged_by_id: dict[int, models.RetrievalCandidate] = {}
        for cand in initial_hits:
            cid = cand.chunk.chunk_id if cand.chunk.chunk_id is not None else cand.chunk.chunk_index
            merged_by_id[cid] = cand

        candidates = tuple(
            sorted(
                merged_by_id.values(),
                key=lambda c: (c.dense_score, c.rrf_score),
                reverse=True,
            )
        )
        max_dense_score = max((c.dense_score for c in candidates), default=0.0)
        embedding_query = step1.embedding_query
        fts_query = step1.fts_query

        def _make_debug(
            dec: models.AbstentionDecision,
            debug_candidates: tuple[models.RetrievalCandidate, ...],
            selection: adaptive_context.AdaptiveSelectionResult | None = None,
        ) -> models.RetrievalDebugInfo:
            return models.RetrievalDebugInfo(
                raw_query=query,
                embedding_query=embedding_query,
                fts_query=fts_query,
                embedding_model_id=emb_profile.model_id,
                active_sources_count=len(active_source_ids),
                max_dense_score=max_dense_score,
                hard_reject_threshold=thresholds.hard_reject_threshold,
                answer_floor_threshold=thresholds.answer_floor_threshold,
                decision=dec,
                candidates=debug_candidates,
                steps=tuple(steps),
                react_mode=react_mode,
                selected_count=len(selection.selected) if selection else len(debug_candidates),
                target_max_tokens=selection.target_max_tokens if selection else 0,
                score_cutoff=selection.score_cutoff if selection else 0.0,
                detail_mode=selection.detail_mode if selection else "concise",
                response_style=response_style.value,
            )

        if react_mode:
            self._lifecycle.enter_phase(
                models.Phase.CHAT, required_ram_mb=llm_profile.estimated_ram_mb
            )
            try:
                self._lifecycle.ensure_llm_ready(llm_profile, runtime_cfg)
                for step_num in range(2, 6):
                    active_cancel.raise_if_cancelled()
                    next_query, thought = self._plan_react_query(
                        query=query,
                        history=history,
                        steps=steps,
                        candidates=candidates[:6],
                        answer_floor=thresholds.answer_floor_threshold,
                        cancel=active_cancel,
                    )
                    if not next_query:
                        break
                    yield models.RagStreamEvent(
                        event_type="status",
                        status_label=f"Агентный поиск (шаг {step_num}/5): {next_query[:56]}",
                        decision=models.AbstentionDecision.ANSWER,
                        candidates=candidates[:6],
                        coverage=coverage,
                        trace_id=trace_id,
                        retrieval_debug=_make_debug(
                            models.AbstentionDecision.ANSWER, candidates[:8]
                        ),
                    )
                    extra_hits, extra_step = _run_search_step(
                        step_num, next_query, rationale=thought or "ReAct"
                    )
                    steps.append(extra_step)
                    for cand in extra_hits:
                        cid = (
                            cand.chunk.chunk_id
                            if cand.chunk.chunk_id is not None
                            else cand.chunk.chunk_index
                        )
                        prev = merged_by_id.get(cid)
                        if prev is None or cand.dense_score > prev.dense_score:
                            merged_by_id[cid] = cand
                    candidates = tuple(
                        sorted(
                            merged_by_id.values(),
                            key=lambda c: (c.dense_score, c.rrf_score),
                            reverse=True,
                        )
                    )
                    max_dense_score = max((c.dense_score for c in candidates), default=0.0)
            finally:
                self._lifecycle.release_phase(models.Phase.CHAT)

        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000.0
        if not candidates or max_dense_score < thresholds.hard_reject_threshold:
            abstain_text = self._format_abstention_text(
                lang=lang,
                summary=summary,
                max_score=max_dense_score,
                thresholds=thresholds,
                is_calibrated=is_calibrated,
            )
            self._record_trace(
                trace_id=trace_id,
                workspace=workspace,
                query=query,
                active_source_ids=active_source_ids,
                coverage=coverage,
                emb_profile=emb_profile,
                llm_model_id=None,
                is_calibrated=is_calibrated,
                decision=models.AbstentionDecision.ABSTAIN,
                max_dense_score=max_dense_score,
                candidates=candidates,
                verification=None,
                ttft_ms=None,
                total_ms=(time.perf_counter() - started_at) * 1000.0,
                tokens_per_sec=None,
                retrieval_ms=retrieval_ms,
            )
            yield models.RagStreamEvent(
                event_type="abstain",
                text=abstain_text,
                status_label=self._cfg.abstained_label,
                decision=models.AbstentionDecision.ABSTAIN,
                candidates=candidates,
                coverage=coverage,
                trace_id=trace_id,
                retrieval_debug=_make_debug(models.AbstentionDecision.ABSTAIN, candidates),
            )
            return

        if max_dense_score < thresholds.answer_floor_threshold:
            extractive_text = self._format_extractive_fallback(
                lang=lang,
                candidates=candidates,
                is_calibrated=is_calibrated,
            )
            self._record_trace(
                trace_id=trace_id,
                workspace=workspace,
                query=query,
                active_source_ids=active_source_ids,
                coverage=coverage,
                emb_profile=emb_profile,
                llm_model_id=None,
                is_calibrated=is_calibrated,
                decision=models.AbstentionDecision.EXTRACTIVE_FALLBACK,
                max_dense_score=max_dense_score,
                candidates=candidates,
                verification=None,
                ttft_ms=None,
                total_ms=(time.perf_counter() - started_at) * 1000.0,
                tokens_per_sec=None,
                retrieval_ms=retrieval_ms,
            )
            yield models.RagStreamEvent(
                event_type="extractive",
                text=extractive_text,
                status_label=self._cfg.extractive_fallback_label,
                decision=models.AbstentionDecision.EXTRACTIVE_FALLBACK,
                candidates=candidates,
                coverage=coverage,
                trace_id=trace_id,
                retrieval_debug=_make_debug(
                    models.AbstentionDecision.EXTRACTIVE_FALLBACK, candidates
                ),
            )
            return

        # On 16 GB hosts with tight RAM, stop the embedding process if total exceeds budget
        if not react_mode and self._lifecycle.is_low_ram_host():
            budget_mb = self._lifecycle.effective_ram_budget_mb()
            if llm_profile.estimated_ram_mb > budget_mb:
                self._lifecycle.stop_embedder()

        self._lifecycle.enter_phase(models.Phase.CHAT, required_ram_mb=llm_profile.estimated_ram_mb)
        gen_state = _GenerationState(started_at=started_at)
        error_msg: str | None = None
        selected: tuple[models.RetrievalCandidate, ...] = ()
        selection: adaptive_context.AdaptiveSelectionResult | None = None

        try:
            self._lifecycle.ensure_llm_ready(llm_profile, runtime_cfg)

            adaptive_cfg = adaptive_context.DEFAULT_ADAPTIVE_CONFIG
            hw = self._probe.probe()
            ram_budget = (
                adaptive_cfg.max_context_tokens_32gb
                if hw.total_ram_mb >= self._cfg.high_ram_threshold_mb
                else adaptive_cfg.max_context_tokens_16gb
            )
            effective_n_ctx = (
                runtime_cfg.n_ctx if runtime_cfg.n_ctx > 0 else self._cfg.default_n_ctx
            )
            token_budget = min(
                ram_budget,
                max(
                    self._cfg.min_context_token_budget,
                    int(effective_n_ctx * self._cfg.context_budget_ctx_ratio),
                ),
            )
            selection = adaptive_context.select_adaptive_context(
                candidates=candidates,
                query=query,
                answer_floor_threshold=thresholds.answer_floor_threshold,
                token_budget=token_budget,
                cfg=adaptive_cfg,
                response_style=response_style,
            )
            selected = selection.selected
            answer_debug = _make_debug(models.AbstentionDecision.ANSWER, selected, selection)

            messages = prompts.build_rag_messages(
                query=query,
                candidates=selected,
                language=lang,
                templates=self._templates,
                detail_mode=selection.detail_mode,
                history=history,
                response_style=response_style,
            )
            messages = self._attach_vision_images(messages, selected, runtime_cfg)
            image_max_tokens = self._resolve_image_token_cost(runtime_cfg)
            pass1_gen = self._build_pass1_generation_config(
                selection=selection,
                messages=messages,
                effective_n_ctx=effective_n_ctx,
                runtime_cfg=runtime_cfg,
                gen_cfg=gen_cfg,
                enable_thinking=enable_thinking,
                image_max_tokens=image_max_tokens,
            )

            yield models.RagStreamEvent(
                event_type="status",
                status_label=self._cfg.checking_sources_label,
                decision=models.AbstentionDecision.ANSWER,
                candidates=selected,
                coverage=coverage,
                trace_id=trace_id,
                retrieval_debug=answer_debug,
            )

            yield from self._stream_pass1(
                messages=messages,
                pass1_gen=pass1_gen,
                active_cancel=active_cancel,
                trace_id=trace_id,
                state=gen_state,
            )
            yield from self._stream_evicted_pass(
                base_messages=messages,
                pass1_gen=pass1_gen,
                effective_n_ctx=effective_n_ctx,
                lang=lang,
                selected=selected,
                coverage=coverage,
                answer_debug=answer_debug,
                active_cancel=active_cancel,
                trace_id=trace_id,
                state=gen_state,
                image_max_tokens=image_max_tokens,
                response_style=response_style,
            )
            yield from self._stream_continuations(
                base_messages=messages,
                pass1_gen=pass1_gen,
                effective_n_ctx=effective_n_ctx,
                lang=lang,
                active_cancel=active_cancel,
                trace_id=trace_id,
                state=gen_state,
                image_max_tokens=image_max_tokens,
                response_style=response_style,
            )
            active_cancel.raise_if_cancelled()
        except Exception as exc:
            error_msg = str(exc)
            self._record_trace(
                trace_id=trace_id,
                workspace=workspace,
                query=query,
                active_source_ids=active_source_ids,
                coverage=coverage,
                emb_profile=emb_profile,
                llm_model_id=llm_profile.model_id,
                is_calibrated=is_calibrated,
                decision=models.AbstentionDecision.ANSWER,
                max_dense_score=max_dense_score,
                candidates=selected,
                verification=None,
                ttft_ms=gen_state.first_token_ms,
                total_ms=(time.perf_counter() - started_at) * 1000.0,
                tokens_per_sec=None,
                error_message=error_msg,
                retrieval_ms=retrieval_ms,
            )
            raise
        finally:
            self._lifecycle.release_phase(models.Phase.CHAT)

        raw_answer = citation_verifier.normalize_citation_brackets(
            "".join(gen_state.token_chunks).strip()
        )
        verify_started = time.perf_counter()
        verification = self._verifier.verify(raw_answer, selected)
        verify_ms = (time.perf_counter() - verify_started) * 1000.0
        retract_msg = (
            self._templates.unverified_retract_en
            if lang == "en"
            else self._templates.unverified_retract_ru
        )
        if verification.verdict == models.VerificationVerdict.UNVERIFIED_RETRACT:
            final_answer = retract_msg
        else:
            final_answer = raw_answer
        status_label = self._verdict_to_label(verification.verdict)

        total_ms = (time.perf_counter() - started_at) * 1000.0
        gen_seconds = max(0.001, (total_ms - (gen_state.first_token_ms or 0.0)) / 1000.0)
        est_tokens = gen_state.completion_tokens or max(1, len(raw_answer.split()))
        tok_per_sec = round(est_tokens / gen_seconds, 2) if raw_answer else 0.0

        self._record_trace(
            trace_id=trace_id,
            workspace=workspace,
            query=query,
            active_source_ids=active_source_ids,
            coverage=coverage,
            emb_profile=emb_profile,
            llm_model_id=llm_profile.model_id,
            is_calibrated=is_calibrated,
            decision=models.AbstentionDecision.ANSWER,
            max_dense_score=max_dense_score,
            candidates=selected,
            verification=verification,
            ttft_ms=gen_state.first_token_ms,
            total_ms=total_ms,
            tokens_per_sec=tok_per_sec,
            retrieval_ms=retrieval_ms,
            verify_ms=verify_ms,
        )

        yield models.RagStreamEvent(
            event_type="verification",
            text=final_answer,
            status_label=status_label,
            decision=models.AbstentionDecision.ANSWER,
            candidates=selected,
            verification=verification,
            coverage=coverage,
            trace_id=trace_id,
            retrieval_debug=answer_debug,
            reasoning_text="".join(gen_state.reasoning_chunks).strip(),
        )

    def ask(
        self,
        workspace: models.Workspace,
        query: str,
        embedder: interfaces.EmbeddingProvider,
        llm_profile: models.ModelProfile,
        runtime_cfg: models.LLMRuntimeConfig,
        gen_cfg: models.GenerationConfig | None = None,
        cancel: models.CancelToken | None = None,
        react_mode: bool = False,
        enable_thinking: bool = False,
    ) -> models.RagResponse:
        """Execute stream_ask synchronously and return a complete RagResponse."""
        decision = models.AbstentionDecision.ABSTAIN
        candidates: tuple[models.RetrievalCandidate, ...] = ()
        verification: models.CitationCheckResult | None = None
        coverage = models.CoverageMetadata(0, 0, False)
        trace_id = ""
        final_text = ""
        tokens: list[str] = []

        for event in self.stream_ask(
            workspace=workspace,
            query=query,
            embedder=embedder,
            llm_profile=llm_profile,
            runtime_cfg=runtime_cfg,
            gen_cfg=gen_cfg,
            cancel=cancel,
            react_mode=react_mode,
            enable_thinking=enable_thinking,
        ):
            if event.trace_id:
                trace_id = event.trace_id
            if event.coverage is not None:
                coverage = event.coverage
            if event.decision is not None:
                decision = event.decision
            if event.candidates:
                candidates = event.candidates
            if event.verification is not None:
                verification = event.verification

            if event.event_type == "token":
                tokens.append(event.text)
            elif event.event_type in ("abstain", "extractive", "verification"):
                final_text = event.text

        answer_text = final_text or "".join(tokens).strip()
        is_calibrated = embedder.profile.is_calibrated and (
            embedder.profile.abstention_thresholds.is_calibrated
        )
        diag = self._build_diagnostics_summary(
            coverage=coverage,
            candidates=candidates,
            thresholds=embedder.profile.abstention_thresholds,
        )
        return models.RagResponse(
            trace_id=trace_id,
            answer_text=answer_text,
            decision=decision,
            candidates=candidates,
            verification=verification,
            coverage=coverage,
            diagnostics_summary=diag,
            uncalibrated_warning=not is_calibrated,
        )

    def _resolve_image_token_cost(self, runtime_cfg: models.LLMRuntimeConfig) -> int:
        if runtime_cfg.mmproj_path is None or not runtime_cfg.mmproj_path.is_file():
            return 0
        return (
            runtime_cfg.image_max_tokens
            if runtime_cfg.image_max_tokens > 0
            else self._cfg.default_image_max_tokens
        )

    def _attach_vision_images(
        self,
        messages: list[models.ChatMessage],
        selected: Sequence[models.RetrievalCandidate],
        runtime_cfg: models.LLMRuntimeConfig,
    ) -> list[models.ChatMessage]:
        """Attach up to max_vision_images_per_query visual crops when mmproj is active."""
        if (
            not messages
            or runtime_cfg.mmproj_path is None
            or not runtime_cfg.mmproj_path.is_file()
            or self._cfg.max_vision_images_per_query <= 0
        ):
            return messages

        image_paths: list[str] = []
        seen: set[str] = set()
        for cand in selected:
            raw_path = cand.chunk.span.media_path
            if not raw_path or raw_path in seen:
                continue
            if Path(raw_path).is_file():
                seen.add(raw_path)
                image_paths.append(raw_path)
                if len(image_paths) >= self._cfg.max_vision_images_per_query:
                    break

        if not image_paths:
            return messages

        updated = list(messages)
        for idx in range(len(updated) - 1, -1, -1):
            if updated[idx].role == "user":
                target = updated[idx]
                updated[idx] = models.ChatMessage(
                    role=target.role,
                    content=target.content,
                    image_paths=tuple(image_paths),
                )
                break
        return updated

    def _estimate_messages_tokens(
        self,
        messages: Sequence[models.ChatMessage],
        image_max_tokens: int = 0,
    ) -> int:
        """Conservatively estimate prompt token count including attached vision images."""
        ratio = max(self._cfg.chars_per_token_conservative, 1.0)
        total = self._cfg.prompt_base_overhead_tokens
        per_image = max(0, image_max_tokens)
        for msg in messages:
            content_tokens = math.ceil(len(msg.content) / ratio) if msg.content else 0
            image_tokens = len(msg.image_paths) * per_image
            total += content_tokens + image_tokens + self._cfg.message_overhead_tokens
        return total

    def _available_output_tokens(
        self,
        messages: Sequence[models.ChatMessage],
        effective_n_ctx: int,
        image_max_tokens: int = 0,
    ) -> int:
        """Compute safe output token headroom within effective_n_ctx."""
        estimated_input = self._estimate_messages_tokens(
            messages,
            image_max_tokens=image_max_tokens,
        )
        raw_available = effective_n_ctx - estimated_input - self._cfg.ctx_safety_margin_tokens
        hard_cap = max(1, effective_n_ctx - estimated_input)
        return min(hard_cap, max(self._cfg.min_answer_tokens, raw_available))

    def _clamp_max_tokens(
        self,
        desired_tokens: int,
        messages: Sequence[models.ChatMessage],
        effective_n_ctx: int,
        image_max_tokens: int = 0,
    ) -> int:
        """Clamp desired max_tokens to the safe remaining window of effective_n_ctx."""
        available_ctx = self._available_output_tokens(
            messages,
            effective_n_ctx,
            image_max_tokens=image_max_tokens,
        )
        return max(1, min(desired_tokens, available_ctx))

    def _build_pass1_generation_config(
        self,
        selection: adaptive_context.AdaptiveSelectionResult,
        messages: Sequence[models.ChatMessage],
        effective_n_ctx: int,
        runtime_cfg: models.LLMRuntimeConfig,
        gen_cfg: models.GenerationConfig | None,
        enable_thinking: bool,
        image_max_tokens: int = 0,
    ) -> models.GenerationConfig:
        """Build clamped GenerationConfig for Pass 1 with optional thinking budget."""
        runtime_budget = (
            runtime_cfg.reasoning_budget
            if runtime_cfg.reasoning_budget > 0
            else self._cfg.default_reasoning_budget
        )
        if gen_cfg is not None:
            suppress = gen_cfg.suppress_thinking and not enable_thinking
            base_temp = gen_cfg.temperature
            base_top_p = gen_cfg.top_p
            base_stops = gen_cfg.stop_sequences
            base_style = models.ResponseStyle.normalize(gen_cfg.response_style)
            raw_reasoning = (
                gen_cfg.reasoning_budget
                if gen_cfg.reasoning_budget is not None and gen_cfg.reasoning_budget >= 0
                else runtime_budget
            )
            if gen_cfg.max_tokens_override is not None:
                desired_tokens = (
                    gen_cfg.max_tokens_override + raw_reasoning
                    if not suppress
                    else gen_cfg.max_tokens_override
                )
            elif gen_cfg.max_tokens != models.GenerationConfig.max_tokens:
                desired_tokens = gen_cfg.max_tokens
            else:
                desired_tokens = (
                    selection.target_max_tokens + raw_reasoning
                    if not suppress
                    else selection.target_max_tokens
                )
        else:
            default_gen = models.GenerationConfig()
            suppress = not enable_thinking
            base_temp = default_gen.temperature
            base_top_p = default_gen.top_p
            base_stops = default_gen.stop_sequences
            base_style = self._cfg.default_response_style
            raw_reasoning = runtime_budget
            desired_tokens = (
                selection.target_max_tokens + raw_reasoning
                if enable_thinking
                else selection.target_max_tokens
            )

        clamped_max_tokens = self._clamp_max_tokens(
            desired_tokens=desired_tokens,
            messages=messages,
            effective_n_ctx=effective_n_ctx,
            image_max_tokens=image_max_tokens,
        )
        effective_reasoning: int | None = None
        if not suppress and raw_reasoning > 0:
            if clamped_max_tokens > self._cfg.min_answer_tokens:
                max_reasoning_share = clamped_max_tokens - self._cfg.min_answer_tokens
                effective_reasoning = max(1, min(raw_reasoning, max_reasoning_share))
            else:
                effective_reasoning = max(1, min(raw_reasoning, clamped_max_tokens))

        return models.GenerationConfig(
            temperature=base_temp,
            max_tokens=clamped_max_tokens,
            top_p=base_top_p,
            stop_sequences=base_stops,
            suppress_thinking=suppress,
            reasoning_budget=effective_reasoning,
            max_tokens_override=gen_cfg.max_tokens_override if gen_cfg is not None else None,
            response_style=base_style,
        )

    @staticmethod
    def _close_stream(stream: Iterator[models.TokenDelta]) -> None:
        """Close generator-backed streams so underlying HTTP sockets release immediately."""
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                close_fn()

    @staticmethod
    def _has_nonempty_answer(state: _GenerationState) -> bool:
        """Return True once at least one non-whitespace answer token has been accumulated."""
        return any(chunk.strip() for chunk in state.token_chunks)

    @staticmethod
    def _could_overlap_tail(tail: str, tail_trimmed: str, probe_buf: str) -> bool:
        """Return True while buffered continuation prefix may still overlap the answer tail."""
        if not probe_buf:
            return True
        stripped = probe_buf.lstrip(" \t\r\n")
        if not stripped:
            return True
        return probe_buf in tail or stripped in tail_trimmed

    def _stream_pass1(
        self,
        messages: Sequence[models.ChatMessage],
        pass1_gen: models.GenerationConfig,
        active_cancel: models.CancelToken,
        trace_id: str,
        state: _GenerationState,
    ) -> Iterator[models.RagStreamEvent]:
        """Run Pass 1 generation with live reasoning-loop monitoring and soft eviction."""
        guard_cfg = self._thinking_guard_cfg
        loop_detector = (
            thinking_guard.ThinkingLoopDetector(cfg=guard_cfg)
            if not pass1_gen.suppress_thinking
            else None
        )
        pass1_cancel = _PassCancelToken(active_cancel)
        pass_completion_tokens = 0
        stream = self._llm.stream_generate(messages, pass1_gen, pass1_cancel)
        try:
            for delta in stream:
                active_cancel.raise_if_cancelled()
                if delta.finish_reason is not None:
                    state.last_finish_reason = delta.finish_reason
                if delta.completion_tokens is not None:
                    pass_completion_tokens = delta.completion_tokens
                if delta.reasoning_text:
                    state.reasoning_chunks.append(delta.reasoning_text)
                    yield models.RagStreamEvent(
                        event_type="thinking",
                        reasoning_text=delta.reasoning_text,
                        status_label=self._cfg.thinking_status_label,
                        decision=models.AbstentionDecision.ANSWER,
                        trace_id=trace_id,
                    )
                    active_cancel.raise_if_cancelled()
                    if (
                        loop_detector is not None
                        and not self._has_nonempty_answer(state)
                        and not delta.text.strip()
                    ):
                        decision = loop_detector.feed(delta.reasoning_text)
                        if decision.should_evict:
                            state.eviction_decision = decision
                            pass1_cancel.cancel()
                            break
                if delta.text:
                    if state.first_token_ms is None:
                        state.first_token_ms = (time.perf_counter() - state.started_at) * 1000.0
                    state.token_chunks.append(delta.text)
                    yield models.RagStreamEvent(
                        event_type="token",
                        text=delta.text,
                        status_label=self._cfg.checking_sources_label,
                        decision=models.AbstentionDecision.ANSWER,
                        trace_id=trace_id,
                    )
                    active_cancel.raise_if_cancelled()
        except models.OperationCancelledError:
            if active_cancel.is_cancelled() or state.eviction_decision is None:
                raise
        finally:
            state.completion_tokens += pass_completion_tokens
            self._close_stream(stream)

        active_cancel.raise_if_cancelled()
        if (
            state.eviction_decision is None
            and not self._has_nonempty_answer(state)
            and state.reasoning_chunks
            and not pass1_gen.suppress_thinking
            and state.last_finish_reason == self._cfg.finish_reason_length
        ):
            fallback_plan = thinking_guard.extract_compact_plan(
                "".join(state.reasoning_chunks),
                max_chars=guard_cfg.compact_plan_max_chars,
                cfg=guard_cfg,
            )
            state.eviction_decision = thinking_guard.ThinkingGuardDecision(
                should_evict=True,
                reason=guard_cfg.reason_budget_exceeded,
                compact_plan=fallback_plan,
            )

    def _stream_evicted_pass(
        self,
        base_messages: Sequence[models.ChatMessage],
        pass1_gen: models.GenerationConfig,
        effective_n_ctx: int,
        lang: str,
        selected: tuple[models.RetrievalCandidate, ...],
        coverage: models.CoverageMetadata,
        answer_debug: models.RetrievalDebugInfo,
        active_cancel: models.CancelToken,
        trace_id: str,
        state: _GenerationState,
        image_max_tokens: int = 0,
        response_style: models.ResponseStyle = models.ResponseStyle.COHERENT,
    ) -> Iterator[models.RagStreamEvent]:
        """Run Pass 2 answer generation with suppress_thinking=True after thought eviction."""
        decision = state.eviction_decision
        if decision is None or self._has_nonempty_answer(state):
            return
        state.token_chunks.clear()
        active_cancel.raise_if_cancelled()

        evicted_messages = prompts.build_evicted_answer_messages(
            base_messages=base_messages,
            compact_plan=decision.compact_plan,
            language=lang,
            templates=self._templates,
            response_style=response_style,
        )
        evicted_max_tokens = self._available_output_tokens(
            evicted_messages,
            effective_n_ctx,
            image_max_tokens=image_max_tokens,
        )
        pass2_gen = models.GenerationConfig(
            temperature=pass1_gen.temperature,
            max_tokens=evicted_max_tokens,
            top_p=pass1_gen.top_p,
            stop_sequences=pass1_gen.stop_sequences,
            suppress_thinking=True,
            reasoning_budget=None,
            response_style=response_style,
        )

        yield models.RagStreamEvent(
            event_type="status",
            status_label=self._cfg.eviction_status_label,
            decision=models.AbstentionDecision.ANSWER,
            candidates=selected,
            coverage=coverage,
            trace_id=trace_id,
            retrieval_debug=answer_debug,
        )
        active_cancel.raise_if_cancelled()

        state.last_finish_reason = None
        pass_completion_tokens = 0
        stream = self._llm.stream_generate(evicted_messages, pass2_gen, active_cancel)
        try:
            for delta in stream:
                active_cancel.raise_if_cancelled()
                if delta.finish_reason is not None:
                    state.last_finish_reason = delta.finish_reason
                if delta.completion_tokens is not None:
                    pass_completion_tokens = delta.completion_tokens
                if delta.text:
                    if state.first_token_ms is None:
                        state.first_token_ms = (time.perf_counter() - state.started_at) * 1000.0
                    state.token_chunks.append(delta.text)
                    yield models.RagStreamEvent(
                        event_type="token",
                        text=delta.text,
                        status_label=self._cfg.checking_sources_label,
                        decision=models.AbstentionDecision.ANSWER,
                        trace_id=trace_id,
                    )
                    active_cancel.raise_if_cancelled()
        finally:
            state.completion_tokens += pass_completion_tokens
            self._close_stream(stream)

    def _stream_continuations(
        self,
        base_messages: Sequence[models.ChatMessage],
        pass1_gen: models.GenerationConfig,
        effective_n_ctx: int,
        lang: str,
        active_cancel: models.CancelToken,
        trace_id: str,
        state: _GenerationState,
        image_max_tokens: int = 0,
        response_style: models.ResponseStyle = models.ResponseStyle.COHERENT,
    ) -> Iterator[models.RagStreamEvent]:
        """Run transparent continuation passes when answer generation hits finish_reason=length."""
        guard_cfg = self._thinking_guard_cfg
        for _ in range(guard_cfg.max_continuations):
            if (
                state.last_finish_reason != self._cfg.finish_reason_length
                or active_cancel.is_cancelled()
                or not state.token_chunks
            ):
                break
            active_cancel.raise_if_cancelled()

            existing_answer = "".join(state.token_chunks)
            if not existing_answer.strip():
                break

            cont_messages = prompts.build_continuation_messages(
                base_messages=base_messages,
                partial_answer=existing_answer,
                language=lang,
                templates=self._templates,
                tail_chars=guard_cfg.continuation_tail_chars,
                response_style=response_style,
            )
            cont_max_tokens = self._available_output_tokens(
                cont_messages,
                effective_n_ctx,
                image_max_tokens=image_max_tokens,
            )
            cont_gen = models.GenerationConfig(
                temperature=pass1_gen.temperature,
                max_tokens=cont_max_tokens,
                top_p=pass1_gen.top_p,
                stop_sequences=pass1_gen.stop_sequences,
                suppress_thinking=True,
                reasoning_budget=None,
                response_style=response_style,
            )

            probe_limit = guard_cfg.overlap_probe_chars
            tail = existing_answer[-probe_limit:] if probe_limit > 0 else ""
            tail_trimmed = (
                existing_answer.rstrip(" \t\r\n")[-probe_limit:] if probe_limit > 0 else ""
            )
            cont_finish_reason: str | None = None
            cont_completion_tokens = 0
            cont_added_any = False
            overlap_checked = probe_limit <= 0
            probe_buf = ""

            stream = self._llm.stream_generate(cont_messages, cont_gen, active_cancel)
            try:
                for delta in stream:
                    active_cancel.raise_if_cancelled()
                    if delta.finish_reason is not None:
                        cont_finish_reason = delta.finish_reason
                    if delta.completion_tokens is not None:
                        cont_completion_tokens = delta.completion_tokens
                    if not delta.text:
                        continue

                    if not overlap_checked:
                        probe_buf += delta.text
                        if len(probe_buf) < probe_limit and self._could_overlap_tail(
                            tail, tail_trimmed, probe_buf
                        ):
                            continue
                        if probe_buf.strip():
                            clean_chunk = thinking_guard.deduplicate_continuation_overlap(
                                existing_answer,
                                probe_buf,
                                max_probe_chars=probe_limit,
                                cfg=guard_cfg,
                            )
                        else:
                            clean_chunk = ""
                        probe_buf = ""
                        overlap_checked = True
                    else:
                        clean_chunk = delta.text

                    if clean_chunk:
                        cont_added_any = True
                        state.token_chunks.append(clean_chunk)
                        yield models.RagStreamEvent(
                            event_type="token",
                            text=clean_chunk,
                            status_label=self._cfg.continuation_status_label,
                            decision=models.AbstentionDecision.ANSWER,
                            trace_id=trace_id,
                        )
                        active_cancel.raise_if_cancelled()
            finally:
                state.completion_tokens += cont_completion_tokens
                self._close_stream(stream)

            active_cancel.raise_if_cancelled()
            if not overlap_checked and probe_buf.strip():
                clean_chunk = thinking_guard.deduplicate_continuation_overlap(
                    existing_answer,
                    probe_buf,
                    max_probe_chars=probe_limit,
                    cfg=guard_cfg,
                )
                if clean_chunk:
                    cont_added_any = True
                    state.token_chunks.append(clean_chunk)
                    yield models.RagStreamEvent(
                        event_type="token",
                        text=clean_chunk,
                        status_label=self._cfg.continuation_status_label,
                        decision=models.AbstentionDecision.ANSWER,
                        trace_id=trace_id,
                    )
                    active_cancel.raise_if_cancelled()

            state.last_finish_reason = cont_finish_reason
            if not cont_added_any:
                break

    def _resolve_ready_vector_index(
        self,
        workspace: models.Workspace,
        embedder: interfaces.EmbeddingProvider,
        summary: models.DatabaseCoverageSummary,
    ) -> models.VectorIndexInfo | None:
        """Resolve an already-built vector index without activating an empty table on read."""
        if not hasattr(self._store, "list_vector_indexes"):
            return self._store.ensure_vector_index(
                workspace_id=workspace.workspace_id,
                embedding_model_id=embedder.profile.model_id,
                chunking_version=self._chunker.config.chunking_version,
                dimension=embedder.profile.dimension,
            )

        indexes = self._store.list_vector_indexes(workspace.workspace_id)
        match = next(
            (
                item
                for item in indexes
                if item.embedding_model_id == embedder.profile.model_id
                and item.chunking_version == self._chunker.config.chunking_version
            ),
            None,
        )
        if match is None:
            return None

        if summary.total_chunks > 0 and hasattr(self._store, "get_chunks_missing_vectors"):
            missing = self._store.get_chunks_missing_vectors(
                workspace.workspace_id,
                match.index_id,
            )
            if len(missing) >= summary.total_chunks:
                return None

        return match

    def _select_context_candidates(
        self,
        candidates: Sequence[models.RetrievalCandidate],
    ) -> tuple[models.RetrievalCandidate, ...]:
        hw = self._probe.probe()
        max_tokens = (
            self._cfg.max_context_tokens_32gb
            if hw.total_ram_mb >= self._cfg.high_ram_threshold_mb
            else self._cfg.max_context_tokens_16gb
        )
        selected: list[models.RetrievalCandidate] = []
        used_tokens = 0
        for candidate in candidates:
            chunk = candidate.chunk
            tok = chunk.token_estimate or self._chunker.estimate_tokens(chunk.text)
            if selected and used_tokens + tok > max_tokens:
                break
            selected.append(candidate)
            used_tokens += tok
        return tuple(selected)

    @staticmethod
    def _build_coverage_metadata(
        summary: models.DatabaseCoverageSummary,
    ) -> models.CoverageMetadata:
        pending = tuple(
            src.file_name
            for src in summary.sources
            if src.enabled
            and src.status
            in (
                models.SourceStatus.NEW,
                models.SourceStatus.INDEXING_TEXT,
                models.SourceStatus.OCR_QUEUED,
                models.SourceStatus.OCR_RUNNING,
                models.SourceStatus.STALE,
            )
        )
        failed = tuple(
            src.file_name
            for src in summary.sources
            if src.enabled and src.status == models.SourceStatus.FAILED
        )
        return models.CoverageMetadata(
            indexed_count=summary.indexed_enabled_sources,
            total_enabled_count=summary.enabled_sources,
            is_complete=summary.is_complete,
            pending_files=pending,
            failed_files=failed,
        )

    def _format_abstention_text(
        self,
        lang: str,
        summary: models.DatabaseCoverageSummary,
        max_score: float,
        thresholds: models.AbstentionConfig,
        is_calibrated: bool,
    ) -> str:
        header = (
            self._templates.abstain_message_en
            if lang == "en"
            else self._templates.abstain_message_ru
        )
        diag = self._cfg.diagnostics_template.format(
            sources_count=summary.indexed_enabled_sources,
            max_score=max_score,
            hard_reject=thresholds.hard_reject_threshold,
            answer_floor=thresholds.answer_floor_threshold,
        )
        parts = [header, diag]
        if not is_calibrated:
            parts.append(self._templates.uncalibrated_note_ru)
        return "\n".join(parts)

    def _format_extractive_fallback(
        self,
        lang: str,
        candidates: Sequence[models.RetrievalCandidate],
        is_calibrated: bool,
    ) -> str:
        header = (
            self._templates.extractive_fallback_header_en
            if lang == "en"
            else self._templates.extractive_fallback_header_ru
        )
        lines = [header]
        if not is_calibrated:
            lines.append(self._templates.uncalibrated_note_ru)
        for cand in candidates[:3]:
            chunk = cand.chunk
            cid = chunk.chunk_id if chunk.chunk_id is not None else chunk.chunk_index
            loc = prompts.format_evidence_location(chunk.span)
            src_name = chunk.source_name or chunk.relative_path or chunk.source_id
            lines.append(f"[{cid}] {src_name} ({loc}):\n{chunk.text.strip()}")
        return "\n\n".join(lines)

    def _verdict_to_label(self, verdict: models.VerificationVerdict) -> str:
        if verdict == models.VerificationVerdict.VERIFIED:
            return self._cfg.verified_label
        if verdict == models.VerificationVerdict.PARTIAL_MISMATCH:
            return self._cfg.partial_mismatch_label
        return self._cfg.unverified_retract_label

    def _plan_react_query(
        self,
        query: str,
        history: Sequence[models.ChatMessage],
        steps: Sequence[models.RetrievalStep],
        candidates: Sequence[models.RetrievalCandidate],
        answer_floor: float,
        cancel: models.CancelToken,
    ) -> tuple[str | None, str]:
        """Evaluate relevance of current hits and propose a reformulated query or DONE."""
        past_queries = "\n".join(
            f"- Шаг {s.step_index}: {s.query} (max Dense {s.max_dense_score:.3f})"
            for s in steps
        )
        snippet_lines = [
            f"[{c.chunk.chunk_id}] {c.chunk.source_name} (Dense {c.dense_score:.3f}): "
            f"{c.chunk.text[:220].replace(chr(10), ' ')}"
            for c in candidates[:6]
        ]
        hist_lines = [f"{m.role}: {m.content[:180]}" for m in history[-2:]]
        user_msg = (
            f"История:\n{chr(10).join(hist_lines) or '—'}\n\n"
            f"Вопрос пользователя: {query}\n"
            f"Ориентир релевантности Dense: >= {answer_floor:.2f}\n\n"
            f"Выполненные поиски ({len(steps)} из 5):\n{past_queries}\n\n"
            f"Найденные фрагменты:\n{chr(10).join(snippet_lines) or '—'}\n\n"
            "Оцени релевантность: если данных достаточно — ответь THOUGHT + DONE, "
            "иначе переформулируй запрос в другом виде (THOUGHT + SEARCH: ...)."
        )
        plan_msgs = [
            models.ChatMessage(role="system", content=self._templates.react_planner_system_ru),
            models.ChatMessage(role="user", content=user_msg),
        ]
        plan_cfg = models.GenerationConfig(
            temperature=0.1,
            max_tokens=110,
            suppress_thinking=True,
        )
        raw_parts: list[str] = []
        with contextlib.suppress(Exception):
            for delta in self._llm.stream_generate(plan_msgs, plan_cfg, cancel):
                if delta.text:
                    raw_parts.append(delta.text)
        decision = "".join(raw_parts).strip()
        if not decision:
            return None, ""
        thought = ""
        proposed: str | None = None
        for line in decision.splitlines():
            clean = line.strip()
            upper = clean.upper()
            if upper.startswith("THOUGHT:"):
                thought = clean[8:].strip()
            elif upper.startswith("DONE"):
                return None, thought
            elif upper.startswith("SEARCH:"):
                cand_q = clean[7:].strip().strip('"«»')
                if cand_q and all(cand_q.lower() != s.query.lower() for s in steps):
                    proposed = cand_q
        return proposed, thought

    def _build_diagnostics_summary(
        self,
        coverage: models.CoverageMetadata,
        candidates: Sequence[models.RetrievalCandidate],
        thresholds: models.AbstentionConfig,
    ) -> str:
        max_score = max((c.dense_score for c in candidates), default=0.0)
        return self._cfg.diagnostics_template.format(
            sources_count=coverage.indexed_count,
            max_score=max_score,
            hard_reject=thresholds.hard_reject_threshold,
            answer_floor=thresholds.answer_floor_threshold,
        )

    def _record_trace(
        self,
        trace_id: str,
        workspace: models.Workspace,
        query: str,
        active_source_ids: tuple[str, ...],
        coverage: models.CoverageMetadata,
        emb_profile: models.EmbeddingProfile,
        llm_model_id: str | None,
        is_calibrated: bool,
        decision: models.AbstentionDecision,
        max_dense_score: float,
        candidates: tuple[models.RetrievalCandidate, ...],
        verification: models.CitationCheckResult | None,
        ttft_ms: float | None,
        total_ms: float,
        tokens_per_sec: float | None,
        error_message: str | None = None,
        retrieval_ms: float | None = None,
        verify_ms: float | None = None,
    ) -> None:
        log_fn = _LOGGER.error if error_message else _LOGGER.info
        log_fn(
            "RAG query trace_id=%s workspace=%s decision=%s total_ms=%.1f "
            "retrieval_ms=%s ttft_ms=%s verify_ms=%s tok_s=%s candidates=%d%s",
            trace_id,
            workspace.workspace_id,
            decision.value,
            total_ms,
            f"{retrieval_ms:.1f}" if retrieval_ms is not None else "-",
            f"{ttft_ms:.1f}" if ttft_ms is not None else "-",
            f"{verify_ms:.1f}" if verify_ms is not None else "-",
            f"{tokens_per_sec:.2f}" if tokens_per_sec is not None else "-",
            len(candidates),
            f" error={error_message}" if error_message else "",
        )
        if self._trace_logger is None:
            return
        peak_rss_mb: float | None = None
        with contextlib.suppress(Exception):
            peak_rss_mb = round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1)
        trace = models.QueryTrace(
            trace_id=trace_id,
            timestamp=datetime.now(),
            workspace_id=workspace.workspace_id,
            query=query,
            active_source_ids=active_source_ids,
            coverage=coverage,
            embedding_model_id=emb_profile.model_id,
            llm_model_id=llm_model_id,
            is_calibrated=is_calibrated,
            abstention_decision=decision,
            max_dense_score=max_dense_score,
            hard_reject_threshold=emb_profile.abstention_thresholds.hard_reject_threshold,
            answer_floor_threshold=emb_profile.abstention_thresholds.answer_floor_threshold,
            top_candidates=candidates,
            verification_result=verification,
            ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else None,
            total_ms=round(total_ms, 1),
            tokens_per_sec=tokens_per_sec,
            peak_rss_mb=peak_rss_mb,
            error_message=error_message,
        )
        self._trace_logger.log_query_trace(trace)
