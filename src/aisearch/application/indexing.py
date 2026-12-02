"""Two-stage workspace scanning, fast text + OCR indexing, and Layer-2 vector rebuilds."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from aisearch.application import config, lifecycle
from aisearch.core import chunker
from aisearch.domain import models
from aisearch.ports import interfaces

_LOGGER = logging.getLogger(__name__)

PdfOcrBatchWorker = Callable[
    [str, list[int], Any],
    list[tuple[int, models.OCRPageResult]],
]
ImageOcrWorker = Callable[[str, Any], models.OCRPageResult]


@runtime_checkable
class _InspectablePdfParser(Protocol):
    """Optional two-stage PDF parser capability exposing native text vs OCR page detection."""

    def inspect_pages(
        self,
        path: Path,
        cancel: models.CancelToken,
        on_page: interfaces.PageProgressCb | None = None,
    ) -> tuple[list[models.ExtractedBlock], list[int], int]:
        """Extract native blocks and return 1-based page numbers needing OCR."""
        ...


class IndexingOrchestrator:
    """Orchestrates workspace scanning, two-stage parsing/OCR, chunking, and vector indexing."""

    def __init__(
        self,
        store: interfaces.KnowledgeStore,
        parsers: Sequence[interfaces.DocumentParser],
        lifecycle_mgr: lifecycle.DefaultModelLifecycleManager,
        ocr_provider: interfaces.OCRProvider | None = None,
        text_chunker: chunker.TextChunker | None = None,
        indexing_cfg: config.IndexingConfig = config.DEFAULT_APPLICATION_CONFIG.indexing,
        trace_logger: Any = None,
        image_extensions: frozenset[str] = frozenset({
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".bmp",
            ".tiff",
            ".tif",
        }),
        pdf_ocr_worker_fn: PdfOcrBatchWorker | None = None,
        image_ocr_worker_fn: ImageOcrWorker | None = None,
        ocr_cfg: Any = None,
    ) -> None:
        self._store = store
        self._lifecycle = lifecycle_mgr
        self._ocr = ocr_provider
        self._chunker = text_chunker or chunker.TextChunker()
        self._cfg = indexing_cfg
        self._trace_logger = trace_logger
        self._image_extensions = image_extensions
        self._pdf_ocr_worker_fn = pdf_ocr_worker_fn
        self._image_ocr_worker_fn = image_ocr_worker_fn
        self._ocr_cfg = ocr_cfg
        self._embed_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._active_indexed_count = 0
        self._parsers_by_ext: dict[str, interfaces.DocumentParser] = {}
        for parser in parsers:
            for ext in parser.supported_extensions():
                self._parsers_by_ext[ext.lower()] = parser

    def scan_workspace(self, workspace: models.Workspace) -> list[models.SourceDocument]:
        """Scan workspace folder, mark stale/new files, and prune deleted sources."""
        root = workspace.root_path
        root.mkdir(parents=True, exist_ok=True)

        existing_by_rel = {
            src.relative_path: src for src in self._store.list_sources(workspace.workspace_id)
        }
        seen_rel: set[str] = set()
        updated_sources: list[models.SourceDocument] = []

        for file_path in self._iter_supported_files(root):
            rel_path = file_path.relative_to(root).as_posix()
            seen_rel.add(rel_path)

            stat = file_path.stat()
            size_bytes = int(stat.st_size)
            mtime_ns = int(stat.st_mtime_ns)
            old = existing_by_rel.get(rel_path)

            if (
                old is not None
                and old.size_bytes == size_bytes
                and old.mtime_ns == mtime_ns
                and old.status == models.SourceStatus.INDEXED
            ):
                updated_sources.append(old)
                continue

            file_sha256 = self._compute_sha256(file_path)
            if old is not None:
                unchanged = (
                    old.file_sha256 == file_sha256
                    and old.size_bytes == size_bytes
                    and old.status == models.SourceStatus.INDEXED
                )
                if unchanged:
                    updated_sources.append(old)
                    continue
                next_status = (
                    models.SourceStatus.STALE
                    if old.status == models.SourceStatus.INDEXED
                    else old.status
                )
                doc = models.SourceDocument(
                    source_id=old.source_id,
                    workspace_id=workspace.workspace_id,
                    file_path=file_path,
                    relative_path=rel_path,
                    file_name=file_path.name,
                    extension=file_path.suffix.lower(),
                    size_bytes=size_bytes,
                    mtime_ns=mtime_ns,
                    file_sha256=file_sha256,
                    enabled=old.enabled,
                    status=next_status,
                    error_message=old.error_message,
                    total_pages=old.total_pages,
                    ocr_pages_done=old.ocr_pages_done,
                    ocr_pages_total=old.ocr_pages_total,
                    indexed_at=old.indexed_at,
                )
            else:
                source_id = self._make_source_id(workspace.workspace_id, rel_path)
                doc = models.SourceDocument(
                    source_id=source_id,
                    workspace_id=workspace.workspace_id,
                    file_path=file_path,
                    relative_path=rel_path,
                    file_name=file_path.name,
                    extension=file_path.suffix.lower(),
                    size_bytes=size_bytes,
                    mtime_ns=mtime_ns,
                    file_sha256=file_sha256,
                    enabled=True,
                    status=models.SourceStatus.NEW,
                )

            self._store.upsert_source(doc)
            updated_sources.append(doc)

        for rel_path, old in existing_by_rel.items():
            if rel_path not in seen_rel:
                self._store.delete_source(old.source_id)

        return updated_sources

    def index_workspace(
        self,
        workspace: models.Workspace,
        embedder: interfaces.EmbeddingProvider,
        on_progress: interfaces.IndexingProgressCb | None = None,
        cancel: models.CancelToken | None = None,
        rescan: bool = True,
        retry_failed: bool = False,
        max_workers: int | None = None,
    ) -> models.DatabaseCoverageSummary:
        """Run two-stage indexing (fast text -> PDF/OCR) with per-file atomic SQLite commits."""
        active_cancel = cancel or models.CancelToken()
        active_cancel.raise_if_cancelled()

        workers = max(
            1,
            min(
                max_workers if max_workers is not None else self._cfg.default_index_workers,
                self._cfg.max_index_workers,
            ),
        )

        self._lifecycle.enter_phase(models.Phase.INDEXING)
        ws_started_at = time.perf_counter()
        queued_count = 0
        try:
            sources = (
                self.scan_workspace(workspace)
                if rescan
                else self._store.list_sources(workspace.workspace_id)
            )
            queued = self._select_queued_sources(sources, retry_failed=retry_failed)
            ordered_queue = self._order_two_stage_queue(queued)
            queued_count = len(ordered_queue)

            self._lifecycle.ensure_embedder_ready(embedder)
            vec_index = self._store.ensure_vector_index(
                workspace_id=workspace.workspace_id,
                embedding_model_id=embedder.profile.model_id,
                chunking_version=self._chunker.config.chunking_version,
                dimension=embedder.profile.dimension,
            )

            ocr_runtime = self._ocr
            initial_summary = self._store.get_coverage_summary(workspace.workspace_id)
            total_enabled = initial_summary.enabled_sources
            with self._progress_lock:
                self._active_indexed_count = initial_summary.indexed_enabled_sources

            with self._lifecycle.ocr_pool_session(workers):
                if workers == 1 or len(ordered_queue) <= 1:
                    for source in ordered_queue:
                        active_cancel.raise_if_cancelled()
                        self._lifecycle.wait_if_chat_active(active_cancel)
                        self._process_single_source(
                            workspace=workspace,
                            source=source,
                            embedder=embedder,
                            vec_index=vec_index,
                            ocr_runtime=ocr_runtime,
                            total_enabled=total_enabled,
                            on_progress=on_progress,
                            cancel=active_cancel,
                        )
                else:
                    self._run_parallel_queue(
                        workspace=workspace,
                        ordered_queue=ordered_queue,
                        embedder=embedder,
                        vec_index=vec_index,
                        ocr_runtime=ocr_runtime,
                        total_enabled=total_enabled,
                        on_progress=on_progress,
                        cancel=active_cancel,
                        workers=workers,
                    )

            self.rebuild_missing_vectors(
                workspace=workspace,
                embedder=embedder,
                vec_index=vec_index,
                cancel=active_cancel,
            )
            final_summary = self._store.get_coverage_summary(workspace.workspace_id)
            ws_elapsed_ms = (time.perf_counter() - ws_started_at) * 1000.0
            _LOGGER.info(
                "Workspace indexing finished workspace=%s queued=%d indexed=%d/%d duration_ms=%.1f",
                workspace.workspace_id,
                queued_count,
                final_summary.indexed_enabled_sources,
                final_summary.enabled_sources,
                ws_elapsed_ms,
            )
            return final_summary
        except models.OperationCancelledError:
            ws_elapsed_ms = (time.perf_counter() - ws_started_at) * 1000.0
            _LOGGER.warning(
                "Workspace indexing cancelled workspace=%s queued=%d duration_ms=%.1f",
                workspace.workspace_id,
                queued_count,
                ws_elapsed_ms,
            )
            self._lifecycle.cancel_ocr_pool()
            raise
        finally:
            self._lifecycle.release_phase(models.Phase.INDEXING)

    def _run_parallel_queue(
        self,
        workspace: models.Workspace,
        ordered_queue: Sequence[models.SourceDocument],
        embedder: interfaces.EmbeddingProvider,
        vec_index: models.VectorIndexInfo,
        ocr_runtime: interfaces.OCRProvider | None,
        total_enabled: int,
        on_progress: interfaces.IndexingProgressCb | None,
        cancel: models.CancelToken,
        workers: int,
    ) -> None:
        """Process queued files concurrently across configurable CPU/OCR workers."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures: list[Future[None]] = [
                pool.submit(
                    self._process_single_source,
                    workspace,
                    source,
                    embedder,
                    vec_index,
                    ocr_runtime,
                    total_enabled,
                    on_progress,
                    cancel,
                )
                for source in ordered_queue
            ]
            try:
                for fut in as_completed(futures):
                    if cancel.is_cancelled():
                        for pending in futures:
                            pending.cancel()
                        self._lifecycle.cancel_ocr_pool()
                        raise models.OperationCancelledError("Индексация отменена пользователем.")
                    fut.result()
            except models.OperationCancelledError:
                for pending in futures:
                    pending.cancel()
                self._lifecycle.cancel_ocr_pool()
                raise

    def rebuild_missing_vectors(
        self,
        workspace: models.Workspace,
        embedder: interfaces.EmbeddingProvider,
        vec_index: models.VectorIndexInfo | None = None,
        cancel: models.CancelToken | None = None,
    ) -> int:
        """Embed Layer-1 chunks missing from the active Layer-2 vec0 table without re-OCR."""
        active_cancel = cancel or models.CancelToken()
        active_cancel.raise_if_cancelled()

        self._lifecycle.ensure_embedder_ready(embedder)
        active_index = vec_index or self._store.ensure_vector_index(
            workspace_id=workspace.workspace_id,
            embedding_model_id=embedder.profile.model_id,
            chunking_version=self._chunker.config.chunking_version,
            dimension=embedder.profile.dimension,
        )
        missing_chunks = self._store.get_chunks_missing_vectors(
            workspace_id=workspace.workspace_id,
            index_id=active_index.index_id,
        )
        if not missing_chunks:
            return 0

        return self._embed_and_upsert_chunks(
            chunks=missing_chunks,
            embedder=embedder,
            vec_index=active_index,
            cancel=active_cancel,
            workspace_id=workspace.workspace_id,
            flush_on_cancel=True,
        )

    def _process_single_source(
        self,
        workspace: models.Workspace,
        source: models.SourceDocument,
        embedder: interfaces.EmbeddingProvider,
        vec_index: models.VectorIndexInfo,
        ocr_runtime: interfaces.OCRProvider | None,
        total_enabled: int,
        on_progress: interfaces.IndexingProgressCb | None,
        cancel: models.CancelToken,
    ) -> None:
        parser = self._parsers_by_ext.get(source.extension.lower())
        if parser is None:
            err_msg = f"Неподдерживаемый формат файла: {source.extension}"
            self._store.update_source_status(
                source.source_id,
                models.SourceStatus.FAILED,
                error_message=err_msg,
            )
            self._emit_progress(
                on_progress=on_progress,
                workspace_id=workspace.workspace_id,
                source=source,
                stage=self._cfg.stage_failed,
                status=models.SourceStatus.FAILED,
                total_count=total_enabled,
                message=err_msg,
            )
            return

        file_started_at = time.perf_counter()
        try:
            cancel.raise_if_cancelled()
            self._lifecycle.wait_if_chat_active(cancel)
            self._store.update_source_status(
                source.source_id,
                models.SourceStatus.INDEXING_TEXT,
            )
            self._emit_progress(
                on_progress=on_progress,
                workspace_id=workspace.workspace_id,
                source=source,
                stage=self._cfg.stage_fast_text,
                status=models.SourceStatus.INDEXING_TEXT,
                total_count=total_enabled,
                message=f"Извлечение текста: {source.file_name}",
                percent=10.0,
            )

            parse_started_at = time.perf_counter()
            parser_version = str(getattr(parser, "parser_version", "1.0"))
            cached_blocks = self._store.get_canonical_blocks(
                source.file_sha256,
                parser_version,
            )
            if cached_blocks:
                blocks: Sequence[models.ExtractedBlock] = cached_blocks
                inferred_pages = max(
                    (b.span.page_number or 0 for b in cached_blocks),
                    default=0,
                )
                total_pages = source.total_pages or inferred_pages or 1
            else:
                def _on_page(current_page: int, total_pages_arg: int) -> None:
                    stage = (
                        self._cfg.stage_ocr
                        if source.extension in self._image_extensions or source.extension == ".pdf"
                        else self._cfg.stage_fast_text
                    )
                    status = (
                        models.SourceStatus.OCR_RUNNING
                        if stage == self._cfg.stage_ocr
                        else models.SourceStatus.INDEXING_TEXT
                    )
                    pct = (
                        15.0 + 65.0 * (current_page / total_pages_arg)
                        if total_pages_arg > 0
                        else 25.0
                    )
                    self._store.update_source_status(
                        source.source_id,
                        status,
                        ocr_pages_done=current_page,
                        ocr_pages_total=total_pages_arg,
                    )
                    self._emit_progress(
                        on_progress=on_progress,
                        workspace_id=workspace.workspace_id,
                        source=source,
                        stage=stage,
                        current_page=current_page,
                        total_pages=total_pages_arg,
                        status=status,
                        total_count=total_enabled,
                        message=f"{source.file_name} — стр. {current_page}/{total_pages_arg}",
                        percent=round(pct, 1),
                    )

                parsed = self._parse_source_with_isolated_ocr(
                    workspace=workspace,
                    source=source,
                    parser=parser,
                    ocr_runtime=ocr_runtime,
                    total_enabled=total_enabled,
                    on_progress=on_progress,
                    on_page_cb=_on_page,
                    cancel=cancel,
                )
                blocks = parsed.blocks
                total_pages = parsed.total_pages
                self._store.save_canonical_blocks(
                    source_id=source.source_id,
                    file_sha256=source.file_sha256,
                    parser_version=parsed.parser_version,
                    ocr_version=parsed.ocr_version,
                    blocks=blocks,
                )

            chunks = self._chunker.chunk_blocks(
                blocks=blocks,
                source_id=source.source_id,
                workspace_id=workspace.workspace_id,
                source_name=source.file_name,
                relative_path=source.relative_path,
            )
            saved_chunks = self._store.save_chunks(
                source_id=source.source_id,
                workspace_id=workspace.workspace_id,
                chunks=chunks,
            )

            parse_ms = (time.perf_counter() - parse_started_at) * 1000.0
            self._emit_progress(
                on_progress=on_progress,
                workspace_id=workspace.workspace_id,
                source=source,
                stage=self._cfg.stage_embedding,
                current_page=0,
                total_pages=0,
                status=models.SourceStatus.INDEXING_TEXT,
                total_count=total_enabled,
                message=f"Построение векторов ({len(saved_chunks)} фрагм.): {source.file_name}",
                percent=85.0,
                processed_chunks=0,
                total_chunks=len(saved_chunks),
            )

            embed_started_at = time.perf_counter()
            if saved_chunks:
                self._embed_and_upsert_chunks(
                    chunks=saved_chunks,
                    embedder=embedder,
                    vec_index=vec_index,
                    cancel=cancel,
                    workspace_id=workspace.workspace_id,
                    source=source,
                    total_enabled=total_enabled,
                    on_progress=on_progress,
                    flush_on_cancel=False,
                )

            embed_ms = (time.perf_counter() - embed_started_at) * 1000.0
            total_ms = (time.perf_counter() - file_started_at) * 1000.0
            self._store.update_source_status(
                source.source_id,
                models.SourceStatus.INDEXED,
                error_message=None,
                ocr_pages_done=total_pages,
                ocr_pages_total=total_pages,
            )
            summary = self._store.get_coverage_summary(workspace.workspace_id)
            with self._progress_lock:
                self._active_indexed_count = summary.indexed_enabled_sources
            self._emit_progress(
                on_progress=on_progress,
                workspace_id=workspace.workspace_id,
                source=source,
                stage=self._cfg.stage_completed,
                current_page=total_pages,
                total_pages=total_pages,
                indexed_count=summary.indexed_enabled_sources,
                total_count=summary.enabled_sources,
                status=models.SourceStatus.INDEXED,
                message=f"Готово: {source.file_name}",
                percent=100.0,
            )
            _LOGGER.info(
                "Indexed source=%s workspace=%s chunks=%d pages=%d "
                "parse_ms=%.1f embed_ms=%.1f total_ms=%.1f",
                source.relative_path,
                workspace.workspace_id,
                len(saved_chunks),
                total_pages,
                parse_ms,
                embed_ms,
                total_ms,
            )
            self._log_audit(workspace.workspace_id, source.source_id, "indexed", {
                "chunks": len(saved_chunks),
                "total_pages": total_pages,
                "parse_ms": round(parse_ms, 1),
                "embed_ms": round(embed_ms, 1),
                "duration_ms": round(total_ms, 1),
            })
        except models.OperationCancelledError:
            self._store.update_source_status(source.source_id, models.SourceStatus.STALE)
            raise
        except Exception as exc:
            err_text = str(exc) or exc.__class__.__name__
            failed_ms = (time.perf_counter() - file_started_at) * 1000.0
            _LOGGER.warning(
                "Indexing failed source=%s workspace=%s duration_ms=%.1f error=%s",
                source.relative_path,
                workspace.workspace_id,
                failed_ms,
                err_text,
            )
            self._store.update_source_status(
                source.source_id,
                models.SourceStatus.FAILED,
                error_message=err_text,
            )
            self._emit_progress(
                on_progress=on_progress,
                workspace_id=workspace.workspace_id,
                source=source,
                stage=self._cfg.stage_failed,
                status=models.SourceStatus.FAILED,
                total_count=total_enabled,
                message=f"Ошибка ({source.file_name}): {err_text}",
            )
            self._log_audit(workspace.workspace_id, source.source_id, "failed", {
                "error": err_text,
                "duration_ms": round(failed_ms, 1),
            })

    def _parse_source_with_isolated_ocr(
        self,
        workspace: models.Workspace,
        source: models.SourceDocument,
        parser: interfaces.DocumentParser,
        ocr_runtime: interfaces.OCRProvider | None,
        total_enabled: int,
        on_progress: interfaces.IndexingProgressCb | None,
        on_page_cb: interfaces.PageProgressCb,
        cancel: models.CancelToken,
    ) -> models.ParsedDocument:
        """Use isolated ProcessPoolExecutor OCR workers for PDFs/images when configured."""
        ext = source.extension.lower()
        if (
            ext == ".pdf"
            and self._pdf_ocr_worker_fn is not None
            and self._ocr_cfg is not None
            and isinstance(parser, _InspectablePdfParser)
        ):
            native_blocks, ocr_pages, total_pages = parser.inspect_pages(
                source.file_path,
                cancel=cancel,
                on_page=on_page_cb,
            )
            if not ocr_pages:
                return models.ParsedDocument(
                    source_path=source.file_path,
                    blocks=tuple(native_blocks),
                    total_pages=total_pages,
                    ocr_pages_processed=0,
                    parser_version=str(getattr(parser, "parser_version", "pymupdf-v1")),
                    ocr_version=None,
                )

            ocr_total = len(ocr_pages)
            self._store.update_source_status(
                source.source_id,
                models.SourceStatus.OCR_QUEUED,
                ocr_pages_done=0,
                ocr_pages_total=ocr_total,
            )
            ocr_blocks: list[models.ExtractedBlock] = []
            done_pages = 0
            batch_size = max(1, self._cfg.ocr_page_batch_size)
            for start in range(0, ocr_total, batch_size):
                cancel.raise_if_cancelled()
                batch_pages = ocr_pages[start : start + batch_size]
                batch_timeout = self._lifecycle.ocr_page_timeout_s * max(1, len(batch_pages))
                page_results = self._lifecycle.run_isolated_ocr(
                    self._pdf_ocr_worker_fn,
                    str(source.file_path),
                    batch_pages,
                    self._ocr_cfg,
                    timeout_s=batch_timeout,
                    cancel=cancel,
                )
                for page_num, ocr_res in page_results:
                    done_pages += 1
                    cleaned = ocr_res.text.strip()
                    if cleaned:
                        ocr_blocks.append(
                            models.ExtractedBlock(
                                block_index=0,
                                text=cleaned,
                                span=models.EvidenceSpan(
                                    page_number=page_num,
                                    char_start=0,
                                    char_end=len(cleaned),
                                    extraction_method=models.ExtractionMethod.OCR,
                                    ocr_confidence=ocr_res.confidence,
                                ),
                            )
                        )
                    self._store.update_source_status(
                        source.source_id,
                        models.SourceStatus.OCR_RUNNING,
                        ocr_pages_done=done_pages,
                        ocr_pages_total=ocr_total,
                    )
                    self._emit_progress(
                        on_progress=on_progress,
                        workspace_id=workspace.workspace_id,
                        source=source,
                        stage=self._cfg.stage_ocr,
                        current_page=done_pages,
                        total_pages=ocr_total,
                        status=models.SourceStatus.OCR_RUNNING,
                        total_count=total_enabled,
                        message=f"{source.file_name} — OCR стр. {done_pages}/{ocr_total}",
                        percent=round(15.0 + 65.0 * (done_pages / max(1, ocr_total)), 1),
                    )

            merged = self._merge_blocks_by_page([*native_blocks, *ocr_blocks])
            ocr_ver = ocr_runtime.version() if ocr_runtime is not None else "rapidocr-isolated"
            return models.ParsedDocument(
                source_path=source.file_path,
                blocks=tuple(merged),
                total_pages=total_pages,
                ocr_pages_processed=ocr_total,
                parser_version=str(getattr(parser, "parser_version", "pymupdf-v1")),
                ocr_version=ocr_ver,
            )

        if (
            ext in self._image_extensions
            and self._image_ocr_worker_fn is not None
            and self._ocr_cfg is not None
        ):
            self._store.update_source_status(
                source.source_id,
                models.SourceStatus.OCR_RUNNING,
                ocr_pages_done=0,
                ocr_pages_total=1,
            )
            self._emit_progress(
                on_progress=on_progress,
                workspace_id=workspace.workspace_id,
                source=source,
                stage=self._cfg.stage_ocr,
                current_page=0,
                total_pages=1,
                status=models.SourceStatus.OCR_RUNNING,
                total_count=total_enabled,
                message=f"{source.file_name} — OCR стр. 1/1",
                percent=25.0,
            )
            img_res = self._lifecycle.run_isolated_ocr(
                self._image_ocr_worker_fn,
                str(source.file_path),
                self._ocr_cfg,
                cancel=cancel,
            )
            cleaned = img_res.text.strip()
            blocks: tuple[models.ExtractedBlock, ...] = ()
            if cleaned:
                blocks = (
                    models.ExtractedBlock(
                        block_index=0,
                        text=cleaned,
                        span=models.EvidenceSpan(
                            page_number=1,
                            char_start=0,
                            char_end=len(cleaned),
                            extraction_method=models.ExtractionMethod.OCR,
                            ocr_confidence=img_res.confidence,
                        ),
                    ),
                )
            ocr_ver = ocr_runtime.version() if ocr_runtime is not None else "rapidocr-isolated"
            return models.ParsedDocument(
                source_path=source.file_path,
                blocks=blocks,
                total_pages=1,
                ocr_pages_processed=1,
                parser_version=str(getattr(parser, "parser_version", "office-v1")),
                ocr_version=ocr_ver,
            )

        return parser.parse(
            source.file_path,
            ocr=ocr_runtime,
            on_page=on_page_cb,
            cancel=cancel,
        )

    @staticmethod
    def _merge_blocks_by_page(
        blocks: Sequence[models.ExtractedBlock],
    ) -> list[models.ExtractedBlock]:
        """Sort native and OCR blocks by page order and normalize sequential offsets."""
        ordered = sorted(
            blocks,
            key=lambda b: (b.span.page_number or 0, b.span.char_start, b.block_index),
        )
        normalized: list[models.ExtractedBlock] = []
        offset = 0
        for idx, blk in enumerate(ordered):
            span = models.EvidenceSpan(
                page_number=blk.span.page_number,
                sheet_name=blk.span.sheet_name,
                section_title=blk.span.section_title,
                char_start=offset,
                char_end=offset + len(blk.text),
                extraction_method=blk.span.extraction_method,
                ocr_confidence=blk.span.ocr_confidence,
                bbox=blk.span.bbox,
                media_path=blk.span.media_path,
                visual_caption=blk.span.visual_caption,
            )
            normalized.append(
                models.ExtractedBlock(
                    block_index=idx,
                    text=blk.text,
                    span=span,
                    table_header_prefix=blk.table_header_prefix,
                )
            )
            offset += len(blk.text) + 1
        return normalized

    def _embed_and_upsert_chunks(
        self,
        chunks: Sequence[models.SourceChunk],
        embedder: interfaces.EmbeddingProvider,
        vec_index: models.VectorIndexInfo,
        cancel: models.CancelToken,
        workspace_id: str,
        source: models.SourceDocument | None = None,
        total_enabled: int = 0,
        on_progress: interfaces.IndexingProgressCb | None = None,
        flush_on_cancel: bool = False,
    ) -> int:
        """Embed chunks in preferred batches, buffer upserts, log progress/ETA, and flush safely."""
        total_chunks = len(chunks)
        if total_chunks == 0:
            return 0

        preferred = getattr(embedder, "preferred_batch_size", self._cfg.embedding_batch_size)
        batch_size = max(
            1,
            int(preferred if preferred is not None else self._cfg.embedding_batch_size),
        )
        upsert_batch_size = max(1, int(self._cfg.vector_upsert_batch_size))
        total_batches = (total_chunks + batch_size - 1) // batch_size
        target_label = source.relative_path if source is not None else "rebuild_missing_vectors"

        pending_pairs: list[tuple[int, list[float]]] = []
        embedded_count = 0
        processed_chunks = 0
        total_embed_s = 0.0
        last_info_at = time.perf_counter()
        aborted = False

        try:
            for batch_idx, start in enumerate(range(0, total_chunks, batch_size)):
                cancel.raise_if_cancelled()
                self._lifecycle.wait_if_chat_active(cancel)
                batch = chunks[start : start + batch_size]

                with self._embed_lock:
                    batch_started_at = time.perf_counter()
                    vecs = self._embed_chunk_batch(embedder, batch, batch_size)
                    batch_elapsed_s = time.perf_counter() - batch_started_at

                batch_ms = batch_elapsed_s * 1000.0
                total_embed_s += batch_elapsed_s
                processed_chunks += len(batch)
                remaining_chunks = max(0, total_chunks - processed_chunks)
                eta_s = (
                    remaining_chunks * (total_embed_s / processed_chunks)
                    if processed_chunks > 0
                    else 0.0
                )

                for chunk, vec in zip(batch, vecs, strict=True):
                    if chunk.chunk_id is not None:
                        pending_pairs.append((chunk.chunk_id, vec))

                while len(pending_pairs) >= upsert_batch_size:
                    chunk_slice = pending_pairs[:upsert_batch_size]
                    del pending_pairs[:upsert_batch_size]
                    self._store.upsert_chunk_vectors(vec_index.index_id, chunk_slice)
                    embedded_count += len(chunk_slice)

                now = time.perf_counter()
                is_first = batch_idx == 0
                is_last = processed_chunks >= total_chunks
                _LOGGER.debug(
                    "Embedding batch source=%s workspace=%s batch=%d/%d chunks=%d/%d "
                    "batch_size=%d batch_ms=%.1f eta_s=%.1f",
                    target_label,
                    workspace_id,
                    batch_idx + 1,
                    total_batches,
                    processed_chunks,
                    total_chunks,
                    len(batch),
                    batch_ms,
                    eta_s,
                )
                if (
                    is_first
                    or is_last
                    or (now - last_info_at) >= self._cfg.embedding_log_interval_s
                ):
                    _LOGGER.info(
                        "Embedding progress source=%s workspace=%s chunks=%d/%d "
                        "batch_ms=%.1f eta_s=%.1f",
                        target_label,
                        workspace_id,
                        processed_chunks,
                        total_chunks,
                        batch_ms,
                        eta_s,
                    )
                    last_info_at = now
                if batch_ms >= self._cfg.slow_embedding_batch_warn_ms:
                    _LOGGER.warning(
                        "Slow embedding batch source=%s workspace=%s chunks=%d/%d "
                        "batch_size=%d batch_ms=%.1f threshold_ms=%.1f eta_s=%.1f",
                        target_label,
                        workspace_id,
                        processed_chunks,
                        total_chunks,
                        len(batch),
                        batch_ms,
                        self._cfg.slow_embedding_batch_warn_ms,
                        eta_s,
                    )

                if source is not None and on_progress is not None:
                    emb_pct = 85.0 + 13.0 * (processed_chunks / total_chunks)
                    self._emit_progress(
                        on_progress=on_progress,
                        workspace_id=workspace_id,
                        source=source,
                        stage=self._cfg.stage_embedding,
                        current_page=0,
                        total_pages=0,
                        status=models.SourceStatus.INDEXING_TEXT,
                        total_count=total_enabled,
                        message=f"Векторы {processed_chunks}/{total_chunks}: {source.file_name}",
                        percent=round(emb_pct, 1),
                        processed_chunks=processed_chunks,
                        total_chunks=total_chunks,
                    )
        except BaseException:
            aborted = True
            raise
        finally:
            if pending_pairs and (not aborted or flush_on_cancel):
                self._store.upsert_chunk_vectors(vec_index.index_id, list(pending_pairs))
                embedded_count += len(pending_pairs)
                pending_pairs.clear()

        return embedded_count

    @staticmethod
    def _embed_chunk_batch(
        embedder: interfaces.EmbeddingProvider,
        batch: Sequence[models.SourceChunk],
        batch_size: int,
    ) -> list[list[float]]:
        """Encode chunk batch via multimodal or text-only embedder depending on media presence."""
        supports_vision_fn = getattr(embedder, "supports_vision", None)
        has_vision = callable(supports_vision_fn) and bool(supports_vision_fn())
        if has_vision:
            resolved_paths = [
                c.span.media_path
                if (c.span.media_path and Path(c.span.media_path).is_file())
                else None
                for c in batch
            ]
            if any(path is not None for path in resolved_paths):
                items = [
                    models.MultimodalEmbedInput(text=chunk.text, image_path=media_path)
                    for chunk, media_path in zip(batch, resolved_paths, strict=True)
                ]
                return embedder.embed_multimodal(items, batch_size=batch_size)
        return embedder.embed_documents([c.text for c in batch], batch_size=batch_size)

    def _select_queued_sources(
        self,
        sources: Sequence[models.SourceDocument],
        retry_failed: bool,
    ) -> list[models.SourceDocument]:
        target_statuses = {
            models.SourceStatus.NEW,
            models.SourceStatus.STALE,
            models.SourceStatus.OCR_QUEUED,
            models.SourceStatus.OCR_RUNNING,
            models.SourceStatus.INDEXING_TEXT,
        }
        if retry_failed:
            target_statuses.add(models.SourceStatus.FAILED)
        return [s for s in sources if s.status in target_statuses]

    def _order_two_stage_queue(
        self,
        sources: Sequence[models.SourceDocument],
    ) -> list[models.SourceDocument]:
        """Prioritize fast native-text documents before PDFs and images so chat unlocks early."""
        fast_text: list[models.SourceDocument] = []
        pdfs: list[models.SourceDocument] = []
        images: list[models.SourceDocument] = []
        for src in sources:
            ext = src.extension.lower()
            if ext in self._image_extensions:
                images.append(src)
            elif ext == ".pdf":
                pdfs.append(src)
            else:
                fast_text.append(src)
        return [*fast_text, *pdfs, *images]

    def _iter_supported_files(self, root: Path) -> list[Path]:
        collected: list[Path] = []
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in sorted(filenames):
                if any(name.startswith(prefix) for prefix in self._cfg.ignored_prefixes):
                    continue
                path = Path(dirpath) / name
                ext = path.suffix.lower()
                if ext in self._cfg.ignored_extensions:
                    continue
                if ext not in self._cfg.supported_extensions:
                    continue
                collected.append(path)
        collected.sort(key=lambda p: p.as_posix().lower())
        return collected

    def _compute_sha256(self, file_path: Path) -> str:
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            while True:
                chunk = handle.read(self._cfg.hash_chunk_size_bytes)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _make_source_id(workspace_id: str, relative_path: str) -> str:
        raw = f"{workspace_id}:{relative_path}".encode()
        return hashlib.sha1(raw).hexdigest()[:16]

    def _emit_progress(
        self,
        on_progress: interfaces.IndexingProgressCb | None,
        workspace_id: str,
        source: models.SourceDocument,
        stage: str,
        current_page: int = 0,
        total_pages: int = 0,
        indexed_count: int | None = None,
        total_count: int = 0,
        status: models.SourceStatus = models.SourceStatus.INDEXING_TEXT,
        message: str = "",
        percent: float = 0.0,
        processed_chunks: int = 0,
        total_chunks: int = 0,
    ) -> None:
        if on_progress is None:
            return
        with self._progress_lock:
            resolved_indexed = (
                indexed_count if indexed_count is not None else self._active_indexed_count
            )
            on_progress(
                models.IndexingProgressEvent(
                    workspace_id=workspace_id,
                    source_id=source.source_id,
                    file_name=source.file_name,
                    stage=stage,
                    current_page=current_page,
                    total_pages=total_pages,
                    indexed_count=resolved_indexed,
                    total_count=total_count,
                    status=status,
                    message=message,
                    percent=percent,
                    processed_chunks=processed_chunks,
                    total_chunks=total_chunks,
                )
            )

    def _log_audit(
        self,
        workspace_id: str,
        source_id: str,
        event: str,
        details: dict[str, Any],
    ) -> None:
        if self._trace_logger is not None and hasattr(self._trace_logger, "log_ingestion_audit"):
            self._trace_logger.log_ingestion_audit(workspace_id, source_id, event, details)
