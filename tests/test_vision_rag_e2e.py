"""End-to-end tests for Level-3 Late On-Demand Vision RAG, ONNX wiring, and UI bbox preview."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import fitz
import httpx
from fastapi.testclient import TestClient
from PIL import Image

from aisearch.adapters import config as adapters_config
from aisearch.adapters.embeddings import config as emb_config
from aisearch.adapters.embeddings import llama_embedder, onnx_multimodal_gemma
from aisearch.adapters.llm import llama_server
from aisearch.adapters.storage import sqlite_store
from aisearch.application import config as app_config
from aisearch.application import indexing, lifecycle, model_manager, rag_pipeline
from aisearch.core import config as core_config
from aisearch.domain import models
from aisearch.ui import server as ui_server


def _write_png(path: Path, color: tuple[int, int, int] = (20, 120, 220)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 48), color=color)
    img.save(path, format="PNG")
    return path


class _Probe16GB:
    def probe(self, target_dir: Path | None = None) -> models.HardwareInfo:
        _ = target_dir
        return models.HardwareInfo(
            16384, 12000, 10000, 4, 8, True, True, False, True, True, 50000
        )

    def check_compatibility(
        self,
        required_ram_mb: int,
        required_disk_mb: int,
        requires_avx2: bool,
        target_dir: Path | None = None,
    ) -> models.CompatibilityReport:
        _ = (required_disk_mb, requires_avx2, target_dir)
        return models.CompatibilityReport(True, True, True, True, required_ram_mb, 10000, 0.0)


def test_llama_server_build_command_mmproj_and_fallback(tmp_path: Path) -> None:
    mgr = llama_server.LlamaServerProcess()
    binary = tmp_path / "llama-server.exe"
    gguf = tmp_path / "model.gguf"
    mmproj = tmp_path / "gemma-4-E4B-it-mmproj-F16.gguf"
    mmproj.write_bytes(b"MMPROJ")
    model = models.ModelProfile(
        model_id="gemma-4-e4b-q4_k_m",
        display_name="Gemma 4 E4B",
        role=models.ModelRole.LLM,
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filename="gemma-4-E4B-it-Q4_K_M.gguf",
        quantization="Q4_K_M",
        estimated_ram_mb=5400,
        estimated_disk_mb=4800,
        local_path=gguf,
    )

    cmd_with = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8080,
        threads=4,
        model=model,
        runtime_cfg=models.LLMRuntimeConfig(mmproj_path=mmproj, image_max_tokens=256),
    )
    assert "--mmproj" in cmd_with
    assert cmd_with[cmd_with.index("--mmproj") + 1] == str(mmproj)
    assert "--image-max-tokens" in cmd_with
    assert cmd_with[cmd_with.index("--image-max-tokens") + 1] == "256"

    cmd_missing = mgr._build_command(
        binary_path=binary,
        model_path=gguf,
        host="127.0.0.1",
        port=8081,
        threads=4,
        model=model,
        runtime_cfg=models.LLMRuntimeConfig(mmproj_path=tmp_path / "missing.gguf"),
    )
    assert "--mmproj" not in cmd_missing
    assert "--image-max-tokens" not in cmd_missing


def test_llama_server_stream_generate_multimodal_image_url_payload(tmp_path: Path) -> None:
    png_path = _write_png(tmp_path / "fig1.png")
    captured: list[dict[str, Any]] = []
    sse_body = (
        'data: {"choices": [{"delta": {"content": "Схема"}, "finish_reason": "stop"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    provider = llama_server.LlamaServerLLMProvider(
        external_base_url="http://127.0.0.1:9993",
        http_transport=httpx.MockTransport(_handler),
    )
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"MMPROJ")
    provider.start(
        models.ModelProfile(
            model_id="gemma-4-e4b-q4_k_m",
            display_name="Gemma 4",
            role=models.ModelRole.LLM,
            repo_id="unsloth/gemma-4-E4B-it-GGUF",
            filename="model.gguf",
            quantization="Q4_K_M",
            estimated_ram_mb=5400,
            estimated_disk_mb=4800,
        ),
        models.LLMRuntimeConfig(mmproj_path=mmproj),
    )

    list(
        provider.stream_generate(
            [
                models.ChatMessage(role="system", content="Системная инструкция"),
                models.ChatMessage(
                    role="user",
                    content="Опиши схему",
                    image_paths=(str(png_path), str(tmp_path / "absent.png")),
                ),
            ],
            models.GenerationConfig(suppress_thinking=True),
            models.CancelToken(),
        )
    )

    sent_msgs = captured[0]["messages"]
    assert sent_msgs[0] == {"role": "system", "content": "Системная инструкция"}
    user_content = sent_msgs[1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0] == {"type": "text", "text": "Опиши схему"}
    assert user_content[1]["type"] == "image_url"
    url = user_content[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(url.split(",", 1)[1])
    assert decoded == png_path.read_bytes()


def test_model_manager_presets_onnx_fallback_and_mmproj_download(tmp_path: Path) -> None:
    core_cfg = core_config.CoreConfig(paths=core_config.CorePathsConfig.from_root(tmp_path))
    adapters_cfg = adapters_config.AdaptersConfig.from_core(core_cfg)
    probe = _Probe16GB()
    mgr = lifecycle.DefaultModelLifecycleManager(probe)
    dl_calls: list[tuple[str, tuple[str, ...], Path, bool]] = []

    class _StubDL:
        def parse_hf_url(self, url_or_repo: str) -> tuple[str, str | None]:
            return url_or_repo, None

        def list_gguf_files(
            self, repo_id: str, hf_token: str | None = None
        ) -> list[models.HFRepoFile]:
            _ = (repo_id, hf_token)
            return []

        def download_model(self, *args: Any, **kwargs: Any) -> Path:
            _ = (args, kwargs)
            return tmp_path / "unused.gguf"

        def download_files(
            self,
            repo_id: str,
            filenames: Sequence[str],
            target_dir: Path,
            on_progress: Any = None,
            cancel: Any = None,
            hf_token: str | None = None,
            preserve_subdirs: bool = True,
        ) -> list[Path]:
            _ = (on_progress, cancel, hf_token)
            dl_calls.append((repo_id, tuple(filenames), target_dir, preserve_subdirs))
            created: list[Path] = []
            for rel in filenames:
                dest = target_dir / rel if preserve_subdirs else target_dir / Path(rel).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"ONNX_OR_MMPROJ")
                created.append(dest)
            return created

    svc = model_manager.ModelManagerService(
        adapters_cfg=adapters_cfg,
        hardware_probe=probe,
        downloader=_StubDL(),
        lifecycle_mgr=mgr,
    )

    gemma_llm = svc.get_llm_profile("gemma-4-e4b-q4_k_m")
    assert gemma_llm.mmproj_filename == "mmproj-F16.gguf"
    assert gemma_llm.mmproj_local_path is not None
    assert svc.build_llm_runtime_config(gemma_llm).mmproj_path is None

    # Both Q8_0 fallback and ONNX multimodal presets exist
    q8_emb = svc.get_embedding_profile("embeddinggemma-2-q8_0")
    onnx_emb = svc.get_embedding_profile("embeddinggemma-2-onnx-multimodal")
    assert q8_emb.dimension == 768
    assert onnx_emb.backend == "onnx_multimodal_gemma"
    assert onnx_emb.abstention_thresholds.hard_reject_threshold == 0.62
    assert onnx_emb.abstention_thresholds.answer_floor_threshold == 0.67

    # Fallback when ONNX not downloaded, while Q8_0 GGUF exists
    assert q8_emb.model_profile is not None and q8_emb.model_profile.local_path is not None
    q8_emb.model_profile.local_path.parent.mkdir(parents=True, exist_ok=True)
    q8_emb.model_profile.local_path.write_bytes(b"GGUF")
    fb_provider = svc.create_embedding_provider(onnx_emb)
    assert isinstance(fb_provider, llama_embedder.LlamaServerEmbeddingProvider)

    # Download ONNX INT8 files -> OnnxMultimodalGemmaEmbedder instantiated directly
    svc.download_preset_or_hf_model(
        "embeddinggemma-2-onnx-multimodal",
        role=models.ModelRole.EMBEDDING,
    )
    assert dl_calls[0][1] == emb_config.DEFAULT_ONNX_GEMMA_CONFIG.required_download_files
    assert dl_calls[0][3] is True
    onnx_provider = svc.create_embedding_provider(onnx_emb)
    assert isinstance(onnx_provider, onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder)

    # Download mmproj -> saved at mmproj_local_path and wired into runtime_cfg
    mmproj_out = svc.download_mmproj("gemma-4-e4b-q4_k_m")
    assert mmproj_out == gemma_llm.mmproj_local_path
    assert mmproj_out.is_file()
    rt = svc.build_llm_runtime_config(gemma_llm)
    assert rt.mmproj_path == gemma_llm.mmproj_local_path
    assert rt.image_max_tokens == 256


def test_indexing_multimodal_embed_and_merge_preserves_visual_span(tmp_path: Path) -> None:
    crop_path = _write_png(tmp_path / "crops" / "fig_p1.png")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    pdf_file = docs_dir / "manual.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    class _VisualPdfParser:
        parser_version = "pymupdf-v1"

        def supported_extensions(self) -> frozenset[str]:
            return frozenset({".pdf"})

        def parse(
            self,
            path: Path,
            ocr: Any,
            on_page: Any,
            cancel: models.CancelToken,
        ) -> models.ParsedDocument:
            _ = (ocr, on_page, cancel)
            return models.ParsedDocument(
                source_path=path,
                blocks=(
                    models.ExtractedBlock(
                        block_index=0,
                        text="Рисунок 1 — Схема подключения ОМП",
                        span=models.EvidenceSpan(
                            page_number=1,
                            char_start=0,
                            char_end=34,
                            extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
                            bbox=(0.1, 0.2, 0.8, 0.6),
                            media_path=str(crop_path),
                            visual_caption="Рисунок 1 — Схема подключения ОМП",
                        ),
                    ),
                ),
                total_pages=1,
                parser_version=self.parser_version,
            )

    class _MultimodalStubEmbedder:
        def __init__(self) -> None:
            self._profile = models.EmbeddingProfile(
                model_id="embeddinggemma-2-onnx-multimodal",
                display_name="MM",
                dimension=4,
                max_tokens=8192,
                backend="onnx_multimodal_gemma",
            )
            self.multimodal_calls: list[list[models.MultimodalEmbedInput]] = []

        @property
        def profile(self) -> models.EmbeddingProfile:
            return self._profile

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def supports_vision(self) -> bool:
            return True

        def embed_query(self, text: str) -> list[float]:
            _ = text
            return [1.0, 0.0, 0.0, 0.0]

        def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
            _ = batch_size
            return [[0.5, 0.5, 0.0, 0.0] for _ in texts]

        def embed_multimodal(
            self, items: Sequence[models.MultimodalEmbedInput], batch_size: int = 8
        ) -> list[list[float]]:
            _ = batch_size
            self.multimodal_calls.append(list(items))
            return [[1.0, 0.0, 0.0, 0.0] for _ in items]

    store = sqlite_store.SQLiteKnowledgeStore(tmp_path / "ws.db")
    store.initialize()
    try:
        ws = models.Workspace(
            workspace_id="ws-vis",
            name="Vis",
            mode=models.WorkspaceMode.CUSTOM_FOLDER,
            root_path=docs_dir,
            db_path=tmp_path / "ws.db",
            created_at=datetime.now(),
        )
        store.upsert_workspace(ws)
        probe = _Probe16GB()
        orch = indexing.IndexingOrchestrator(
            store=store,
            parsers=[_VisualPdfParser()],
            lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe),
        )
        emb = _MultimodalStubEmbedder()
        summary = orch.index_workspace(ws, emb)
        assert summary.indexed_enabled_sources == 1
        assert len(emb.multimodal_calls) == 1
        assert emb.multimodal_calls[0][0].image_path == str(crop_path)

        # Verify _merge_blocks_by_page preserves bbox, media_path, visual_caption
        merged = orch._merge_blocks_by_page([
            models.ExtractedBlock(
                block_index=0,
                text="Fig",
                span=models.EvidenceSpan(
                    page_number=2,
                    extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
                    bbox=(0.2, 0.3, 0.7, 0.8),
                    media_path=str(crop_path),
                    visual_caption="Caption",
                ),
            )
        ])
        assert merged[0].span.bbox == (0.2, 0.3, 0.7, 0.8)
        assert merged[0].span.media_path == str(crop_path)
        assert merged[0].span.visual_caption == "Caption"
    finally:
        store.close()


def test_rag_pipeline_late_on_demand_vision_and_4096_clamp(tmp_path: Path) -> None:
    crop1 = _write_png(tmp_path / "c1.png", (10, 20, 30))
    crop2 = _write_png(tmp_path / "c2.png", (40, 50, 60))
    crop3 = _write_png(tmp_path / "c3.png", (70, 80, 90))
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"MMPROJ")

    src = models.SourceDocument(
        source_id="src-1",
        workspace_id="ws-1",
        file_path=tmp_path / "doc.pdf",
        relative_path="doc.pdf",
        file_name="doc.pdf",
        extension=".pdf",
        size_bytes=100,
        mtime_ns=1,
        file_sha256="a" * 64,
        enabled=True,
        status=models.SourceStatus.INDEXED,
    )
    candidates = [
        models.RetrievalCandidate(
            chunk=models.SourceChunk(
                chunk_id=idx,
                source_id="src-1",
                workspace_id="ws-1",
                chunk_index=idx,
                text=f"Рисунок {idx} — схема подключения линии {idx}.",
                span=models.EvidenceSpan(
                    page_number=idx,
                    extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
                    media_path=str(crop_p),
                ),
                chunking_version="v1",
                source_name="doc.pdf",
                relative_path="doc.pdf",
            ),
            dense_score=0.90 - idx * 0.02,
            rrf_score=0.05,
        )
        for idx, crop_p in enumerate((crop1, crop2, crop3), start=1)
    ]

    class _Store:
        def get_coverage_summary(self, workspace_id: str) -> models.DatabaseCoverageSummary:
            _ = workspace_id
            return models.DatabaseCoverageSummary(
                workspace_id="ws-1",
                total_sources=1,
                enabled_sources=1,
                indexed_enabled_sources=1,
                pending_enabled_sources=0,
                stale_enabled_sources=0,
                failed_enabled_sources=0,
                total_chunks=3,
                active_embedding_model_id="emb-mm",
                active_vector_index_id="idx-1",
                chat_unlocked=True,
                is_complete=True,
                sources=(src,),
            )

        def ensure_vector_index(self, *args: Any, **kwargs: Any) -> models.VectorIndexInfo:
            _ = (args, kwargs)
            return models.VectorIndexInfo(
                "idx-1", "ws-1", "emb-mm", "v1", 4, "vec_1", True, datetime.now()
            )

        def hybrid_search(self, *args: Any, **kwargs: Any) -> list[models.RetrievalCandidate]:
            _ = (args, kwargs)
            return list(candidates)

    class _Emb:
        profile = models.EmbeddingProfile(
            model_id="emb-mm",
            display_name="MM",
            dimension=4,
            max_tokens=8192,
            abstention_thresholds=models.AbstentionConfig(0.62, 0.67, True),
            is_calibrated=True,
        )

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def embed_query(self, text: str) -> list[float]:
            _ = text
            return [1.0, 0.0, 0.0, 0.0]

        def embed_documents(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
            _ = batch_size
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def supports_vision(self) -> bool:
            return True

        def embed_multimodal(
            self, items: Sequence[models.MultimodalEmbedInput], batch_size: int = 8
        ) -> list[list[float]]:
            _ = batch_size
            return [[1.0, 0.0, 0.0, 0.0] for _ in items]

    class _CapturingLLM:
        def __init__(self) -> None:
            self.calls: list[tuple[list[models.ChatMessage], models.GenerationConfig]] = []
            self._running = False

        def start(self, model: models.ModelProfile, runtime_cfg: models.LLMRuntimeConfig) -> None:
            _ = (model, runtime_cfg)
            self._running = True

        def stop(self) -> None:
            self._running = False

        def is_running(self) -> bool:
            return self._running

        def active_model_id(self) -> str | None:
            return "gemma-4-e4b-q4_k_m" if self._running else None

        def stream_generate(
            self,
            messages: Sequence[models.ChatMessage],
            gen_cfg: models.GenerationConfig,
            cancel: models.CancelToken,
        ) -> Iterator[models.TokenDelta]:
            _ = cancel
            self.calls.append((list(messages), gen_cfg))
            if len(self.calls) == 1 and not gen_cfg.suppress_thinking:
                # Simulate thinking budget exhaustion to verify base_messages preserved in Pass 2
                yield models.TokenDelta(
                    text="",
                    reasoning_text="Думаю...",
                    is_finished=True,
                    finish_reason="length",
                )
                return
            yield models.TokenDelta(
                text="На схеме [1] показано подключение линии.",
                is_finished=True,
                finish_reason="stop",
                completion_tokens=10,
            )

    probe = _Probe16GB()
    llm = _CapturingLLM()
    pipe = rag_pipeline.RagPipeline(
        store=_Store(),  # type: ignore[arg-type]
        llm_provider=llm,
        lifecycle_mgr=lifecycle.DefaultModelLifecycleManager(probe, llm),
        hardware_probe=probe,
        rag_cfg=app_config.DEFAULT_APPLICATION_CONFIG.rag,
    )
    ws = models.Workspace(
        "ws-1",
        "WS",
        models.WorkspaceMode.GLOBAL,
        tmp_path,
        tmp_path / "ws.db",
        datetime.now(),
    )
    llm_prof = models.ModelProfile(
        "gemma-4-e4b-q4_k_m",
        "Gemma 4",
        models.ModelRole.LLM,
        "r",
        "f",
        "Q4_K_M",
        5400,
        4800,
    )

    # With mmproj present: up to 2 images attached, Pass 2 preserves base_messages
    events_vis = list(
        pipe.stream_ask(
            workspace=ws,
            query="Что показано на схеме?",
            embedder=_Emb(),
            llm_profile=llm_prof,
            runtime_cfg=models.LLMRuntimeConfig(
                n_ctx=4096,
                mmproj_path=mmproj,
                image_max_tokens=256,
            ),
            gen_cfg=models.GenerationConfig(max_tokens=3900, suppress_thinking=False),
            enable_thinking=True,
        )
    )
    assert any(ev.event_type == "verification" for ev in events_vis)
    pass1_msgs, pass1_cfg = llm.calls[0]
    pass2_msgs, pass2_cfg = llm.calls[1]
    assert pass1_msgs[-1].image_paths == (str(crop1), str(crop2))
    assert pass2_msgs[: len(pass1_msgs)] == pass1_msgs
    text_only_est = pipe._estimate_messages_tokens(pass1_msgs, image_max_tokens=0)
    assert pass1_cfg.max_tokens == 4096 - (text_only_est + 512) - pipe._cfg.ctx_safety_margin_tokens
    assert pass2_cfg.max_tokens <= pass1_cfg.max_tokens

    # Without mmproj on disk: smooth text-only fallback, no images attached
    llm.calls.clear()
    list(
        pipe.stream_ask(
            workspace=ws,
            query="Что показано на схеме?",
            embedder=_Emb(),
            llm_profile=llm_prof,
            runtime_cfg=models.LLMRuntimeConfig(n_ctx=4096, mmproj_path=None),
            gen_cfg=models.GenerationConfig(max_tokens=3900, suppress_thinking=True),
        )
    )
    no_vis_msgs, no_vis_cfg = llm.calls[0]
    assert no_vis_msgs[-1].image_paths == ()
    assert no_vis_cfg.max_tokens > pass1_cfg.max_tokens


def test_ui_chunk_bbox_highlight_and_crop_endpoint(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scheme.pdf"
    doc = fitz.open()
    doc.new_page(width=595, height=842)
    doc.new_page(width=595, height=842)
    doc.save(str(pdf_path))
    doc.close()

    crop_path = _write_png(tmp_path / "scheme_crop.png")
    docx_crop = _write_png(tmp_path / "docx_crop.png", (100, 150, 200))

    pdf_src = models.SourceDocument(
        source_id="src-pdf",
        workspace_id="global",
        file_path=pdf_path,
        relative_path="scheme.pdf",
        file_name="scheme.pdf",
        extension=".pdf",
        size_bytes=100,
        mtime_ns=1,
        file_sha256="a" * 64,
        enabled=True,
        status=models.SourceStatus.INDEXED,
        total_pages=2,
    )
    docx_src = models.SourceDocument(
        source_id="src-docx",
        workspace_id="global",
        file_path=tmp_path / "guide.docx",
        relative_path="guide.docx",
        file_name="guide.docx",
        extension=".docx",
        size_bytes=100,
        mtime_ns=1,
        file_sha256="b" * 64,
        enabled=True,
        status=models.SourceStatus.INDEXED,
    )
    pdf_chunk = models.SourceChunk(
        chunk_id=101,
        source_id="src-pdf",
        workspace_id="global",
        chunk_index=0,
        text="Рисунок 76 — Пример настройки связи.",
        span=models.EvidenceSpan(
            page_number=2,
            extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
            bbox=(0.2, 0.3, 0.8, 0.5),
            media_path=str(crop_path),
            visual_caption="Рисунок 76 — Пример настройки связи",
        ),
        chunking_version="v1",
        source_name="scheme.pdf",
        relative_path="scheme.pdf",
    )
    docx_chunk = models.SourceChunk(
        chunk_id=102,
        source_id="src-docx",
        workspace_id="global",
        chunk_index=0,
        text="Иллюстрация из DOCX.",
        span=models.EvidenceSpan(
            extraction_method=models.ExtractionMethod.VISUAL_FIGURE,
            media_path=str(docx_crop),
            visual_caption="Иллюстрация из DOCX",
        ),
        chunking_version="v1",
        source_name="guide.docx",
        relative_path="guide.docx",
    )

    class _UIFacadeStub:
        ws = models.Workspace(
            "global",
            "Global",
            models.WorkspaceMode.GLOBAL,
            tmp_path,
            tmp_path / "ws.db",
            datetime.now(),
        )

        def init_global_workspace(self) -> models.Workspace:
            return self.ws

        def get_workspace(self, workspace_id: str) -> models.Workspace | None:
            _ = workspace_id
            return self.ws

        def get_chunk_preview(self, chunk_id: int) -> models.SourceChunk | None:
            return {101: pdf_chunk, 102: docx_chunk}.get(chunk_id)

        def get_source(self, source_id: str) -> models.SourceDocument | None:
            return {"src-pdf": pdf_src, "src-docx": docx_src}.get(source_id)

    app = ui_server.create_app(facade=_UIFacadeStub(), app_token="vis-tok")  # type: ignore[arg-type]
    client = TestClient(app)
    headers = {"X-App-Token": "vis-tok"}

    pdf_res = client.get("/api/chunks/101", headers=headers)
    assert pdf_res.status_code == 200
    pdf_data = pdf_res.json()
    assert pdf_data["is_pdf"] is True
    assert pdf_data["has_visual_crop"] is True
    assert pdf_data["visual_caption"] == "Рисунок 76 — Пример настройки связи"
    assert pdf_data["highlights_by_page"]["2"] == [
        {"x": 20.0, "y": 30.0, "w": 60.0, "h": 20.0}
    ]

    docx_res = client.get("/api/chunks/102", headers=headers)
    assert docx_res.status_code == 200
    docx_data = docx_res.json()
    assert docx_data["is_pdf"] is False
    assert docx_data["has_visual_crop"] is True

    crop_res = client.get("/api/chunks/102/crop", headers=headers)
    assert crop_res.status_code == 200
    assert crop_res.headers["content-type"].startswith("image/png")
    assert crop_res.content == docx_crop.read_bytes()
