"""Tests for OnnxMultimodalGemmaEmbedder, supports_vision, and HF multi-file downloads."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from aisearch.adapters.embeddings import config as emb_config
from aisearch.adapters.embeddings import fastembed_onnx, llama_embedder, onnx_multimodal_gemma
from aisearch.adapters.models import config as dl_config
from aisearch.adapters.models import hf_downloader
from aisearch.domain import models
from aisearch.ports import interfaces


class _FakeTokenizer:
    """Deterministic whitespace+special-token tokenizer mimicking tokenizers.Tokenizer."""

    def __init__(self, cfg: emb_config.OnnxMultimodalGemmaConfig) -> None:
        self._cfg = cfg

    def encode(self, text: str) -> SimpleNamespace:
        tokens = text.replace(self._cfg.boi_token, f" {self._cfg.boi_token} ")
        tokens = tokens.replace(self._cfg.image_token, f" {self._cfg.image_token} ")
        tokens = tokens.replace(self._cfg.eoi_token, f" {self._cfg.eoi_token} ")
        ids: list[int] = [2]  # <bos>
        for part in tokens.split():
            if part == self._cfg.boi_token:
                ids.append(self._cfg.boi_token_id)
            elif part == self._cfg.image_token:
                ids.append(self._cfg.image_token_id)
            elif part == self._cfg.eoi_token:
                ids.append(self._cfg.eoi_token_id)
            else:
                ids.append(100 + (sum(ord(ch) for ch in part) % 1000))
        ids.append(1)  # <eos>
        return SimpleNamespace(ids=ids)


class _FakeVisionSession:
    def __init__(self, proj_dim: int = 512) -> None:
        self.proj_dim = proj_dim
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(feed)
        pos_ids = feed["pixel_position_ids"]
        valid_patches = int(np.sum(pos_ids[..., 0] >= 0))
        soft_tokens = max(1, valid_patches // 9)
        feats = np.ones((soft_tokens, self.proj_dim), dtype=np.float32) * 0.25
        return [feats]


class _FakeTextSession:
    def __init__(
        self,
        dim: int = 768,
        cfg: emb_config.OnnxMultimodalGemmaConfig | None = None,
    ) -> None:
        self.dim = dim
        self.cfg = cfg or emb_config.DEFAULT_ONNX_GEMMA_CONFIG
        self.calls: list[dict[str, np.ndarray]] = []

    def get_outputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(name="last_hidden_state"),
            SimpleNamespace(name="sentence_embedding"),
        ]

    def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(feed)
        input_ids = feed["input_ids"]
        batch_size, seq_len = input_ids.shape
        total_img_tokens = int(np.sum(input_ids == self.cfg.image_token_id))
        assert total_img_tokens == feed["image_features"].shape[0]
        last_hidden = np.zeros((batch_size, seq_len, self.dim), dtype=np.float32)
        sent = np.zeros((batch_size, self.dim), dtype=np.float32)
        for row_idx in range(batch_size):
            has_img = bool(np.any(input_ids[row_idx] == self.cfg.image_token_id))
            sent[row_idx, 0] = 3.0 if has_img else 1.5
            sent[row_idx, 1] = 4.0
        return [last_hidden, sent]


def _seed_onnx_dir(base_dir: Path, include_vision: bool = True) -> Path:
    onnx_dir = base_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    (onnx_dir / "model_quantized.onnx").write_bytes(b"fake-text-onnx")
    (onnx_dir / "model_quantized.onnx_data").write_bytes(b"fake-text-data")
    if include_vision:
        (onnx_dir / "vision_encoder_quantized.onnx").write_bytes(b"fake-vision-onnx")
        (onnx_dir / "vision_encoder_quantized.onnx_data").write_bytes(b"fake-vision-data")
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return base_dir


def test_image_preprocessing_aspect_ratio_patchify_and_padding(tmp_path: Path) -> None:
    img_path = tmp_path / "diagram.png"
    Image.new("RGB", (800, 400), color=(255, 128, 0)).save(img_path)

    patches, pos_ids, soft_tokens = onnx_multimodal_gemma.preprocess_image_file(img_path)

    assert patches.shape == (2520, 768)
    assert patches.dtype == np.float32
    assert pos_ids.shape == (2520, 2)
    assert pos_ids.dtype == np.int64
    assert 1 <= soft_tokens <= 280

    valid_patches = soft_tokens * 9
    assert float(patches[:valid_patches].max()) <= 1.0
    assert float(patches[:valid_patches].min()) >= 0.0
    assert np.all(patches[valid_patches:] == 0.0)
    assert np.all(pos_ids[:valid_patches] >= 0)
    assert np.all(pos_ids[valid_patches:] == -1)


def test_onnx_multimodal_gemma_interleaved_and_l2_normalized_768d(tmp_path: Path) -> None:
    model_dir = _seed_onnx_dir(tmp_path / "gemma_onnx", include_vision=True)
    img_path = tmp_path / "scheme.png"
    Image.new("RGB", (320, 240), color=(30, 150, 220)).save(img_path)

    cfg = emb_config.DEFAULT_ONNX_GEMMA_CONFIG
    vision_sess = _FakeVisionSession()
    text_sess = _FakeTextSession(dim=768, cfg=cfg)

    def _factory(path: Path, threads: int) -> Any:
        assert threads == 3
        if "vision_encoder" in path.name:
            return vision_sess
        return text_sess

    profile = emb_config.build_onnx_multimodal_gemma_profile(model_dir, cfg=cfg)
    embedder = onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(
        embedding_profile=profile,
        threads=3,
        session_factory=_factory,
        tokenizer_loader=lambda _p: _FakeTokenizer(cfg),
    )

    assert isinstance(embedder, interfaces.EmbeddingProvider)
    assert embedder.supports_vision() is True

    embedder.start()
    q_vec = embedder.embed_query("схема подключения ДЗЛ")
    assert len(q_vec) == 768
    assert pytest.approx(math.sqrt(sum(x * x for x in q_vec)), rel=1e-5) == 1.0
    assert len(vision_sess.calls) == 0

    broken_path = tmp_path / "corrupt.png"
    broken_path.write_bytes(b"not-a-valid-png")

    items = [
        models.MultimodalEmbedInput(
            text="Смотри <|image|> на схеме",
            image_path=str(img_path),
        ),
        models.MultimodalEmbedInput(text="Чистый текстовый чанк", image_path=None),
        models.MultimodalEmbedInput(
            text="Битая картинка fallback",
            image_path=str(broken_path),
        ),
    ]
    vecs = embedder.embed_multimodal(items, batch_size=8)

    assert len(vecs) == 3
    for vec in vecs:
        assert len(vec) == 768
        assert pytest.approx(math.sqrt(sum(x * x for x in vec)), rel=1e-5) == 1.0

    assert len(vision_sess.calls) == 1
    assert vision_sess.calls[0]["pixel_values"].shape == (1, 2520, 768)
    assert text_sess.calls[-1]["input_ids"].shape[0] == 3
    assert text_sess.calls[-1]["video_features"].shape == (0, 512)
    assert text_sess.calls[-1]["audio_features"].shape == (0, 512)
    assert vecs[0][0] != vecs[1][0]

    embedder.stop()
    assert embedder.supports_vision() is True


def test_onnx_embedder_without_vision_file_falls_back_to_text_and_rejects_fp16(
    tmp_path: Path,
) -> None:
    model_dir = _seed_onnx_dir(tmp_path / "text_only_gemma", include_vision=False)
    img_path = tmp_path / "img.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img_path)

    cfg = emb_config.DEFAULT_ONNX_GEMMA_CONFIG
    text_sess = _FakeTextSession(dim=768, cfg=cfg)
    profile = emb_config.build_onnx_multimodal_gemma_profile(model_dir, cfg=cfg)

    embedder = onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(
        embedding_profile=profile,
        session_factory=lambda _p, _t: text_sess,
        tokenizer_loader=lambda _p: _FakeTokenizer(cfg),
    )
    assert embedder.supports_vision() is False
    embedder.start()
    assert embedder.supports_vision() is False

    vecs = embedder.embed_multimodal(
        [models.MultimodalEmbedInput(text="Текст без vision", image_path=str(img_path))]
    )
    assert len(vecs) == 1
    assert len(vecs[0]) == 768
    assert text_sess.calls[0]["image_features"].shape == (0, 512)

    fp16_profile = models.EmbeddingProfile(
        model_id="embeddinggemma-2-onnx-fp16",
        display_name="Bad FP16 ONNX",
        dimension=768,
        max_tokens=8192,
        model_profile=models.ModelProfile(
            model_id="embeddinggemma-2-onnx-fp16",
            display_name="Bad FP16 ONNX",
            role=models.ModelRole.EMBEDDING,
            repo_id=cfg.repo_id,
            filename="onnx/model_fp16.onnx",
            quantization="FP16",
            estimated_ram_mb=600,
            estimated_disk_mb=600,
            local_path=model_dir,
        ),
    )
    with pytest.raises(llama_embedder.ForbiddenQuantizationError):
        onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(fp16_profile)


def test_text_embedders_report_supports_vision_false_and_fallback_multimodal() -> None:
    captured: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body["input"])
        data = [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data})

    llama_prof = models.EmbeddingProfile(
        model_id="custom-llama-emb",
        display_name="Custom Llama",
        dimension=2,
        max_tokens=512,
        query_prefix="q: ",
        passage_prefix="p: ",
    )
    llama_prov = llama_embedder.LlamaServerEmbeddingProvider(
        embedding_profile=llama_prof,
        external_base_url="http://127.0.0.1:9997",
        http_transport=httpx.MockTransport(handler),
    )
    llama_prov.start()
    assert isinstance(llama_prov, interfaces.EmbeddingProvider)
    assert llama_prov.supports_vision() is False
    llama_vecs = llama_prov.embed_multimodal(
        [models.MultimodalEmbedInput(text="текст 1", image_path="/nonexistent/img.png")]
    )
    assert captured == [["p: текст 1"]]
    assert pytest.approx(llama_vecs[0][0], rel=1e-5) == 0.6

    seen_fast: list[str] = []

    class _FakeTextEmb:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def embed(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            seen_fast.extend(texts)
            return [[0.0, 2.0] for _ in texts]

    fast_prof = models.EmbeddingProfile(
        model_id="intfloat/multilingual-e5-small",
        display_name="E5",
        dimension=2,
        max_tokens=512,
    )
    fast_prov = fastembed_onnx.FastEmbedOnnxProvider(
        fast_prof,
        text_embedding_cls=_FakeTextEmb,
    )
    assert isinstance(fast_prov, interfaces.EmbeddingProvider)
    assert fast_prov.supports_vision() is False
    fast_vecs = fast_prov.embed_multimodal(
        [models.MultimodalEmbedInput(text="фрагмент", image_path="scheme.png")]
    )
    assert seen_fast == ["passage: фрагмент"]
    assert fast_vecs == [[0.0, 1.0]]


def test_hf_downloader_download_files_multifile_onnx_and_mmproj(tmp_path: Path) -> None:
    files_data = {
        "onnx/model_quantized.onnx": b"ONNX_GRAPH_BYTES",
        "onnx/model_quantized.onnx_data": b"ONNX_WEIGHTS_BYTES_PART1_PART2",
        "tokenizer.json": b'{"version":"1.0"}',
        "mmproj-F16.gguf": b"MMPROJ_GGUF_BYTES",
    }
    sha_map = {k: hashlib.sha256(v).hexdigest() for k, v in files_data.items()}

    onnx_target = tmp_path / "onnx_model"
    part_dir = onnx_target / "onnx"
    part_dir.mkdir(parents=True)
    partial = b"ONNX_WEIGHTS_"
    (part_dir / "model_quantized.onnx_data.part").write_bytes(partial)

    seen_ranges: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/models/" in url:
            return httpx.Response(
                200,
                json=[
                    {"type": "file", "path": k, "lfs": {"size": len(v), "oid": sha_map[k]}}
                    for k, v in files_data.items()
                ],
            )
        for rel, content in files_data.items():
            if url.endswith(f"/{rel}"):
                rng = request.headers.get("Range")
                seen_ranges.append(rng)
                if rng == f"bytes={len(partial)}-":
                    return httpx.Response(206, content=content[len(partial) :])
                return httpx.Response(200, content=content)
        return httpx.Response(404)

    dl = hf_downloader.HuggingFaceModelDownloader(
        dl_cfg=dl_config.HFDownloaderConfig(chunk_size_bytes=5),
        http_transport=httpx.MockTransport(handler),
    )
    progress: list[models.DownloadProgress] = []
    downloaded = dl.download_files(
        repo_id="onnx-community/embeddinggemma-2-ONNX",
        filenames=[
            "onnx/model_quantized.onnx",
            "onnx/model_quantized.onnx_data",
            "tokenizer.json",
        ],
        target_dir=onnx_target,
        on_progress=progress.append,
        cancel=models.CancelToken(),
    )

    assert len(downloaded) == 3
    assert (onnx_target / "onnx/model_quantized.onnx").read_bytes() == files_data[
        "onnx/model_quantized.onnx"
    ]
    assert (onnx_target / "onnx/model_quantized.onnx_data").read_bytes() == files_data[
        "onnx/model_quantized.onnx_data"
    ]
    assert (onnx_target / "tokenizer.json").read_bytes() == files_data["tokenizer.json"]
    assert f"bytes={len(partial)}-" in seen_ranges
    assert progress[-1].percent == 100.0
    assert progress[-1].total_shards == 3

    mmproj_dir = tmp_path / "llm"
    mmproj_paths = dl.download_files(
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filenames=["mmproj-F16.gguf"],
        target_dir=mmproj_dir,
        preserve_subdirs=False,
    )
    assert mmproj_paths == [mmproj_dir / "mmproj-F16.gguf"]
    assert mmproj_paths[0].read_bytes() == files_data["mmproj-F16.gguf"]

    with pytest.raises(ValueError, match="Небезопасный"):
        dl.download_files("owner/repo", ["../escape.bin"], tmp_path)

    cancelled = models.CancelToken()
    cancelled.cancel()
    with pytest.raises(models.OperationCancelledError):
        dl.download_files("owner/repo", ["tokenizer.json"], tmp_path, cancel=cancelled)
