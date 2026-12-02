"""Isolated unit tests for ONNX embedders: batch config, preferred_batch_size, bucketing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from aisearch.adapters.embeddings import config as emb_config
from aisearch.adapters.embeddings import fastembed_onnx, onnx_multimodal_gemma
from aisearch.domain import models
from aisearch.ports import interfaces


class _MarkerTokenizer:
    """Whitespace tokenizer mapping each token to a deterministic distinct ID."""

    def __init__(self, cfg: emb_config.OnnxMultimodalGemmaConfig) -> None:
        self._cfg = cfg

    def encode(self, text: str) -> SimpleNamespace:
        tokens = text.replace(self._cfg.boi_token, f" {self._cfg.boi_token} ")
        tokens = tokens.replace(self._cfg.image_token, f" {self._cfg.image_token} ")
        tokens = tokens.replace(self._cfg.eoi_token, f" {self._cfg.eoi_token} ")
        ids: list[int] = [2]
        for part in tokens.split():
            if part == self._cfg.boi_token:
                ids.append(self._cfg.boi_token_id)
            elif part == self._cfg.image_token:
                ids.append(self._cfg.image_token_id)
            elif part == self._cfg.eoi_token:
                ids.append(self._cfg.eoi_token_id)
            else:
                acc = sum((idx + 1) * ord(ch) for idx, ch in enumerate(part))
                ids.append(1000 + (acc % 50000))
        ids.append(1)
        return SimpleNamespace(ids=ids)


class _StubVisionSession:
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


class _OrderSensitiveTextSession:
    """Fake ONNX text session encoding per-row non-pad token checksum + vision flag."""

    def __init__(
        self,
        dim: int = 16,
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
        attention_mask = feed["attention_mask"]
        batch_size, seq_len = input_ids.shape
        total_img_tokens = int(np.sum(input_ids == self.cfg.image_token_id))
        assert total_img_tokens == feed["image_features"].shape[0]

        last_hidden = np.zeros((batch_size, seq_len, self.dim), dtype=np.float32)
        sent = np.zeros((batch_size, self.dim), dtype=np.float32)
        ignored_tokens = {
            2,
            1,
            self.cfg.boi_token_id,
            self.cfg.image_token_id,
            self.cfg.eoi_token_id,
        }
        for row_idx in range(batch_size):
            valid_ids = [
                int(tok)
                for tok, mask in zip(input_ids[row_idx], attention_mask[row_idx], strict=True)
                if int(mask) == 1 and int(tok) not in ignored_tokens
            ]
            has_img = bool(np.any(input_ids[row_idx] == self.cfg.image_token_id))
            signature = float(sum((pos + 1) * tok for pos, tok in enumerate(valid_ids)))
            sent[row_idx, 0] = 100.0 + (signature % 997.0)
            sent[row_idx, 1] = 200.0 if has_img else 10.0
            sent[row_idx, 2] = float(len(valid_ids))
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


def test_embedding_configs_expose_expected_batch_defaults() -> None:
    emb_cfg = emb_config.EmbeddingsAdapterConfig()
    assert emb_cfg.default_batch_size == 16
    assert emb_cfg.max_batch_size_16gb == 16
    assert emb_cfg.fastembed_batch_size == 32

    gemma_cfg = emb_config.OnnxMultimodalGemmaConfig()
    assert gemma_cfg.default_batch_size == 8
    assert gemma_cfg.max_batch_size_16gb == 8
    assert gemma_cfg.multimodal_text_batch_size == 24


def test_fastembed_onnx_preferred_batch_size_and_upper_bound() -> None:
    recorded_batch_sizes: list[int] = []

    class _FakeTextEmbedding:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def embed(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
            recorded_batch_sizes.append(batch_size)
            return [[3.0, 4.0] for _ in texts]

    profile = models.EmbeddingProfile(
        model_id="BAAI/bge-m3",
        display_name="BGE M3",
        dimension=2,
        max_tokens=512,
    )
    provider = fastembed_onnx.FastEmbedOnnxProvider(
        profile,
        text_embedding_cls=_FakeTextEmbedding,
    )
    assert isinstance(provider, interfaces.EmbeddingProvider)
    assert provider.preferred_batch_size == 32

    provider.embed_documents(["один", "два"])
    provider.embed_documents(["три", "четыре"], batch_size=12)
    provider.embed_documents(["пять", "шесть"], batch_size=999)
    provider.embed_documents(["семь"], batch_size=0)
    assert recorded_batch_sizes == [32, 12, 32, 1]

    custom_cfg = emb_config.EmbeddingsAdapterConfig(fastembed_batch_size=48)
    custom_provider = fastembed_onnx.FastEmbedOnnxProvider(
        profile,
        emb_cfg=custom_cfg,
        text_embedding_cls=_FakeTextEmbedding,
    )
    assert custom_provider.preferred_batch_size == 48
    custom_provider.embed_documents(["восемь"], batch_size=100)
    assert recorded_batch_sizes[-1] == 48

    clamped_provider = fastembed_onnx.FastEmbedOnnxProvider(
        profile,
        emb_cfg=emb_config.EmbeddingsAdapterConfig(fastembed_batch_size=0),
        text_embedding_cls=_FakeTextEmbedding,
    )
    assert clamped_provider.preferred_batch_size == 1


def test_onnx_gemma_preferred_batch_size_and_text_batch_limit(tmp_path: Path) -> None:
    model_dir = _seed_onnx_dir(tmp_path / "gemma_text_batch", include_vision=False)
    cfg = replace(emb_config.DEFAULT_ONNX_GEMMA_CONFIG, embedding_dim=16)
    text_sess = _OrderSensitiveTextSession(dim=16, cfg=cfg)
    profile = emb_config.build_onnx_multimodal_gemma_profile(model_dir, cfg=cfg)

    embedder = onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(
        embedding_profile=profile,
        gemma_cfg=cfg,
        session_factory=lambda _p, _t: text_sess,
        tokenizer_loader=lambda _p: _MarkerTokenizer(cfg),
    )
    assert isinstance(embedder, interfaces.EmbeddingProvider)
    assert embedder.preferred_batch_size == 24
    assert embedder.embed_documents([]) == []

    texts = [f"текст номер {idx}" for idx in range(30)]
    vecs = embedder.embed_documents(texts)
    assert len(vecs) == 30
    batch_counts = [call["input_ids"].shape[0] for call in text_sess.calls]
    assert batch_counts == [24, 6]

    custom_cfg = replace(cfg, multimodal_text_batch_size=12)
    custom_embedder = onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(
        embedding_profile=profile,
        gemma_cfg=custom_cfg,
        session_factory=lambda _p, _t: text_sess,
        tokenizer_loader=lambda _p: _MarkerTokenizer(custom_cfg),
    )
    assert custom_embedder.preferred_batch_size == 12


def test_onnx_gemma_length_bucketing_groups_lengths_and_restores_order(tmp_path: Path) -> None:
    model_dir = _seed_onnx_dir(tmp_path / "gemma_bucket", include_vision=False)
    cfg = replace(emb_config.DEFAULT_ONNX_GEMMA_CONFIG, embedding_dim=16)
    text_sess = _OrderSensitiveTextSession(dim=16, cfg=cfg)
    profile = emb_config.build_onnx_multimodal_gemma_profile(model_dir, cfg=cfg)

    embedder = onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(
        embedding_profile=profile,
        gemma_cfg=cfg,
        session_factory=lambda _p, _t: text_sess,
        tokenizer_loader=lambda _p: _MarkerTokenizer(cfg),
    )

    texts = [
        "очень длинный фрагмент номер один про сложные технические регламенты и нормы",
        "кот",
        "средний абзац документа про налоги",
        "второй очень длинный фрагмент текста с множеством слов для проверки порядка",
        "дом лес",
        "промежуточный текст средней длины",
    ]
    baseline = [embedder.embed_documents([t])[0] for t in texts]

    text_sess.calls.clear()
    bucketed = embedder.embed_documents(texts, batch_size=2)

    assert len(bucketed) == len(texts)
    seq_lens = [call["input_ids"].shape[1] for call in text_sess.calls]
    assert len(seq_lens) == 3
    assert seq_lens[0] <= seq_lens[1] <= seq_lens[2]
    assert seq_lens[0] < seq_lens[2]
    assert bucketed == baseline


def test_onnx_gemma_length_bucketing_safe_with_image_paths(tmp_path: Path) -> None:
    model_dir = _seed_onnx_dir(tmp_path / "gemma_mm_bucket", include_vision=True)
    img_path = tmp_path / "diagram.png"
    Image.new("RGB", (128, 128), color=(40, 90, 180)).save(img_path)

    cfg = replace(emb_config.DEFAULT_ONNX_GEMMA_CONFIG, embedding_dim=16)
    vision_sess = _StubVisionSession(proj_dim=cfg.vision_proj_dim)
    text_sess = _OrderSensitiveTextSession(dim=16, cfg=cfg)

    def _factory(path: Path, _threads: int) -> Any:
        if "vision_encoder" in path.name:
            return vision_sess
        return text_sess

    profile = emb_config.build_onnx_multimodal_gemma_profile(model_dir, cfg=cfg)
    embedder = onnx_multimodal_gemma.OnnxMultimodalGemmaEmbedder(
        embedding_profile=profile,
        gemma_cfg=cfg,
        session_factory=_factory,
        tokenizer_loader=lambda _p: _MarkerTokenizer(cfg),
    )

    items = [
        models.MultimodalEmbedInput(
            text="длинный текстовый блок без изображения с множеством уникальных слов",
            image_path=None,
        ),
        models.MultimodalEmbedInput(text="схема", image_path=str(img_path)),
        models.MultimodalEmbedInput(text="средний текстовый чанк", image_path=None),
        models.MultimodalEmbedInput(
            text="описание подробной схемы с картинкой <|image|> внутри текста",
            image_path=str(img_path),
        ),
        models.MultimodalEmbedInput(text="ок", image_path=None),
    ]
    baseline = [embedder.embed_multimodal([item])[0] for item in items]

    text_sess.calls.clear()
    vision_sess.calls.clear()
    bucketed = embedder.embed_multimodal(items, batch_size=2)

    assert len(bucketed) == len(items)
    assert bucketed == baseline
    assert len(vision_sess.calls) == 2

    # When images are present, batch_size above max_batch_size_16gb (8) is still capped at 8.
    many_items = items * 2  # 10 items, contains images
    text_sess.calls.clear()
    many_vecs = embedder.embed_multimodal(many_items, batch_size=24)
    assert len(many_vecs) == 10
    assert [call["input_ids"].shape[0] for call in text_sess.calls] == [8, 2]
