"""Cyrillic RapidOCR provider (PP-OCRv6/v5 ONNX) and Windows spawn worker entrypoints."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf
from huggingface_hub import hf_hub_download
from rapidocr import RapidOCR

from aisearch.adapters import config
from aisearch.domain import models


class RapidOCRCyrillicProvider:
    """Implements OCRProvider using RapidOCR with downloaded Cyrillic ONNX weights."""

    def __init__(
        self,
        ocr_cfg: config.OCRConfig = config.DEFAULT_ADAPTERS_CONFIG.ocr,
    ) -> None:
        self._cfg = ocr_cfg
        self._engine: Any | None = None

    def version(self) -> str:
        """Return stable OCR version key for canonical text caching."""
        return self._cfg.ocr_version

    def recognize(self, image_bytes: bytes) -> models.OCRPageResult:
        """Run OCR on PNG/JPEG image bytes and return extracted text with mean confidence."""
        engine = self._ensure_engine()
        started = time.perf_counter()
        raw_result = engine(image_bytes)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        texts, scores = self._extract_texts_and_scores(raw_result)
        filtered_texts: list[str] = []
        filtered_scores: list[float] = []
        for idx, text in enumerate(texts):
            cleaned = text.strip()
            if not cleaned:
                continue
            score = scores[idx] if idx < len(scores) else None
            if score is not None and score < self._cfg.min_confidence:
                continue
            filtered_texts.append(cleaned)
            if score is not None:
                filtered_scores.append(score)

        mean_conf = (
            sum(filtered_scores) / len(filtered_scores)
            if filtered_scores
            else None
        )
        return models.OCRPageResult(
            text="\n".join(filtered_texts),
            confidence=mean_conf,
            lines_count=len(filtered_texts),
            duration_ms=round(elapsed_ms, 2),
        )

    def _ensure_engine(self) -> Any:
        """Lazily initialize RapidOCR and apply the Cyrillic aspect-ratio resize patch."""
        if self._engine is not None:
            return self._engine

        rec_path = self._resolve_rec_model_path()
        params: dict[str, Any] = {
            "Rec.model_path": str(rec_path),
            "Rec.rec_img_shape": list(self._cfg.rec_img_shape),
        }
        if self._cfg.det_model_path is not None:
            params["Det.model_path"] = str(self._cfg.det_model_path)
        if self._cfg.rec_char_dict_path is not None:
            params["Rec.rec_keys_path"] = str(self._cfg.rec_char_dict_path)

        engine = RapidOCR(params=params)
        self._apply_cyrillic_resize_patch(engine)
        self._engine = engine
        return engine

    def _resolve_rec_model_path(self) -> Path:
        """Locate Cyrillic recognition ONNX weights or download them from Hugging Face."""
        if self._cfg.rec_model_path is not None and self._cfg.rec_model_path.is_file():
            return self._cfg.rec_model_path

        target_dir = Path(self._cfg.models_dir)
        target_path = target_dir / self._cfg.rec_filename
        if target_path.is_file():
            return target_path

        if not self._cfg.auto_download_if_missing:
            raise FileNotFoundError(
                f"Cyrillic OCR model not found at {target_path} and auto-download is disabled."
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=self._cfg.repo_id,
                filename=self._cfg.rec_filename,
                local_dir=str(target_dir),
            )
        )
        config_target = target_dir / self._cfg.config_filename
        if self._cfg.config_filename and not config_target.exists():
            with contextlib.suppress(Exception):
                hf_hub_download(
                    repo_id=self._cfg.repo_id,
                    filename=self._cfg.config_filename,
                    local_dir=str(target_dir),
                )
        return downloaded

    def _apply_cyrillic_resize_patch(self, engine: Any) -> None:
        """Ensure lazy text_rec is loaded and wide Cyrillic aspect ratio patch is applied."""
        if getattr(engine, "text_rec", None) is None and hasattr(engine, "_load_rec_model"):
            engine._load_rec_model()

        text_rec = getattr(engine, "text_rec", None)
        if text_rec is None or not hasattr(text_rec, "resize_norm_img"):
            return

        orig_resize = text_rec.resize_norm_img
        min_ratio = self._cfg.rec_resize_min_ratio
        scale = self._cfg.rec_resize_scale
        text_rec.rec_image_shape = list(self._cfg.rec_resize_base_shape)
        text_rec.resize_norm_img = (
            lambda img, ratio: orig_resize(img, max(min_ratio, scale * ratio))
        )

    @staticmethod
    def _extract_texts_and_scores(raw_result: Any) -> tuple[list[str], list[float]]:
        """Normalize RapidOCR v2/v3 output objects and legacy tuple outputs."""
        if raw_result is None:
            return [], []

        txts_attr = getattr(raw_result, "txts", None)
        if txts_attr is not None:
            texts = [str(item) for item in txts_attr]
            scores_attr = getattr(raw_result, "scores", None) or ()
            scores = [float(val) for val in scores_attr]
            return texts, scores

        if isinstance(raw_result, tuple) and raw_result:
            items: Sequence[Any] = raw_result[0] or ()
            texts = []
            scores = []
            for entry in items:
                if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                    texts.append(str(entry[1]))
                    scores.append(float(entry[2]))
            return texts, scores

        return [], []


_WORKER_OCR_CACHE: dict[tuple[Any, ...], RapidOCRCyrillicProvider] = {}


def _get_worker_ocr_provider(ocr_cfg: config.OCRConfig) -> RapidOCRCyrillicProvider:
    """Reuse one RapidOCR ONNX session per spawned worker process."""
    key = (
        str(ocr_cfg.models_dir),
        ocr_cfg.rec_filename,
        str(ocr_cfg.det_model_path),
        str(ocr_cfg.rec_model_path),
        str(ocr_cfg.rec_char_dict_path),
        ocr_cfg.rec_img_shape,
        ocr_cfg.min_confidence,
    )
    provider = _WORKER_OCR_CACHE.get(key)
    if provider is None:
        provider = RapidOCRCyrillicProvider(ocr_cfg=ocr_cfg)
        _WORKER_OCR_CACHE[key] = provider
    return provider


def run_pdf_pages_ocr_worker(
    file_path_str: str,
    page_numbers: list[int],
    ocr_cfg: config.OCRConfig,
) -> list[tuple[int, models.OCRPageResult]]:
    """Picklable Windows spawn worker entrypoint for OCR of selected 1-based PDF pages."""
    provider = _get_worker_ocr_provider(ocr_cfg)
    results: list[tuple[int, models.OCRPageResult]] = []
    doc: Any = pymupdf.open(file_path_str)  # type: ignore[no-untyped-call]
    try:
        total_pages = len(doc)
        for page_num in page_numbers:
            if page_num < 1 or page_num > total_pages:
                continue
            page = doc.load_page(page_num - 1)
            pixmap = page.get_pixmap(dpi=ocr_cfg.render_dpi)
            png_bytes = pixmap.tobytes("png")
            ocr_result = provider.recognize(png_bytes)
            results.append((page_num, ocr_result))
    finally:
        doc.close()
    return results


def run_image_ocr_worker(
    file_path_str: str,
    ocr_cfg: config.OCRConfig,
) -> models.OCRPageResult:
    """Picklable Windows spawn worker entrypoint for OCR of a standalone image file."""
    provider = _get_worker_ocr_provider(ocr_cfg)
    image_bytes = Path(file_path_str).read_bytes()
    return provider.recognize(image_bytes)
