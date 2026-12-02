"""Typed configuration, thresholds, and regex patterns for VisualHarvester."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VisualHarvesterConfig:
    """Configuration for PDF/DOCX visual region extraction, anti-spam, and cropping."""

    min_area_fraction: float = 0.025
    max_area_fraction: float = 0.92
    max_aspect_ratio: float = 12.0
    min_aspect_ratio: float = 1.0 / 12.0
    min_region_pt: float = 24.0
    repeated_page_threshold: int = 3

    cluster_x_tolerance: float = 12.0
    cluster_y_tolerance: float = 12.0
    merge_gap_pt: float = 10.0
    crop_padding_pt: float = 6.0
    table_overlap_threshold: float = 0.5

    render_dpi: int = 150
    max_side_px: int = 1024
    default_crops_subdir: str = "crops"
    crop_filename_template: str = "{source_hash}_p{page}_f{idx}.png"
    source_hash_prefix_len: int = 12

    docx_min_image_width_px: int = 64
    docx_min_image_height_px: int = 64
    docx_media_hint: str = "media/"
    docx_image_mime_prefix: str = "image/"
    docx_context_chars: int = 260
    docx_blip_xpath: str = ".//*[local-name()='blip']"
    docx_imagedata_xpath: str = ".//*[local-name()='imagedata']"
    docx_rel_embed_attr: str = (
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    )
    docx_rel_id_attr: str = (
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    )

    caption_pattern: str = (
        r"(?i)(?:^|\s)"
        r"((?:Рисунок|Рис\.?|Figure|Fig\.?|Схема)\s+"
        r"(\d+(?:\.\d+)*)"
        r"(?:\s*[–—\-:\.]\s*[^\n]+)?)"
    )
    reference_pattern_template: str = (
        r"(?i)(?:рисунк[аеуо]?м?|рис\.?|figure|fig\.?|схем[аеуой]?)\s+"
        r"{fig_num}(?!\d|\.)"
    )
    table_caption_pattern: str = (
        r"(?i)^\s*(?:Таблица|Табл\.?|Table|Продолжение\s+таблицы)\b"
    )
    page_number_only_pattern: str = r"^\s*\d+\s*$"

    caption_search_below_pt: float = 85.0
    caption_search_above_pt: float = 40.0
    caption_x_slack_pt: float = 120.0
    table_header_search_above_pt: float = 45.0
    context_search_dist_pt: float = 90.0

    min_embedded_text_chars: int = 15
    max_ref_contexts: int = 3
    max_ref_context_chars: int = 400
    max_ocr_chars: int = 800

    passport_caption_template: str = "[Изображение: {caption}]"
    passport_default_caption_template: str = "Фигура {idx} (стр. {page})"
    passport_docx_default_caption_template: str = "Иллюстрация {idx} ({filename})"
    passport_context_label: str = "Контекст:"
    passport_ocr_label: str = "Текст на схеме:"


DEFAULT_VISUAL_HARVESTER_CONFIG = VisualHarvesterConfig()
