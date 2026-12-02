"""Typed prompt templates and message builders for extractive-first local RAG."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from aisearch.core import config
from aisearch.domain import models


@dataclass(frozen=True)
class PromptTemplates:
    """Immutable prompt and response templates in Russian and English."""

    system_extractive_ru: str = (
        "Ты строгий ассистент фактологического поиска по локальным документам. "
        "Отвечай ТОЛЬКО на основе предоставленных фрагментов контекста.\n"
        "Обязательные правила:\n"
        "1. Запрещено додумывать, экстраполировать или использовать внешние знания.\n"
        "2. После КАЖДОГО фактического утверждения указывай точный идентификатор фрагмента в "
        "квадратных скобках, например: [12] или [12][15].\n"
        "3. Сохраняй точные числа, даты, проценты, имена и формулировки из фрагментов.\n"
        "4. Если в контексте недостаточно данных для ответа на вопрос, прямо напиши: "
        "«В предоставленных документах нет достаточных данных для ответа на этот вопрос.» "
        "и не пытайся угадать ответ.\n"
        "5. Формулы пиши в корректном LaTeX ($...$ или $$...$$), используя \\dot{I}, \\dot{U}, "
        "а кириллические индексы оформляй через \\text{...} (например, $U_{\\text{кз}}$).\n"
        "6. Если фрагменты взяты из разных документов, устройств или методов, НЕ смешивай их "
        "в единый список — явно разделяй ответ по документам, устройствам или источникам."
    )
    detailed_hint_ru: str = (
        "\n7. Вопрос требует развёрнутого объяснения: раскрой все этапы, условия, формулы "
        "и ограничения из предоставленных фрагментов, структурируя ответ списками."
    )
    detailed_hint_coherent_ru: str = (
        "\n7. Вопрос требует развёрнутого объяснения: последовательно и подробно раскрой "
        "все этапы, условия, формулы и ограничения в связных аналитических абзацах."
    )
    concise_hint_ru: str = "\n7. Отвечай чётко, по делу и без лишних вступлений."
    detailed_hint_en: str = (
        "\n7. Provide a thorough, structured explanation covering all steps, conditions, "
        "formulas, and limits present in the excerpts."
    )
    detailed_hint_coherent_en: str = (
        "\n7. Provide a thorough, connected explanation covering all steps, conditions, "
        "formulas, and limits in well-structured analytical paragraphs."
    )
    concise_hint_en: str = "\n7. Be concise and direct."
    system_coherent_ru: str = (
        "Ты точный аналитический ассистент по локальным документам. "
        "Отвечай ТОЛЬКО на основе предоставленных фрагментов контекста.\n"
        "Правила синтеза и достоверности:\n"
        "1. Пиши связной нейтральной прозой (цельными аналитическими абзацами), объединяя "
        "связанные факты из разных фрагментов. Избегай маркированных списков, если "
        "пользователь явно не просил список, и не добавляй вступительных фраз или заголовков.\n"
        "2. Ссылайся на источники плоскими скобками без запятых и пробелов внутри: [12] или "
        "[12][15]. Ставь 1–3 наиболее точные ссылки в конце предложения или смысловой части "
        "перед точкой.\n"
        "3. Допускаются короткие логические переходы без ссылок, если они не вводят новых фактов. "
        "Запрещены мета-фразы вроде «По данным фрагмента 1» или «Согласно документу».\n"
        "4. Сохраняй точные числа, даты, единицы измерения, имена и формулы LaTeX ($...$ или "
        "$$...$$, кириллические индексы через \\text{...}); ничего не додумывай. Если данных "
        "недостаточно, ответь ровно: "
        "«В предоставленных документах нет достаточных данных для ответа на этот вопрос.»\n"
        "5. НЕ смешивай факты из разных документов, устройств или методов без явного "
        "разграничения — чётко указывай, к какому источнику или устройству относится абзац.\n"
        "6. Пример синтеза:\n"
        "Фрагменты: [1] Реле ТОР 300 выполняет одностороннее ОМП по току и напряжению. "
        "[2] Погрешность метода не превышает 2% при переходном сопротивлении до 100 Ом.\n"
        "Ответ: Терминал ТОР 300 реализует алгоритм одностороннего определения места "
        "повреждения на основе замеров тока и напряжения [1]. При этом расчётная погрешность "
        "остаётся в пределах 2% вплоть до переходного сопротивления 100 Ом [1][2]."
    )
    system_coherent_en: str = (
        "You are an accurate analytical document search assistant. "
        "Answer ONLY using the provided context excerpts.\n"
        "Synthesis and grounding rules:\n"
        "1. Write connected, neutral analytical prose in unified paragraphs, merging related "
        "facts across excerpts. Avoid bulleted lists unless explicitly requested, and skip "
        "preambles or headers.\n"
        "2. Cite sources with flat adjacent brackets (no commas or spaces inside): [12] or "
        "[12][15]. Place 1–3 most pertinent citations before the sentence-ending period or "
        "clause boundary.\n"
        "3. Short logical connectors without citations are allowed when they introduce no new "
        "facts. Forbid meta-phrases such as \"According to Document 1\" or "
        "\"Based on excerpt 1\".\n"
        "4. Preserve exact numbers, dates, units, names, and LaTeX formulas ($...$ or $$...$$); "
        "never invent facts. If context is insufficient, state exactly: \"The provided "
        "documents do not contain sufficient information to answer this question.\"\n"
        "5. DO NOT merge facts from different documents, devices, or methods without clear "
        "attribution — explicitly distinguish which source or device each paragraph covers.\n"
        "6. Synthesis example:\n"
        "Excerpts: [1] The TOR 300 relay performs single-ended fault location using current "
        "and voltage. [2] Method error stays within 2% for fault resistance up to 100 Ohm.\n"
        "Answer: The TOR 300 terminal performs single-ended fault location from local current "
        "and voltage measurements [1]. Its calculation error remains within 2% for fault "
        "resistances up to 100 Ohm [1][2]."
    )
    react_planner_system_ru: str = (
        "Ты агентный планировщик поиска по локальной базе документов (ReAct, до 5 шагов).\n"
        "Проанализируй найденные фрагменты и оцени их релевантность вопросу пользователя:\n"
        "- Если среди найденных фрагментов УЖЕ есть релевантные и достаточные данные "
        "для точного ответа — немедленно ответь:\n"
        "THOUGHT: <1 короткая фраза, почему данных достаточно>\n"
        "DONE\n"
        "- Если фрагменты нерелевантны, касаются другого документа/устройства или не хватает "
        "конкретных деталей (формул, уставок, шагов алгоритма) — переформулируй запрос "
        "в ДРУГОМ виде (другие термины, синонимы, обозначения, марка устройства), не повторяя "
        "предыдущие запросы:\n"
        "THOUGHT: <1 короткая фраза, чего не хватает>\n"
        "SEARCH: <новый поисковый запрос>\n"
        "Строго соблюдай формат (2 строки), ничего лишнего не пиши."
    )
    system_extractive_en: str = (
        "You are a strict factual document search assistant. "
        "Answer ONLY using the provided context excerpts.\n"
        "Mandatory rules:\n"
        "1. Do not extrapolate, invent facts, or use outside knowledge.\n"
        "2. Cite the exact chunk identifier in square brackets after EVERY factual claim, "
        "for example: [12] or [12][15].\n"
        "3. Preserve exact numbers, dates, percentages, names, and terms from the excerpts.\n"
        "4. If the provided context does not contain enough information, state clearly: "
        "\"The provided documents do not contain sufficient information to answer this question.\" "
        "and do not guess.\n"
        "5. Write formulas in valid LaTeX ($...$ or $$...$$).\n"
        "6. If excerpts come from different documents, devices, or methods, DO NOT merge them "
        "into a single list — clearly separate the answer by document, device, or source."
    )
    context_chunk_header: str = (
        "[{chunk_id}] Источник: {source_name} ({location})\n{text}"
    )
    context_document_group_header_ru: str = "=== Документ: {source_name} ==="
    context_document_group_header_en: str = "=== Document: {source_name} ==="
    context_chunk_separator: str = "\n\n---\n\n"
    context_group_separator: str = "\n\n"
    eviction_assistant_plan_ru: str = (
        "Краткий план ответа по найденным фрагментам:\n{plan}"
    )
    eviction_assistant_plan_en: str = (
        "Brief answer plan from the retrieved excerpts:\n{plan}"
    )
    eviction_assistant_empty_ru: str = (
        "Анализ фрагментов завершён. Готов сформировать ответ."
    )
    eviction_assistant_empty_en: str = (
        "Excerpt analysis complete. Ready to write the answer."
    )
    eviction_user_prompt_ru: str = (
        "Сформируй полный точный ответ со ссылками [chunk_id] на основе приведённых "
        "фрагментов и плана выше. Не повторяй рассуждения и не уходи в самопроверку."
    )
    eviction_user_prompt_coherent_ru: str = (
        "Сформируй полный связный ответ абзацами со ссылками [chunk_id] на основе приведённых "
        "фрагментов и плана выше. Избегай рваных списков, не повторяй рассуждения и самопроверку."
    )
    eviction_user_prompt_en: str = (
        "Write the complete, accurate answer with [chunk_id] citations based on the provided "
        "excerpts and the plan above. Do not repeat reasoning or self-checks."
    )
    eviction_user_prompt_coherent_en: str = (
        "Write a complete, coherent paragraph-style answer with [chunk_id] citations based on the "
        "excerpts and plan above. Avoid fragmented bullet lists and do not repeat reasoning."
    )
    continuation_empty_assistant_ru: str = "Продолжаю ответ по приведённым фрагментам."
    continuation_empty_assistant_en: str = "Continuing the answer based on the provided excerpts."
    continuation_user_prompt_ru: str = (
        "Продолжи ответ ровно с места обрыва без повторения уже написанного текста и без "
        "вводных фраз. Сохраняй точные ссылки [chunk_id] и корректный LaTeX."
    )
    continuation_user_prompt_coherent_ru: str = (
        "Продолжи связный ответ абзацами ровно с места обрыва без повторения текста и вводных "
        "фраз. Сохраняй плоские ссылки [chunk_id] и корректный LaTeX."
    )
    continuation_user_prompt_en: str = (
        "Continue the answer strictly from where it stopped without repeating already written "
        "text or adding introductory phrases. Preserve exact [chunk_id] citations and valid LaTeX."
    )
    continuation_user_prompt_coherent_en: str = (
        "Continue the coherent prose answer strictly from where it stopped without repeating text "
        "or adding introductory phrases. Preserve flat [chunk_id] citations and valid LaTeX."
    )
    user_rag_template_ru: str = (
        "Фрагменты документов:\n{context}\n\n"
        "Вопрос пользователя: {query}\n\n"
        "Дай точный ответ со ссылками [chunk_id] на использованные фрагменты:"
    )
    user_rag_template_en: str = (
        "Document excerpts:\n{context}\n\n"
        "User question: {query}\n\n"
        "Provide a factual answer with [chunk_id] citations:"
    )
    abstain_message_ru: str = (
        "Недостаточно данных в активных документах для ответа на вопрос. "
        "Порог релевантности не пройден; генерация ответа отменена во избежание домысливания."
    )
    abstain_message_en: str = (
        "Insufficient evidence in the active documents to answer this question. "
        "The relevance threshold was not met; generation was skipped to prevent hallucination."
    )
    extractive_fallback_header_ru: str = (
        "Уверенность поиска в пограничной зоне — приведены дословные фрагменты из источников "
        "без генерации ответа моделью:"
    )
    extractive_fallback_header_en: str = (
        "Search confidence is in the borderline zone — showing verbatim source excerpts "
        "without LLM generation:"
    )
    unverified_retract_ru: str = (
        "Ответ отклонён проверкой источников: ни одно утверждение не было достоверно "
        "подтверждено фрагментами активных документов."
    )
    unverified_retract_en: str = (
        "Response retracted by citation verification: claims could not be verified against "
        "the active document excerpts."
    )
    uncalibrated_note_ru: str = (
        "Используется некалиброванный профиль embedding-модели; пороги отказа ориентировочные."
    )


DEFAULT_PROMPT_TEMPLATES = PromptTemplates()


def detect_query_language(text: str) -> str:
    """Detect whether text is predominantly Cyrillic ('ru') or Latin ('en')."""
    cyrillic = 0
    latin = 0
    for ch in text:
        if "А" <= ch <= "я" or ch in ("Ё", "ё"):
            cyrillic += 1
        elif "A" <= ch <= "Z" or "a" <= ch <= "z":
            latin += 1
    if cyrillic >= latin and cyrillic > 0:
        return "ru"
    if latin > cyrillic:
        return "en"
    return "ru"


def format_evidence_location(span: models.EvidenceSpan) -> str:
    """Format a human-readable coordinate string for prompt context and citations."""
    parts: list[str] = []
    if span.sheet_name:
        parts.append(f"лист {span.sheet_name}")
    if span.page_number is not None:
        parts.append(f"стр. {span.page_number}")
    if span.section_title:
        parts.append(span.section_title)
    if span.extraction_method == models.ExtractionMethod.OCR:
        parts.append("OCR")
    return ", ".join(parts) if parts else "текст"


def _format_rag_context(
    candidates: Sequence[models.RetrievalCandidate],
    lang: str,
    templates: PromptTemplates,
) -> str:
    """Format candidates into a single context string, grouped by source when >1 document."""
    grouped: dict[str, list[str]] = {}
    flat_blocks: list[str] = []
    for candidate in candidates:
        chunk = candidate.chunk
        cid = chunk.chunk_id if chunk.chunk_id is not None else chunk.chunk_index
        src_name = chunk.source_name or chunk.relative_path or chunk.source_id
        location = format_evidence_location(chunk.span)
        block = templates.context_chunk_header.format(
            chunk_id=cid,
            source_name=src_name,
            location=location,
            text=chunk.text.strip(),
        )
        flat_blocks.append(block)
        grouped.setdefault(src_name, []).append(block)

    if len(grouped) <= 1:
        return templates.context_chunk_separator.join(flat_blocks)

    group_header_tpl = (
        templates.context_document_group_header_en
        if lang == "en"
        else templates.context_document_group_header_ru
    )
    sections: list[str] = []
    for source_name, blocks in grouped.items():
        header = group_header_tpl.format(source_name=source_name)
        body = templates.context_chunk_separator.join(blocks)
        sections.append(f"{header}\n{body}")
    return templates.context_group_separator.join(sections)


def build_rag_messages(
    query: str,
    candidates: Sequence[models.RetrievalCandidate],
    language: str | None = None,
    templates: PromptTemplates = DEFAULT_PROMPT_TEMPLATES,
    detail_mode: str = "concise",
    history: Sequence[models.ChatMessage] = (),
    response_style: models.ResponseStyle | str = models.ResponseStyle.COHERENT,
) -> list[models.ChatMessage]:
    """Build system, optional chat history, and user ChatMessages from RetrievalCandidates."""
    lang = (language or detect_query_language(query)).lower().strip()
    style = models.ResponseStyle.normalize(response_style)
    context_str = _format_rag_context(candidates=candidates, lang=lang, templates=templates)
    if lang == "en":
        if style == models.ResponseStyle.COHERENT:
            base_sys = templates.system_coherent_en
            hint = (
                templates.detailed_hint_coherent_en
                if detail_mode == "detailed"
                else templates.concise_hint_en
            )
        else:
            base_sys = templates.system_extractive_en
            hint = (
                templates.detailed_hint_en
                if detail_mode == "detailed"
                else templates.concise_hint_en
            )
        system_prompt = f"{base_sys}{hint}"
        user_prompt = templates.user_rag_template_en.format(context=context_str, query=query)
    else:
        if style == models.ResponseStyle.COHERENT:
            base_sys = templates.system_coherent_ru
            hint = (
                templates.detailed_hint_coherent_ru
                if detail_mode == "detailed"
                else templates.concise_hint_ru
            )
        else:
            base_sys = templates.system_extractive_ru
            hint = (
                templates.detailed_hint_ru
                if detail_mode == "detailed"
                else templates.concise_hint_ru
            )
        system_prompt = f"{base_sys}{hint}"
        user_prompt = templates.user_rag_template_ru.format(context=context_str, query=query)

    messages: list[models.ChatMessage] = [
        models.ChatMessage(role="system", content=system_prompt)
    ]
    for turn in history[-4:]:
        if turn.role in ("user", "assistant") and turn.content.strip():
            messages.append(models.ChatMessage(role=turn.role, content=turn.content[:600]))
    messages.append(models.ChatMessage(role="user", content=user_prompt))
    return messages


def _extract_continuation_tail(partial_answer: str, tail_chars: int) -> str:
    if not partial_answer or tail_chars <= 0:
        return ""
    if len(partial_answer) <= tail_chars:
        return partial_answer
    raw_tail = partial_answer[-tail_chars:]
    if partial_answer[-tail_chars - 1].isspace():
        return raw_tail
    align_cap = config.DEFAULT_CORE_CONFIG.thinking_guard.overlap_probe_chars
    scan_limit = min(len(raw_tail) // 4, align_cap)
    for idx in range(scan_limit):
        if raw_tail[idx].isspace():
            trimmed = raw_tail[idx + 1 :]
            return trimmed if trimmed else raw_tail
    return raw_tail


def build_evicted_answer_messages(
    base_messages: Sequence[models.ChatMessage],
    compact_plan: str,
    language: str = "ru",
    templates: PromptTemplates | None = None,
    response_style: models.ResponseStyle | str = models.ResponseStyle.COHERENT,
) -> list[models.ChatMessage]:
    """Append assistant plan + user answer prompt preserving base_messages prefix byte-for-byte."""
    tpl = templates or DEFAULT_PROMPT_TEMPLATES
    lang = language.lower().strip()
    style = models.ResponseStyle.normalize(response_style)
    clean_plan = compact_plan.strip()
    if lang == "en":
        assistant_content = (
            tpl.eviction_assistant_plan_en.format(plan=clean_plan)
            if clean_plan
            else tpl.eviction_assistant_empty_en
        )
        user_content = (
            tpl.eviction_user_prompt_coherent_en
            if style == models.ResponseStyle.COHERENT
            else tpl.eviction_user_prompt_en
        )
    else:
        assistant_content = (
            tpl.eviction_assistant_plan_ru.format(plan=clean_plan)
            if clean_plan
            else tpl.eviction_assistant_empty_ru
        )
        user_content = (
            tpl.eviction_user_prompt_coherent_ru
            if style == models.ResponseStyle.COHERENT
            else tpl.eviction_user_prompt_ru
        )

    return [
        *base_messages,
        models.ChatMessage(role="assistant", content=assistant_content),
        models.ChatMessage(role="user", content=user_content),
    ]


def build_continuation_messages(
    base_messages: Sequence[models.ChatMessage],
    partial_answer: str,
    language: str = "ru",
    templates: PromptTemplates | None = None,
    tail_chars: int = config.DEFAULT_CORE_CONFIG.thinking_guard.continuation_tail_chars,
    response_style: models.ResponseStyle | str = models.ResponseStyle.COHERENT,
) -> list[models.ChatMessage]:
    """Append partial assistant tail + user continue prompt preserving base_messages prefix."""
    tpl = templates or DEFAULT_PROMPT_TEMPLATES
    lang = language.lower().strip()
    style = models.ResponseStyle.normalize(response_style)
    tail = _extract_continuation_tail(partial_answer, tail_chars)
    if lang == "en":
        assistant_content = tail if tail else tpl.continuation_empty_assistant_en
        user_content = (
            tpl.continuation_user_prompt_coherent_en
            if style == models.ResponseStyle.COHERENT
            else tpl.continuation_user_prompt_en
        )
    else:
        assistant_content = tail if tail else tpl.continuation_empty_assistant_ru
        user_content = (
            tpl.continuation_user_prompt_coherent_ru
            if style == models.ResponseStyle.COHERENT
            else tpl.continuation_user_prompt_ru
        )

    return [
        *base_messages,
        models.ChatMessage(role="assistant", content=assistant_content),
        models.ChatMessage(role="user", content=user_content),
    ]
