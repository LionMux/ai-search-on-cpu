# Consolidated Goldfish Review Report

*   **Target Design Document:** [local_cpu_rag_assistant.md](file:///c:/Users/Lev/Desktop/AI%20search%20on%20CPU/docs/designs/local_cpu_rag_assistant.md)
*   **Semantic Split:** `FeatureRange` (lines 1–259) | `DetailedRange` (lines 260–395)
*   **Review Execution:** All 5 EGM stages (`Zoom Out`, `Comprehension`, `Critic`, `Intermediate Zoom Out`, `Implementation Readiness`) executed via 10 fresh-context Goldfish subagent runs on `flash_lite`.
*   **Stage Reports:**
    *   [zoom_out_report.md](file:///C:/Users/Lev/.gemini/antigravity/brain/d5fd9171-1c90-4391-b6b4-02e51b102685/reviews/zoom_out_report.md)
    *   [comprehension_report.md](file:///C:/Users/Lev/.gemini/antigravity/brain/d5fd9171-1c90-4391-b6b4-02e51b102685/reviews/comprehension_report.md)
    *   [critic_report.md](file:///C:/Users/Lev/.gemini/antigravity/brain/d5fd9171-1c90-4391-b6b4-02e51b102685/reviews/critic_report.md)
    *   [intermediate_zoom_out_report.md](file:///C:/Users/Lev/.gemini/antigravity/brain/d5fd9171-1c90-4391-b6b4-02e51b102685/reviews/intermediate_zoom_out_report.md)
    *   [implementation_readiness_report.md](file:///C:/Users/Lev/.gemini/antigravity/brain/d5fd9171-1c90-4391-b6b4-02e51b102685/reviews/implementation_readiness_report.md)

---

## Consolidated Action Items (Deduplicated by Priority)

### 🔴 Blockers (Must resolve before implementation)

*   **B1. Загрузка `sqlite-vec` под Windows, DDL-схема и очистка старых векторных индексов**
    *   *Scope:* `Technical Plan` (lines 139–142), `Detailed Implementation Plan` (items 1, 22).
    *   *Action:* Зафиксировать явную загрузку расширения на Windows (`conn.enable_load_extension(True)` + `sqlite_vec.load(conn)`), привести SQL DDL для таблиц слоя 1 (`sources`, `canonical_blocks`, `chunks`, `chunks_fts`) и виртуальных таблиц слоя 2 (`USING vec0(...)`), а также добавить простую детерминированную очистку (удаление векторных записей/таблиц при удалении источника или смене модели по запросу пользователя + `VACUUM` без сложного фонового GC-демона).
*   **B2. Контракт процессов: путь к `llama-server.exe`, синхронный shutdown и Windows `spawn`-воркер OCR**
    *   *Scope:* `Technical Plan` (lines 127–130, 143–145), `Detailed Implementation Plan` (items 9, 16, 19).
    *   *Action:*
        1. Зафиксировать порядок поиска `llama-server.exe` (`data/bin/llama-server.exe`, `%LOCALAPPDATA%\AISearchCPU\bin\llama-server.exe`, `PATH`, явный путь в `config.py`).
        2. Определить простой протокол остановки `llama-server.exe` (по Stage 8 Zoom Out без сложной очереди с вытеснением): отмена активного `httpx`-запроса -> graceful shutdown -> `terminate()`/`kill()` по таймауту.
        3. Зафиксировать изоляцию тяжёлого OCR в одноразовом `ProcessPoolExecutor(max_workers=1)` (Windows `spawn`-совместимо: передача только `Path` и номеров страниц без объектов `fitz`, с таймаутом на страницу и корректным завершением по `CancelToken`).
*   **B3. Контракты `split-GGUF` загрузчика и REST-вызовов `llama-server.exe`**
    *   *Scope:* `Detailed Implementation Plan` (items 16, 17, 23).
    *   *Action:*
        1. Специфицировать обработку `split-GGUF` в `hf_downloader.py`: определение шардов по паттерну `*-00001-of-0000N.gguf` через дерево файлов HF API, скачивание всех частей в `.part` с суммарным прогрессом и передача первого шарда в `llama-server.exe` без склейки.
        2. Зафиксировать REST-контракт `llama_embedder.py` (`POST /v1/embeddings` с `{"input": ..., "encoding_format": "float"}` + запрет `FP16` GGUF) и передачу параметров подавления thinking-режима в `llama_server.py`.
*   **B4. Секция `Risks & Limits`, отказ при дефиците ОЗУ и реалистичный системный резерв**
    *   *Scope:* `FeatureRange` (CUJ 1–2, NFR, line 144), `Detailed Implementation Plan` (item 9).
    *   *Action:*
        1. Выделить явную секцию `## Risks & Limits` (с митигациями и failure paths для обрыва загрузки `.part`, отказа при острой нехватке ОЗУ и возобновления прерванного пакетного OCR).
        2. Скорректировать формулу `EffectiveRAMBudget`: учитывать реалистичный системный резерв Windows (`total_ram_mb - 4000` / проверка `available_ram_mb` с порогом блокировки запуска и понятным сообщением пользователю, если свободной памяти не хватает даже под базовый профиль).

---

### 🟡 Majors (Important fixes for clarity, accuracy & readiness)

*   **M1. Детерминированный алгоритм `CitationVerifier`**
    *   *Scope:* `Technical Plan` (lines 170–176), `Detailed Implementation Plan` (item 7).
    *   *Action:* Описать конкретную эвристику без повторного вызова LLM: разбиение ответа на утверждения/предложения, проверка вхождения всех `[chunk_id]` в `retrieved_context_ids`, извлечение чисел, дат и прописных сущностей регулярными правилами нормализации и проверка их наличия в цитируемом чанке (с порогом совпадения и явными критериями `VERIFIED` / `PARTIAL_MISMATCH` / `UNVERIFIED_RETRACT`).
*   **M2. Метаданные неполного покрытия в ответе RAG и дефолт префиксов для сторонних эмбеддеров**
    *   *Scope:* `Technical Plan` (lines 131–134, 153), `Detailed Implementation Plan` (items 11, 17, 18).
    *   *Action:*
        1. Пробрасывать счётчик покрытия (`indexed_count / total_enabled_count`) в ответ RAG (UI-дисклеймер и JSON-метаданные CLI), если индекс ещё не завершён.
        2. Явно зафиксировать fallback для пользовательских GGUF-эмбеддеров с HF без профиля префиксов: пустые префиксы `""` по умолчанию и пометка «некалиброванный профиль порога `Abstention Gate`».
*   **M3. Конфигурация путей кириллического `RapidOCR` и проверка `AVX2` для ONNX Runtime**
    *   *Scope:* `Detailed Implementation Plan` (items 14, 15, 19).
    *   *Action:* Зафиксировать хранение весов OCR в `data/models/ocr/` (автоскачивание/проверка при первом OCR-запуске), явную передачу `det_model_path`, `rec_model_path`, `rec_char_dict_path` в `RapidOCR(...)` и проверку поддержки `AVX2` в `win_hardware.py` как для `llama-server.exe`, так и для `onnxruntime`.
*   **M4. Калибровка формулировок (Style) и замена заглушки `Open Questions`**
    *   *Scope:* `FeatureRange` (lines 13, 24, 31, 35, 48–50, 195).
    *   *Action:* Заменить «гарантировать строгую фактологическую точность» на «снижать риск галлюцинаций за счёт калиброванного Abstention Gate, extractive-фолбэка и проверки цитат»; убрать разговорные/рекламные обороты («развязанная система», «компактная пара», «быстрый», «лёгкий Apple HIG UI»); удалить пустую секцию-заглушку `Open Questions` (или перенести закрытые решения в короткую таблицу).
*   **M5. Zoom Out / YAGNI триаж (принятие упрощений и отклонение спорных предложений)**
    *   *Scope:* `Technical Plan` (Architecture).
    *   *Action (Accept Stage 8):* Не добавлять сложную межпроцессную шину сообщений и вытесняющую очередь к `llama-server.exe`; не добавлять в v1 фоновый асинхронный пересчёт векторов или эвристическое сжатие контекста (оставить прямой троттлинг пакетов при пересборке по кнопке/подтверждению).
    *   *Action (Contest Stage 5):* Предложение Stage 5 `egm-zoom-out` полностью убрать порты (`Ports & Adapters`) и вернуться к `llama-cpp-python` **оспаривается (CONTEST)**: оно противоречит базовому требованию автора к развязанной ООП-архитектуре с независимо сменными моделями/движками и техническому ограничению Windows (сборка C++ и отставание `llama-cpp-python` от новых GGUF-архитектур 2026 года).

---

### 🟢 Nits (Cleanup & minor improvements)

*   **N1.** Уточнить технические формулировки в `DetailedRange` (строки 268, 300, 312, 344, 356, 376): убрать «без PyTorch» из списка зависимостей, заменить «16 ГБ ПК» на «целевой бюджет 16 ГБ RAM», уточнить «проблемных страниц» как «страниц с разрежённым или искажённым текстовым слоем», описать `index.html` функционально.
*   **N2.** Добавить явную сноску рядом с реестром моделей (`adapters/config.py`), что все идентификаторы моделей конфигурируются через `ModelProfile` и допускают замену на любой совместимый GGUF с Hugging Face.
*   **N3.** Добавить ссылку на [concepts_brief.md](file:///c:/Users/Lev/Desktop/AI%20search%20on%20CPU/concepts_brief.md) в заголовок или ресурсы спецификации и дополнить `CUJ 1` / `CUJ 2` ветками сетевых/файловых сбоев.

---

## Traceability Matrix

| Source Stage & Reviewer | Raw Finding Summary | Consolidated ID | Disposition |
| :--- | :--- | :--- | :--- |
| Stage 5 (`egm-zoom-out`) #1, #2 | Too many Ports/Adapters; `llama-server.exe` IPC vs `llama-cpp-python` | **M5** | **Contest** (violates author's core decoupled OOP goal & Windows GGUF compatibility) |
| Stage 5 (`egm-zoom-out`) #3 | Clear UI message when switching embedding model without auto-migration | **M2 / N3** | **Fix / Covered** (warning in CUJ 1 + uncalibrated profile notice) |
| Stage 5 (`egm-inventive-catalyst`) #1 | Ephemeral OCR worker process to avoid UI lag / memory spikes | **B2 / M5** | **Fix** via simple Windows `spawn` `ProcessPoolExecutor(max_workers=1)` (per Stage 8) |
| Stage 5 (`egm-inventive-catalyst`) #2, #3 | Background async vector rebuild & context compression for 1800 tokens | **M5** | **Defer / YAGNI** (per Stage 8: avoid background eventual consistency complexity in v1) |
| Stage 6 (`egm-comprehension`) #1 | Missing `sqlite-vec` GC / cleanup for old vector tables | **B1** | **Fix** (explicit drop + `VACUUM` on source delete / manual prune) |
| Stage 6 (`egm-comprehension`) #2 | Undefined prefix behavior for custom HF GGUF embedders | **M2** | **Fix** (default `""` + uncalibrated gate warning) |
| Stage 6 (`egm-comprehension`) #3 | Undefined behavior when OS available RAM < minimum preset budget | **B4** | **Fix** (explicit block + actionable error) |
| Stage 6 (`egm-comprehension`) #4 | Note configurability of `ModelProfile` identifiers | **N2** | **Fix** |
| Stage 7 (`egm-design`) #1 | Undefined `llama-server.exe` shutdown mid-request | **B2** | **Fix** (simple cancel + graceful/terminate per Stage 8) |
| Stage 7 (`egm-design`) #2 | Dead `sqlite-vec` tables accumulate on model switch | **B1** | **Fix** |
| Stage 7 (`egm-design`) #3 | Partial-coverage warning needed inside LLM response metadata | **M2** | **Fix** |
| Stage 7 (`egm-design`) #4 | AVX2 probe needed for `onnxruntime` too | **M3** | **Fix** |
| Stage 7 (`egm-design`) #5 | 1500 MB OS RAM reserve too optimistic for Windows | **B4** | **Fix** (adjust to 3500–4000 MB reserve) |
| Stage 7 (`egm-structural`) #1, #3 | Missing dedicated `Risks & Limits` section and error paths in CUJs | **B4 / N3** | **Fix** |
| Stage 7 (`egm-structural`) #2, #4 | Empty `Open Questions` stub; missing link to `concepts_brief.md` | **M4 / N3** | **Fix** |
| Stage 7 (`egm-style`) #1–#4 | Calibrate "100% factual guarantee", OCR resume after crash, marketing adjectives | **B4 / M4** | **Fix** |
| Stage 8 (`egm-zoom-out`) #1–#5 | Keep `sqlite-vec` cleanup + 4 GB OS reserve; simplify server stop & OCR worker | **B1 / B2 / B4 / M5** | **Accept** |
| Stage 9 (`egm-implementation-readiness`) #1 | Missing `/v1/embeddings` REST payload spec in `llama_embedder.py` | **B3** | **Fix** |
| Stage 9 (`egm-implementation-readiness`) #2 | Missing `sqlite-vec` `USING vec0(...)` SQL DDL in `sqlite_store.py` | **B1** | **Fix** |
| Stage 9 (`egm-implementation-readiness`) #3 | High-level `CitationVerifier` matching rule needs concrete algorithm | **M1** | **Fix** |
| Stage 9 (`egm-implementation-readiness`) #4 | Exact `chat_template_kwargs` payload format in `llama_server.py` | **B3** | **Fix** |
| Stage 9 (`egm-codebase-details`) #1 | `sqlite-vec` requires `enable_load_extension(True)` + `sqlite_vec.load(db)` | **B1** | **Fix** |
| Stage 9 (`egm-codebase-details`) #2 | Missing split-GGUF discovery/download/launch contract | **B3** | **Fix** |
| Stage 9 (`egm-codebase-details`) #3 | Missing `data/models/ocr/` path and `RapidOCR` constructor args | **M3** | **Fix** |
| Stage 9 (`egm-codebase-details`) #4 | Missing Windows `spawn` IPC serialization rules for OCR worker | **B2** | **Fix** |
| Stage 9 (`egm-codebase-details`) #5 | Missing deterministic search order for `llama-server.exe` | **B2** | **Fix** |
| Stage 9 (`egm-codebase-details`) #6 | Configurability note for model IDs | **N2** | **Fix** |
| Stage 9 (`egm-style`) #1–#3 | Wording cleanup in Detailed Implementation Plan | **N1** | **Fix** |
