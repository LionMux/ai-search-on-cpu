# Локальный CPU-RAG ассистент по документам (AI Search on CPU)

*   **Author:** Лев Мухачев
*   **Status:** Draft
*   **Date:** 2026-11-27

--------------------------------------------------------------------------------

## Overview

Локальное десктопное приложение под Windows (CPU-only, без GPU и PyTorch) для строгого фактологического поиска и ответов на вопросы по пользовательским документам на русском и английском языках. Система рассчитана на два целевых профиля железа: офисный ПК с 16 ГБ ОЗУ и домашний ПК уровня Ryzen 5 5500 с 32 ГБ ОЗУ.

Ядро проектируется как развязанная объектно-ориентированная система с явным управлением фазами памяти и сменными адаптерами моделей, парсеров и OCR. Над единым фасадом ядра работают два равноправных клиента: минималистичное окно на `pywebview` (визуальная схема упрощённого Google NotebookLM в эстетике Apple HIG) и модульный Headless CLI с флагами для автоматизированной проверки сценариев и последующего бенчмарка по документам.

## The Problem

Инженеру, который работает с технической документацией, договорами, отчётами и сканами на локальном ПК без видеокарты, требуется инструмент поиска ответов с гарантированной привязкой к тексту. Существующие локальные чат-оболочки решают задачу общего диалога, но ломаются в четырёх критических точках:

1.  **Галлюцинации малых моделей при поиске (RAG):** исследования 2024–2026 годов (`AbstentionBench`, `GRAB-RAG`) показывают, что модели 3B–9B при получении семантически близких, но нерелевантных фрагментов игнорируют системный запрет «не придумывай» и додумывают ответ, а включение длинных цепочек рассуждений (CoT) на CPU не только замедляет ответ на минуты, но и снижает долю корректных отказов.
2.  **Жёсткий потолок 16 ГБ ОЗУ на Windows:** ОС и интерфейс занимают 4–6 ГБ. Попытка держать тяжёлую LLM (9B+) и тяжёлый эмбеддер (`bge-m3`) одновременно в памяти вызывает своппинг в `pagefile.sys`, а внутрипроцессная выгрузка моделей в Python не возвращает фрагментированную память кучи ОС.
3.  **Уязвимость индексов и повторный OCR:** при смене модели эмбеддингов или параметров чанкинга монолитный индекс становится недействительным и заставляет заново прогонять медленный CPU-OCR по всем сканам; при этом стандартные настройки RapidOCR не содержат кириллических весов и портят русскоязычные документы.
4.  **Отсутствие прозрачности и воспроизводимости:** пользователю непонятно, какие документы реально попали в базу, почему система отказала в ответе и подтверждена ли цитата исходным фрагментом; разработчику при этом сложно автоматически проверять работу приложения без ручных кликов по интерфейсу.

Предлагаемое решение разделяет слои хранения (кэш извлечённого текста отдельно от версионированного векторного индекса), переводит базовый профиль на компактную пару `Gemma 4 E4B`/`E2B` + `EmbeddingGemma 2` (`Q8_0`) поверх управляемого процесса `llama-server.exe` (~5,5–6 ГБ ОЗУ суммарно), встраивает математический порог отсечения (`Abstention Gate`) с дословным extractive-фолбэком и проверкой цитат, а все действия открывает одновременно через лёгкий `pywebview`-UI и Headless CLI.

## Goals

*   **Стабильная работа на CPU Windows (16 ГБ и 32 ГБ ОЗУ):** базовый рабочий профиль (`Gemma 4 E4B` + `EmbeddingGemma 2 Q8_0` + `pywebview`) укладывается в ~6 ГБ ОЗУ сверх ОС, а менеджер жизненного цикла моделей защищает систему от исчерпания памяти и при загрузке более тяжёлых опциональных моделей (32 ГБ профиль или произвольные GGUF с Hugging Face).
*   **Развязанная ООП-архитектура без привязки к конкретной модели:** смена локальной LLM, embedding-модели (включая модели с разными префиксами и порогами сходства), OCR-движка или парсера документов выполняется через замену адаптера без переписывания бизнес-логики и интерфейса.
*   **Нативная загрузка моделей с Hugging Face и пресеты:** пользователь может выбрать проверенный пресет или вставить ссылку на GGUF-репозиторий Hugging Face, выбрать квантизацию (включая split-GGUF), заранее увидеть проверку совместимости с физической/свободной ОЗУ и инструкциями CPU (AVX2) и наблюдать честный прогресс загрузки (МБ/с, %, отмена, докачка через `.part`).
*   **Широкая поддержка документов и быстрый кириллический авто-OCR:** обработка `PDF` (через `PyMuPDF`), `DOCX`, `XLSX` (с дублированием имени листа и заголовков столбцов в каждом чанке), `MD`, `TXT` и изображений, с постраничным детектором пустого/искажённого текстового слоя и автоматическим переключением на лёгкий кириллический `RapidOCR` (`PP-OCRv6/v5 Cyrillic ONNX`, <100 МБ, без PyTorch).
*   **Изоляция рабочих пространств и сохранение работы OCR:** поддержка глобальной папки приложения и выбранной папки пользователя с инкрементальной проверкой (`mtime`, `size`, `sha256`). Кэш извлечённого текста и координат цитат хранится отдельно от векторного индекса под ключом `(workspace, embedding_model_id, chunking_version)`, поэтому смена эмбеддера не вызывает повторный OCR.
*   **Неблокирующая индексация и управление источниками:** индивидуальные тумблеры включения/выключения источников действуют как мгновенная фильтрация на этапе поиска без переиндексации. Чат разблокируется сразу после индексации первого готового активного документа с отображением баннера неполного охвата (`N из M проиндексировано`), пока остальные файлы и очередь OCR продолжают работу.
*   **Достоверность ответов и диагностика базы:** гибридный RU/EN поиск (`sqlite-vec` + `FTS5` со стеммингом/лемматизацией русского языка) + per-model калиброванный `Abstention Gate` + дословный extractive-фолбэк в пограничной зоне + стриминг со статусом «Проверка источников...» и верификацией цитат. Пользователь всегда видит, какие файлы в базе, что найдено, чего нет и почему получен отказ.
*   **Лёгкий Apple HIG UI и равноправный Headless CLI:** минималистичный десктопный интерфейс без перегруженных студийных панелей и модульный CLI с флагами (`table`/`json`) поверх того же фасада ядра для воспроизведения всех сценариев и дальнейшего запуска бенчмарка по документам.

## Non-Goals

*   Поддержка моделей, требующих GPU (CUDA/ROCm), а также форматов `MLX`, `AWQ`, `EXL2` или зависимостей `PyTorch`.
*   Запуск `EmbeddingGemma 2` в точности `FP16` (явно запрещён в адаптере из-за деградации векторов и `NaN`).
*   Фоновый демон-наблюдатель за файловой системой, автоматически переиндексирующий файлы в реальном времени (обновление индекса запускается пользователем по кнопке «Проиндексировать» с предварительной индикацией устаревших файлов).
*   Понимание изображений общими мультимодальными Vision-LLM (изображения и сканы переводятся в текст исключительно через OCR).
*   Редактирование и аннотирование документов внутри приложения, а также функции Google NotebookLM Studio (генерация аудио-подкастов, майнд-карт, заметок-гайдов).
*   Многопользовательский режим, удалённый веб-хостинг, облачная синхронизация и поиск в интернете.
*   Автоматическая миграция старых векторных пространств при смене embedding-модели (используется отдельный ключ индекса и пересборка векторов из кэша текста).
*   Сложный аналитический Text-to-SQL / Python-агент для таблиц `XLSX` (в v1 таблицы индексируются как структурированные текстовые чанки с заголовками столбцов).

## Open Questions

Открытые архитектурные и продуктовые вопросы из этапа брейншторма закрыты.

## Critical User Journeys (CUJs)

### CUJ 1: Подключение и проверка локальных моделей (пресет или ссылка Hugging Face)

*   **Given**: Приложение запущено на Windows ПК с 16 ГБ или 32 ГБ ОЗУ; в менеджере моделей выбрана базовая пара (`Gemma 4 E4B` + `EmbeddingGemma 2 Q8_0`) или пользователь открывает добавление своей модели по ссылке Hugging Face.
*   **When**: Пользователь вставляет URL GGUF-репозитория (или прямой ссылки на файл), выбирает конкретную квантизацию из списка и нажимает «Скачать и активировать» (либо нажимает «Отмена» в процессе).
*   **Then**: Система до начала загрузки проверяет свободное место на диске (`>= 1.2x` размера), совместимость CPU с набором инструкций (`AVX2`) и оценивает суммарный бюджет ОЗУ (веса LLM + KV-кэш при `n_ctx` + активный эмбеддер + резерв ОС), предупреждая о нехватке памяти. Загрузка идёт во временный `.part` файл с честной телеметрией (МБ/с, %, оставшееся время, поддержка `Range`-докачки и отмены) и проверкой `SHA-256`. При смене embedding-модели пользователь получает явное предупреждение о пересборке векторного индекса для активного рабочего пространства из сохранённого кэша текста.

### CUJ 2: Выбор папки, индексация с постраничным авто-OCR и управление источниками

*   **Given**: Пользователь выбирает либо глобальную папку приложения, либо конкретную папку на диске, содержащую набор `PDF` (часть с текстовым слоем, часть — сканы), `DOCX`, `XLSX`, `MD`, `TXT` и изображений.
*   **When**: Пользователь включает тумблерами нужные файлы и нажимает «Проиндексировать» (или кликает по ошибке отдельного файла после завершения).
*   **Then**: Система сохраняет текстовый слой через `PyMuPDF` / `python-docx` / `openpyxl` в канонический кэш текста, а страницы с пустым, разрежённым или искажённым текстовым слоем отправляет в очередь кириллического `RapidOCR` с постраничным прогрессом (`document.pdf — OCR стр. 4/20`). Битые или зашифрованные файлы изолируются со статусом `Failed` и пояснением причины без остановки остальных. Чат разблокируется сразу после индексации первого готового активного источника, а пока очередь не завершена, над чатом отображается баннер неполного покрытия (`N из M источников проиндексировано`). Переключение тумблера файла в списке мгновенно включает или исключает этот источник из области поиска без повторной индексации.

### CUJ 3: Фактологический вопрос, стриминг с проверкой цитат и отказ при отсутствии данных

*   **Given**: В активном рабочем пространстве проиндексирован хотя бы один включённый источник; `llama-server.exe` и `EmbeddingGemma 2` готовы к работе в пределах бюджета ОЗУ.
*   **When**: Пользователь задаёт вопрос в чате (на русском или английском), ответ на который либо присутствует в активных документах, либо отсутствует (провокационный/непокрытый вопрос).
*   **Then**: Система выполняет гибридный поиск (векторный + FTS5 BM25 с учётом русской морфологии) строго по включённым источникам. Если максимальный калиброванный скор ниже порога `Abstention Gate`, запрос не передаётся LLM: пользователь сразу получает честный отказ со ссылкой на диагностику («Почему нет ответа»: список проверенных документов, лучшие скоры фрагментов, установленный порог). В пограничной серой зоне срабатывает дословный extractive-фолбэк (показ релевантных отрывков без генерации). Если порог пройден, LLM стримит ответ в статусе «Проверка источников...», после завершения выполняется сверка `[chunk_id]` и ключевых фактов (числа, даты, имена), статус переходит в «Проверено» (кликабельные цитаты открывают фрагмент исходника) либо неподтверждённые утверждения помечаются/откатываются. На каждом этапе пользователь может открыть сводку базы («Что есть в базе, что найдено, чего не найдено»).

### CUJ 4: Автономное управление и проверка сценариев через Headless CLI

*   **Given**: Разработчик или автоматический тестовый прогон запускает CLI-утилиту приложения из терминала Windows без графического окна.
*   **When**: Вызываются команды с флагами для выбора папки/глобальной базы, запуска индексации, переключения тумблеров источников, проверки статуса моделей, отправки вопроса с флагом `--format json` и чтения лога трассировки (`trace_id`).
*   **Then**: CLI обращается к тому же фасаду ядра, что и `pywebview`-UI, воспроизводит весь конвейер (парсинг, авто-OCR, индексация, гибридный поиск, Abstention Gate, генерация, проверка цитат) и возвращает детерминированный структурированный вывод (`table` или `json`) и коды возврата, пригодные для автотестов и последующего пакетного бенчмарка по документам.

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

Архитектура построена по принципу **Ports & Adapters (Hexagonal Architecture)** с односторонней зависимостью слоёв к центру (`domain` <- `application` <- `adapters` / `ui` / `cli`). Каждый пакет хранит собственные параметры, пресеты и тексты промптов в локальном модуле конфигурации (`config.py` / `prompts.py`) с типизированными `@dataclass`-схемами.

### 1. Структура пакетов и граф зависимостей

```text
+-------------------------------------------------------------------------+
|                       Presentation & Entrypoints                        |
|   [ ui/ : pywebview + FastAPI/SSE ]      [ cli/ : argparse table|json ] |
+----------------------------------+--------------------------------------+
                                   | calls ApplicationFacade
                                   v
+-------------------------------------------------------------------------+
|                         application/ (Use Cases)                        |
|  - ApplicationFacade (команды, запросы, события прогресса, CancelToken) |
|  - IndexingOrchestrator (быстрый текст -> очередь OCR, per-file commit) |
|  - RagPipeline (Hybrid Search -> Abstention Gate -> Stream -> Verify)   |
|  - ModelManagerService (пресеты, HF-загрузка, RAM/AVX2 pre-flight)      |
+--------+-------------------+-------------------+------------------------+
         | uses Ports        | uses Ports        | uses Lifecycle
         v                   v                   v
+-------------------------------------------------------------------------+
|                        domain/ & ports/ (Stable Core)                   |
|  Models: Workspace, SourceDocument, EvidenceSpan, ModelProfile,         |
|          QueryTrace, DatabaseCoverageSummary, CitationCheckResult       |
|  Ports (Protocol): LLMProvider, EmbeddingProvider, OCRProvider,         |
|          DocumentParser, KnowledgeStore, ModelDownloader,               |
|          ModelLifecycleManager                                          |
+--------+-------------------+-------------------+------------------------+
         ^ implements        ^ implements        ^ implements
         |                   |                   |
+-------------------------------------------------------------------------+
|                              adapters/                                  |
|  - llm/llama_server.py       (дочерний процесс llama-server.exe + SSE)  |
|  - embeddings/llama_emb.py   (EmbeddingGemma 2 Q8_0, запрет FP16)       |
|  - embeddings/fastembed.py   (опциональные ONNX: e5-small, bge-m3)      |
|  - ocr/rapidocr_cyrillic.py  (PP-OCRv6/v5 Cyrillic ONNX + dict)         |
|  - parsers/                  (PyMuPDF, python-docx, openpyxl, text/img) |
|  - storage/sqlite_store.py   (SQLite + FTS5 + snowballstemmer + vec)    |
|  - models/hf_downloader.py   (HF API + Range/.part + SHA-256 + split)   |
|  - system/win_hardware.py    (psutil/WinAPI RAM budget + CPU AVX2 probe)|
+-------------------------------------------------------------------------+
```

### 2. Контракты ядра (`domain/` и `ports/`)

*   **`LLMProvider`:**
    *   `start(model: ModelProfile, runtime_cfg: LLMRuntimeConfig) -> None`
    *   `stream_generate(messages: Sequence[ChatMessage], gen_cfg: GenerationConfig, cancel: CancelToken) -> Iterator[TokenDelta]`
    *   `stop() -> None` (завершение процесса с гарантированным возвратом ОЗУ ОС)
*   **`EmbeddingProvider`:**
    *   `profile: EmbeddingProfile` (содержит `model_id`, `dimension`, `max_tokens`, `query_prefix`, `passage_prefix`, `abstention_thresholds`, `allowed_quantizations`)
    *   `embed_query(text: str) -> list[float]` (автоматически применяет `query_prefix` и L2-нормализацию)
    *   `embed_documents(texts: Sequence[str], batch_size: int) -> list[list[float]]` (применяет `passage_prefix`)
*   **`DocumentParser` & `OCRProvider`:**
    *   `DocumentParser.parse(path: Path, ocr: OCRProvider | None, on_page: PageProgressCb, cancel: CancelToken) -> ParsedDocument`
    *   Возвращает канонические фрагменты `ExtractedBlock` с обязательными координатами (`page_number`, `sheet_name`, `section_title`, `char_start`, `char_end`, `extraction_method: "native" | "ocr"`, `ocr_confidence: float | None`).
    *   `OCRProvider.recognize(image_bytes: bytes) -> OCRPageResult` (возвращает текст и среднюю уверенность распознавания).
*   **`KnowledgeStore` (двухслойное хранилище в `workspace.db`):**
    *   Слой 1 (независим от эмбеддера): `sources`, `canonical_blocks` (ключ `(file_sha256, parser_version, ocr_version)`), `chunks` (`chunking_version`), `chunks_fts` (`FTS5` с морфологическим токенизатором).
    *   Слой 2 (привязан к модели): `vector_indexes` и таблица векторов `sqlite-vec` под ключом `(workspace_id, embedding_model_id, chunking_version)`.
    *   Метод `hybrid_search(query: str, query_vec: list[float], active_source_ids: Sequence[str], top_k: int) -> list[RetrievalCandidate]` фильтрует `source_id IN (...) AND status = 'INDEXED'` **до** ограничения `LIMIT`.
*   **`ModelLifecycleManager`:**
    *   Управляет эксклюзивным или совместным бюджетом фаз (`Phase.INDEXING`, `Phase.CHAT`, `Phase.DOWNLOAD`) через `EffectiveRAMBudget = min(available_ram_mb - 1500, total_ram_mb * 0.72)`.
    *   Хранит реестр активных процессов и при превышении порога памяти на 16 ГБ ПК корректно останавливает дочерний `llama-server.exe` перед тяжёлым пакетным OCR, а после индексации завершает временный worker-процесс OCR/батч-векторизации.

### 3. Конвейер индексации и автоопределения OCR

1.  **Сканирование рабочего пространства (`global_docs/` или выбранная папка):** игнорируются временные/lock-файлы (`~$*.docx`, `~$*.xlsx`, `.tmp`). Для каждого файла вычисляются `size`, `mtime_ns` и `sha256`. Неизменённые файлы пропускаются; изменённые переводятся в статус `STALE`; удалённые на диске помечаются для очистки.
2.  **Двухстадийная очередь `IndexingOrchestrator`:**
    *   **Стадия A (быстрый проход):** `.txt`, `.md`, `.docx`, `.xlsx` и текстовые страницы `.pdf` извлекаются мгновенно (`PyMuPDF` ~120+ стр/мин). Для `XLSX` каждый чанк предваряется строкой `[Лист: <name> | Столбцы: col1; col2; ...]`.
    *   **Стадия B (постраничная проверка OCR):** для каждой страницы PDF проверяется качество текстового слоя: `len(clean_text) < 40` ИЛИ доля битых/непечатных символов (`\ufffd` и управляющих) > 15% при наличии растровых изображений на странице. Такие страницы (и отдельные файлы изображений) рендерятся в PNG (150 DPI) и идут в очередь `RapidOCRCyrillicProvider` (`PP-OCRv6 / PP-OCRv5 Cyrillic ONNX`, ~5M–70M параметров) с событиями `page_ocr_progress(file, current_page, total_pages)`.
3.  **Атомарная фиксация и разблокировка чата:** каждый файл фиксируется в SQLite отдельной транзакцией. Как только в активном пространстве появляется `>= 1` включённый источник в статусе `INDEXED`, флаг `chat_unlocked` становится `True`, а незавершённые/очередные файлы отображаются в баннере неполного покрытия (`N из M проиндексировано`). Битые или запароленные файлы получают статус `FAILED` с текстом причины и не блокируют остальные документы.

### 4. Конвейер RAG, Abstention Gate и верификация цитат

```text
Query -> Embedder.embed_query() -> Hybrid Search (sqlite-vec + FTS5/snowball, pre-filtered)
                                            |
                                            v
                    Calibrated Max Dense Score (из EmbeddingProfile)
                       |                    |                    |
        < hard_reject  |     [gray zone]    |  >= answer_floor   |
                       v                    v                    v
               [Abstain Gate]      [Extractive Fallback]   [LLM Stream (llama-server)]
            Отказ без LLM +       Показ точных цитат       Стриминг со статусом
            диагностика базы      без генерации LLM        "Проверка источников..."
                                                                 |
                                                                 v
                                                        [CitationVerifier]
                                                    Проверка ID + числа/даты/имена
                                                     |                          |
                                              OK     v              Mismatch    v
                                           "Проверено"        Пометка предупреждением
                                      (кликабельные цитаты)    или откат к отказу
```

*   **Подавление длинных рассуждений на CPU:** для `Gemma 4 E4B` / `E2B` и опциональных моделей `Qwen3.6` адаптер `LlamaServerLLMProvider` передаёт параметры отключения thinking-режима (`--chat-template-kwargs`), `temperature <= 0.1`, `n_ctx = 4096..8192` и кэширует системный промпт в KV-кэше (`--cache-prompt`).
*   **Трассировка (`QueryTrace`):** каждый запрос пишет запись в локальный JSONL (`trace_id`, активные источники, top-K dense/BM25/RRF скоры, порог гейта, вердикт, `ttft_ms`, `tok/s`, пиковый RSS), доступную в UI-инспекторе («Что в базе / что найдено / почему отказ») и через CLI.

### 5. Локальный интерфейс (`pywebview` + FastAPI/SSE) и Headless CLI

*   **UI-оболочка:** `pywebview` открывает системный Windows WebView2 поверх локального `FastAPI` на `127.0.0.1:<ephemeral_port>`. Все запросы защищены случайным одноразовым токеном сессии (`X-App-Token`), выдаваемым при старте процесса.
*   **Компоновка экрана (упрощённый NotebookLM / Apple HIG):**
    *   *Левая панель (Источники):* выбор «Глобальная база» или «Папка на диске», список файлов с тумблерами (мгновенный фильтр области поиска), значками статуса (`Indexed` / `OCR стр. X/Y` / `Stale` / `Failed`), кнопкой «Проиндексировать» и мини-сводкой покрытия.
    *   *Центральная/правая зона (Чат):* баннер неполного покрытия (если идёт индексация), поток сообщений со статусом «Проверка источников...», кликабельные бейджи цитат (`[1] договор.pdf, стр. 4`), выдвижная карточка предпросмотра исходного фрагмента при клике и кнопка «Что в базе?» для прямой инспекции проиндексированных документов и причин отказа.
    *   *Шторка менеджера моделей:* карточки пресетов (`Gemma 4 E4B`, `Gemma 4 E2B`, `EmbeddingGemma 2 Q8_0` + опциональные 32 ГБ модели), поле URL Hugging Face с выбором квантизации, индикатор «Запас ОЗУ / CPU AVX2» до скачивания и прогресс-бар загрузки с кнопкой отмены.
*   **Headless CLI (`python -m app.cli ...`):** работает напрямую через `ApplicationFacade` без запуска `pywebview`, поддерживает флаги `--workspace`, `--format table|json`, подкоманды `sources list|toggle|index`, `models list|check|download|select`, `ask "<вопрос>"`, `diagnose trace <id>` и `db summary`.

## Alternatives Considered

### Alternative A: Готовые локальные оболочки (AnythingLLM Desktop / LM Studio + Open WebUI)

*   **Pros:** Не требуют разработки интерфейса, загрузчика моделей и базовых парсеров с нуля; работают «из коробки».
*   **Cons:** Не предоставляют развязанного ООП-ядра, калиброванного RU/EN `Abstention Gate`, дословного extractive-фолбэка, раздельного кэша текста/OCR при смене эмбеддера, минималистичного UI без лишних студийных панелей и равноправного Headless CLI для автопроверки.
*   **Reason for Rejection:** Rejected by author: готовые оболочки не позволяют гарантировать строгую фактологическую точность и управляемую архитектуру с независимой заменой всех компонентов.

### Alternative B: Тяжёлые базовые пресеты (`Qwen3.5-9B` + `BAAI/bge-m3`) по умолчанию

*   **Pros:** Более высокий потолок рассуждений и сложной синтетической логики.
*   **Cons:** На рабочем ПК с 16 ГБ ОЗУ одновременное удержание 9B-модели (~5,75 ГБ), KV-кэша (1–1,5 ГБ), `bge-m3` (2,5–3,5 ГБ) и Windows (4–6 ГБ) вызывает своппинг в `pagefile.sys` и падение скорости до неприемлемого уровня, тогда как для простого извлечения фактов по документам такой объём параметров избыточен.
*   **Reason for Rejection:** Rejected by author: выбрана компактная базовая пара `Gemma 4 E4B`/`E2B` + `EmbeddingGemma 2` (`Q8_0`), а тяжёлые модели вынесены в опциональные пресеты для 32 ГБ ПК.

### Alternative C: Внутрипроцессный инференс через `llama-cpp-python`

*   **Pros:** Прямой вызов из Python без межпроцессного HTTP/SSE обмена.
*   **Cons:** Биндинги отстают от апстрима `llama.cpp` по новым архитектурам (`Gemma 4`, `Qwen3.6`), часто требуют установленного компилятора MSVC/CMake на Windows-машинах и не возвращают ОС фрагментированную память кучи при выгрузке модели.
*   **Reason for Rejection:** Отклонён в пользу управляемого дочернего процесса `llama-server.exe`, дающего поддержку свежих GGUF в день релиза и 100% освобождение ОЗУ при остановке процесса.

### Alternative D: Другие стеки Desktop UI (`PySide6` и `Tauri`)

*   **Pros:** `PySide6` не использует системный браузерный движок; `Tauri` даёт компактный нативный бинарник на Rust.
*   **Cons:** `PySide6` добавляет 150–200 МБ библиотек Qt в дистрибутив и усложняет вёрстку потокового Markdown-чата с кликабельными бейджами цитат и плавными тумблерами; `Tauri` вводит третий стек (Rust + TypeScript + Python) и усложняет отладку sidecar-процесса.
*   **Reason for Rejection:** Rejected by author: выбран `pywebview` (<2 МБ оболочка поверх встроенного в Windows WebView2) с локальным FastAPI/SSE.

### Alternative E: Тяжёлый ML-парсер `Docling` или VLM-OCR (`SmolDocling-256M`, `Granite-Docling-258M`, `LightOnOCR-3 0.8B`) по умолчанию

*   **Pros:** Лучшее понимание сложной многоколоночной вёрстки и таблиц в один проход.
*   **Cons:** `Docling` требует 1–6 ГБ зависимостей с `PyTorch` и на CPU работает около ~5 страниц/мин; авторегрессионные VLM-OCR до 1B на чистом CPU генерируют текст по токену (десятки секунд или минуты на страницу), а `SmolDocling`/`Granite-Docling` смещены в сторону латиницы.
*   **Reason for Rejection:** Отклонён как движок по умолчанию в пользу `PyMuPDF` (~120+ стр/мин) + кириллического `RapidOCR` (`PP-OCRv6/v5 Cyrillic ONNX`, <100 МБ, >370 символов/с), при сохранении порта `OCRProvider` открытым для будущих VLM-OCR адаптеров.

### Alternative F: Единый монолитный индекс и блокировка чата до 100% завершения индексации

*   **Pros:** Более простая схема базы данных с одной коллекцией.
*   **Cons:** Смена embedding-модели или размера чанков стирает результаты медленного CPU-OCR; блокировка чата до окончания всей пачки делает приложение недоступным на десятки минут при обработке одного большого скана или битого файла.
*   **Reason for Rejection:** Rejected by author: принята двухслойная схема SQLite (кэш текста отдельно от векторного индекса) и разблокировка чата сразу после индексации первого готового файла с баннером неполного покрытия.

### Alternative G: Защита от галлюцинаций только через системный промпт

*   **Pros:** Нулевой дополнительный код в пайплайне поиска.
*   **Cons:** По данным исследований (`AbstentionBench`, `GRAB-RAG`), малые модели (2B–9B) при получении семантически близких, но нерелевантных фрагментов систематически нарушают текстовые запреты и генерируют ложные ответы.
*   **Reason for Rejection:** Rejected by author: заменено на калиброванный `Abstention Gate` до вызова LLM, extractive-фолбэк в серой зоне и обязательную верификацию цитат.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Performance & Latency (CPU-only):**
    *   Бюджет ОЗУ базового профиля на фазе чата (`Gemma 4 E4B Q4_K_M` + KV-кэш `n_ctx=4096, q8_0` + `EmbeddingGemma 2 Q8_0` + `pywebview`): не более ~6,0 ГБ ОЗУ поверх ОС, что оставляет рабочий запас на ПК с 16 ГБ.
    *   Контекст, передаваемый в LLM на один RAG-запрос, ограничивается лимитом токенов фрагментов (`<= 1800` токенов для 16 ГБ профиля) для удержания времени до первого токена (TTFT) в разумных пределах на DDR4/DDR5; число потоков `llama-server.exe` выставляется по числу физических P-ядер без SMT.
    *   Одновременный запуск тяжёлой пакетной индексации (OCR) и генерации LLM на 16 ГБ машинах блокируется через `ModelLifecycleManager` (взаимоисключающие фазы или автоматическая пауза фонового OCR на время ответа в чате).
*   **Security & Privacy:**
    *   100% локальное исполнение: после загрузки весов моделей сетевые обращения запрещены; данные документов не покидают устройство.
    *   Локальный HTTP/SSE-сервер `FastAPI` слушает исключительно `127.0.0.1` на случайном свободном порту и отклоняет любые запросы без одноразового токена сессии `X-App-Token`.
    *   Опциональный токен Hugging Face для gated-моделей хранится локально с ограниченными правами доступа и не попадает в JSONL-логи трассировки.
*   **Reliability, Rollout & Rollback:**
    *   Все загрузки GGUF с Hugging Face идут во временный файл `.part` с поддержкой HTTP `Range`-докачки, предварительной проверкой свободного места (`>= 1.2x`), сверкой `SHA-256` и атомарным переименованием; при ошибке старая активная модель сохраняется.
    *   База `workspace.db` использует таблицу `schema_migrations` и пофайловые транзакции: падение или отмена индексации на 50-й странице PDF не портит уже сохранённые документы, а переключение embedding-модели не удаляет предыдущий векторный индекс до подтверждения пользователя.

--------------------------------------------------------------------------------

### Future Improvements

*   **Пакетный бенчмарк качества RAG и скорости на CPU:** расширение Headless CLI командой прогона эталонных RU/EN наборов (ответы с подвохом, сканы, таблицы XLSX) с расчётом recall@K, false-abstention rate, hallucination rate, TTFT и tok/s.
*   **Опциональный VLM-OCR адаптер (`LightOnOCR-3 0.8B` GGUF):** подключение за портом `OCRProvider` для особо сложных многоколоночных макетов на 32 ГБ машинах.
*   **Text-to-SQL / DuckDB-аналитика для `XLSX`:** отдельный структурированный запрос к таблицам для агрегаций и точной арифметики в v2.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Все файлы создаются в чистой директории проекта `c:\Users\Lev\Desktop\AI search on CPU` (greenfield). Конфигурация и тексты промптов каждого пакета размещаются строго в локальных модулях `config.py` / `prompts.py` без хардкода в классах; списки `__all__` не используются.

### Target Files to Create/Modify

#### 1. `pyproject.toml` (Create)
*   **Type / Scope:** Build & Dependency Configuration.
*   **Proposed Changes:** Объявление Python 3.11+ проекта, зависимостей без PyTorch (`fastapi`, `uvicorn`, `pywebview`, `httpx`, `pydantic`, `pymupdf`, `python-docx`, `openpyxl`, `rapidocr-onnxruntime`, `onnxruntime`, `fastembed`, `sqlite-vec`, `snowballstemmer`, `huggingface-hub`, `psutil`), dev-зависимостей (`pytest`, `pytest-asyncio`, `ruff`, `mypy`) и entry-point скрипта `aisearch-cli`.

#### 2. `README.md` (Create)
*   **Type / Scope:** Project Documentation.
*   **Proposed Changes:** Инструкция по установке зависимостей на Windows, получению бинарника `llama-server.exe` (или автоматическому скачиванию), запуску Desktop UI и использованию Headless CLI.

#### 3. `src/aisearch/domain/models.py` (Create)
*   **Type / Scope:** Domain Entities & Value Objects (`@dataclass(frozen=True)` / `Enum`).
*   **Proposed Changes:** Определение канонических сущностей: `WorkspaceMode` (`GLOBAL`, `CUSTOM_FOLDER`), `Workspace`, `SourceStatus` (`NEW`, `INDEXING_TEXT`, `OCR_QUEUED`, `OCR_RUNNING`, `INDEXED`, `STALE`, `FAILED`), `SourceDocument`, `ExtractedBlock`, `SourceChunk`, `EvidenceSpan`, `ModelRole` (`LLM`, `EMBEDDING`, `OCR`), `ModelProfile`, `EmbeddingProfile`, `AbstentionConfig`, `LLMRuntimeConfig`, `GenerationConfig`, `RetrievalCandidate`, `CitationCheckResult`, `VerificationVerdict`, `DatabaseCoverageSummary`, `QueryTrace`, `CancelToken`.

#### 4. `src/aisearch/ports/interfaces.py` (Create)
*   **Type / Scope:** Domain Ports (`typing.Protocol`).
*   **Proposed Changes:** Контракты портов ядра без реализации: `LLMProvider`, `EmbeddingProvider`, `OCRProvider`, `DocumentParser`, `KnowledgeStore`, `ModelDownloader`, `ModelLifecycleManager`, `HardwareProbe`.

#### 5. `src/aisearch/core/config.py` (Create)
*   **Type / Scope:** Core Application Configuration.
*   **Proposed Changes:** Типизированные настройки путей по умолчанию (`%LOCALAPPDATA%\AISearchCPU` или портативная папка `data/global_docs`, `data/models`, `data/workspaces`), лимиты чанкинга (`chunk_size_chars`, `chunk_overlap_chars`, `chunking_version`), параметры гибридного поиска (`rrf_k`, `top_k_dense`, `top_k_bm25`, `max_context_chunks_tokens`) и резервы ОЗУ (`os_reserve_mb`, `ram_budget_ratio`).

#### 6. `src/aisearch/core/chunker.py` (Create)
*   **Type / Scope:** Domain Utility / Text Chunker.
*   **Proposed Changes:** Детерминированная нарезка `ExtractedBlock` в `SourceChunk` с сохранением координат `EvidenceSpan` (`page_number`, `sheet_name`, `char_start`, `char_end`, `extraction_method`) и обязательным префиксом заголовков таблиц для `XLSX`.

#### 7. `src/aisearch/core/citation_verifier.py` (Create)
*   **Type / Scope:** Anti-Hallucination Post/Sentence Verifier.
*   **Proposed Changes:** Парсинг ссылок `[chunk_id]` из сгенерированного ответа, проверка наличия ID в переданном контексте запроса и структурная сверка чисел, дат и ключевых сущностей предложения с текстом соответствующего чанка; возвращает `VerificationVerdict` (`VERIFIED`, `PARTIAL_MISMATCH`, `UNVERIFIED_RETRACT`).

#### 8. `src/aisearch/core/prompts.py` (Create)
*   **Type / Scope:** Prompt Templates Configuration.
*   **Proposed Changes:** Типизированные шаблоны системного и пользовательского extractive-first промпта (строгий запрет домысливания, формат ссылок `[chunk_id]`, правила отказа на русском и английском).

#### 9. `src/aisearch/application/lifecycle.py` (Create)
*   **Type / Scope:** `ModelLifecycleManager` Implementation.
*   **Proposed Changes:** Контроль фаз (`INDEXING`, `CHAT`, `DOWNLOAD`), проверка `EffectiveRAMBudget` перед запуском моделей, взаимная блокировка тяжёлой пакетной индексации и LLM-генерации на 16 ГБ ПК, корректное завершение дочернего процесса LLM и OCR-воркера с замером освобождённого RSS.

#### 10. `src/aisearch/application/indexing.py` (Create)
*   **Type / Scope:** `IndexingOrchestrator` Service.
*   **Proposed Changes:** Сканирование выбранной папки (игнорирование `~$*` lock-файлов), сверка `size`/`mtime_ns`/`sha256`, двухстадийная очередь (Стадия A: быстрый текст; Стадия B: постраничный авто-OCR), пофайловые транзакции в `KnowledgeStore`, расчёт `chat_unlocked` (`>= 1` включённый `INDEXED` файл) и публикация событий прогресса по каждому файлу/странице.

#### 11. `src/aisearch/application/rag_pipeline.py` (Create)
*   **Type / Scope:** `RagPipeline` Service.
*   **Proposed Changes:** Сквозной сценарий Q&A: вызов `EmbeddingProvider.embed_query()`, `KnowledgeStore.hybrid_search()` с pre-filtering по включённым источникам, проверка калиброванного `Abstention Gate` (отказ / extractive-only фолбэк / передача в LLM), стриминг токенов в статусе «Проверка источников...», вызов `CitationVerifier`, запись `QueryTrace` в JSONL и формирование отчёта о том, что найдено и что проверено в базе.

#### 12. `src/aisearch/application/model_manager.py` (Create)
*   **Type / Scope:** `ModelManagerService`.
*   **Proposed Changes:** Каталог пресетов (из `adapters/config.py`), парсинг URL Hugging Face и списка GGUF-квантизаций, проверка совместимости с RAM и `AVX2`, управление загрузкой через `ModelDownloader`, переключение активных моделей с предупреждением о пересборке векторного индекса из кэша текста при смене эмбеддера.

#### 13. `src/aisearch/application/facade.py` (Create)
*   **Type / Scope:** `ApplicationFacade` (Unified Entrypoint).
*   **Proposed Changes:** Единый прикладной API, разделяемый `ui/` и `cli/`: управление рабочими пространствами, источниками и тумблерами, запуск/отмена индексации, стриминговый запрос в чат, инспекция `DatabaseCoverageSummary` и `QueryTrace`, управление моделями.

#### 14. `src/aisearch/adapters/config.py` (Create)
*   **Type / Scope:** Adapters & Curated Model Presets Configuration.
*   **Proposed Changes:** Реестр пресетов моделей 2026 года (`Gemma 4 E4B`, `Gemma 4 E2B`, `EmbeddingGemma 2 Q8_0`, опциональные `Qwen3.6-35B-A3B`, `Gemma 4 26B-A4B`, `multilingual-e5-small`, `BAAI/bge-m3`), per-model пороги `AbstentionConfig`, URL кириллических весов `PP-OCRv6/v5 Cyrillic ONNX`, пороги детекции разрежённого текста PDF (`min_chars_per_page`, `max_garbage_ratio`) и параметры `llama-server.exe` (`n_ctx`, `ctk/ctv q8_0`, thinking-флаги).

#### 15. `src/aisearch/adapters/system/win_hardware.py` (Create)
*   **Type / Scope:** `HardwareProbe` Adapter.
*   **Proposed Changes:** Определение общей и доступной физической ОЗУ (WinAPI `GlobalMemoryStatusEx` / `psutil`), числа физических P-ядер и поддержки CPU инструкций `AVX` / `AVX2` / `AVX-512` (через WinAPI `IsProcessorFeaturePresent` / `cpuid`), плюс проверка свободного места на диске.

#### 16. `src/aisearch/adapters/llm/llama_server.py` (Create)
*   **Type / Scope:** `LLMProvider` Adapter (Subprocess + HTTP/SSE).
*   **Proposed Changes:** Запуск, health-check и остановка `llama-server.exe` с `stdout/stderr` ring-буфером, расчёт потоков по физическим ядрам, передача параметров подавления thinking-режима из `ModelProfile`, потоковое чтение SSE `/v1/chat/completions` с поддержкой `CancelToken`.

#### 17. `src/aisearch/adapters/embeddings/llama_embedder.py` (Create)
*   **Type / Scope:** `EmbeddingProvider` Adapter for `EmbeddingGemma 2`.
*   **Proposed Changes:** Обёртка над `llama-server.exe --embedding` (с явным запретом `FP16` квантов и проверкой формата перед стартом), реализация `embed_query()` / `embed_documents()` с L2-нормализацией и MRL-усечением размерности при необходимости.

#### 18. `src/aisearch/adapters/embeddings/fastembed_onnx.py` (Create)
*   **Type / Scope:** `EmbeddingProvider` Adapter for ONNX (`e5-small`, `bge-m3`).
*   **Proposed Changes:** Опциональный ONNX-адаптер поверх `fastembed`, инкапсулирующий обязательные префиксы (`"query: "` / `"passage: "` для E5) и ограниченный `batch_size` под 16–32 ГБ ОЗУ.

#### 19. `src/aisearch/adapters/ocr/rapidocr_cyrillic.py` (Create)
*   **Type / Scope:** `OCRProvider` Adapter.
*   **Proposed Changes:** Инициализация `rapidocr_onnxruntime` с явными кириллическими весами и словарём (`PP-OCRv6/v5 Cyrillic ONNX`), возврат распознанного текста и средней уверенности (`ocr_confidence`), возможность полной выгрузки/запуска в изолированном worker-процессе.

#### 20. `src/aisearch/adapters/parsers/pdf_pymupdf.py` (Create)
*   **Type / Scope:** `DocumentParser` Adapter for PDF.
*   **Proposed Changes:** Постраничное чтение текстового слоя через `PyMuPDF` (`fitz`), вычисление плотности текста и доли повреждённых глифов (`\ufffd`), автоматический рендер проблемных страниц в PNG (150 DPI) для `OCRProvider` с поддержкой `CancelToken` и постраничного прогресса.

#### 21. `src/aisearch/adapters/parsers/office_text.py` (Create)
*   **Type / Scope:** `DocumentParser` Adapters for DOCX, XLSX, MD/TXT, Images.
*   **Proposed Changes:** Набор сфокусированных парсеров: `DocxParser` (`python-docx`, параграфы + таблицы), `XlsxParser` (`openpyxl`, с сохранением имени листа и заголовков столбцов), `PlainTextParser` (`.md`, `.txt`, `.csv`, `.log` с автоопределением кодировки `utf-8`/`cp1251`), `ImageParser` (проброс изображений в `OCRProvider`).

#### 22. `src/aisearch/adapters/storage/sqlite_store.py` (Create)
*   **Type / Scope:** `KnowledgeStore` Adapter (Two-Layer SQLite + FTS5 + `sqlite-vec`).
*   **Proposed Changes:** Миграции `schema_migrations`, таблицы `workspaces`, `sources`, `canonical_blocks` (кэш текста/OCR), `chunks`, `chunks_fts` (FTS5 + `snowballstemmer` RU/EN лексическая нормализация), таблица векторных индексов под ключом `(workspace_id, embedding_model_id, chunking_version)`, пофайловые транзакции и `hybrid_search` с обязательным SQL pre-filtering по `active_source_ids`.

#### 23. `src/aisearch/adapters/models/hf_downloader.py` (Create)
*   **Type / Scope:** `ModelDownloader` Adapter.
*   **Proposed Changes:** Разбор ссылок Hugging Face (repo ID или прямой URL файла), получение списка GGUF-квантизаций и размеров (включая multi-part split GGUF), скачивание в `.part` с поддержкой HTTP `Range`-докачки, `CancelToken`, проверкой `SHA-256`, свободного места на диске (`>= 1.2x`) и опциональным HF-токеном.

#### 24. `src/aisearch/adapters/telemetry/trace_logger.py` (Create)
*   **Type / Scope:** Diagnostic JSONL Logger.
*   **Proposed Changes:** Запись структурированных событий `QueryTrace` и `IngestionAudit` в ротируемые `.jsonl` файлы без утечки секретов (HF-токена) и экспорт диагностического бандла.

#### 25. `src/aisearch/ui/config.py` (Create)
*   **Type / Scope:** UI & Local API Configuration.
*   **Proposed Changes:** Настройки заголовка окна `pywebview`, размеров окна, таймаутов SSE heartbeat и текстов статусов/предупреждений интерфейса.

#### 26. `src/aisearch/ui/server.py` (Create)
*   **Type / Scope:** Local Loopback `FastAPI` + SSE Server.
*   **Proposed Changes:** Эндпоинты под случайным токеном `X-App-Token` на `127.0.0.1`: управление источниками и тумблерами, запуск/отмена индексации (SSE прогресс по файлам и страницам OCR), чат (SSE токены + статус проверки цитат + payload цитат), сводка базы («что в базе / что найдено»), менеджер моделей и загрузка с HF (SSE прогресс скачивания).

#### 27. `src/aisearch/ui/desktop.py` (Create)
*   **Type / Scope:** `pywebview` Desktop Launcher.
*   **Proposed Changes:** Поднятие `FastAPI` в фоновом потоке на случайном порту, запуск окна `pywebview` (системный WebView2), проброс диалога выбора папки Windows (`folder dialog`) и корректное завершение `ModelLifecycleManager` (включая `llama-server.exe`) при закрытии окна.

#### 28. `src/aisearch/ui/static/index.html`, `styles.css`, `app.js` (Create)
*   **Type / Scope:** Minimalist Frontend (Simplified NotebookLM + Apple HIG).
*   **Proposed Changes:** Лёгкий одностраничный интерфейс без сторонних тяжёлых бандлеров: левый сайдбар источников с тумблерами и статусами OCR; правый чат с баннером неполного покрытия, бейджем «Проверка источников... -> Проверено», кликабельными цитатами с боковым предпросмотром фрагмента и кнопкой инспекции базы; компактная шторка менеджера моделей с проверкой ОЗУ и прогресс-баром HF.

#### 29. `src/aisearch/cli/config.py` & `src/aisearch/cli/main.py` (Create)
*   **Type / Scope:** Modular Headless CLI (`argparse`).
*   **Proposed Changes:** Разделённый CLI-интерфейс поверх `ApplicationFacade` с флагами `--workspace`, `--format table|json` и подкомандами `workspace`, `sources` (`list`, `toggle`, `index`), `models` (`list`, `check`, `download`, `select`), `ask`, `db summary`, `diagnose trace` — для автономной проверки всех пользовательских сценариев и будущего бенчмарка.

#### 30. `tests/` (`test_chunker.py`, `test_sqlite_store.py`, `test_abstention_verifier.py`, `test_parsers.py`, `test_lifecycle.py`, `test_cli.py`, `test_hf_downloader.py`) (Create)
*   **Type / Scope:** Unit & Integration Test Suite (`pytest`).
*   **Proposed Changes:** Юнит- и интеграционные тесты с моками `LLMProvider`/`EmbeddingProvider` и реальной SQLite-базой: проверка двухслойного кэша при смене эмбеддера, SQL pre-filtering при переключении тумблеров, детекции разрежённого текста PDF -> OCR, запрета `FP16` для `EmbeddingGemma 2`, калибровки `Abstention Gate`, `CitationVerifier` (подтверждение и откат) и сквозного прогона сценариев через Headless CLI (`--format json`).

### Verification Plan

*   **Compilation / Environment Check:** `pip install -e .[dev]` (в изолированном venv на Python 3.11+, проверка отсутствия `torch` в графе зависимостей).
*   **Static Analysis & Linting:** `ruff check src tests` и `mypy src` (строгая типизация протоколов и конфигов).
*   **Unit & Integration Tests:** `pytest -v --cov=aisearch --cov-report=term-missing` (целевое покрытие критической логики ядра — `chunker`, `sqlite_store`, `rag_pipeline`, `citation_verifier`, `lifecycle`, `cli` — не ниже 85%).
*   **CLI Smoke & E2E Scenario Check:** прогон команд `aisearch-cli --format json` (выбор тестовой папки с PDF/DOCX/XLSX/сканом -> индексация -> проверка `db summary` -> вопрос с известным ответом и «ловушечный» вопрос без ответа -> проверка `diagnose trace`), плюс запуск `pywebview`-окна с проверкой корректного завершения `llama-server.exe` при закрытии.

--------------------------------------------------------------------------------

*Drafted with EGM*
