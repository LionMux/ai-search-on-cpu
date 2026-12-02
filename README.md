# AI Search on CPU

Локальный десктопный и CLI RAG-ассистент для Windows (CPU-only, без GPU и PyTorch) с поддержкой русского и английского языков, постраничным кириллическим OCR, калиброванным `Abstention Gate` и детерминированной проверкой цитат.

## Ключевые особенности

- **100% локально на CPU Windows:** `Gemma 4 E4B` / `E2B` (LLM) + `EmbeddingGemma 2` (`Q8_0`, запрет `FP16`) через управляемый `llama-server.exe`.
- **Автоматический кириллический OCR:** `PyMuPDF` для текстовых страниц PDF + `RapidOCR` (`PP-OCRv6 Cyrillic ONNX`) в изолированном процессе `ProcessPoolExecutor(max_workers=1)` для сканов и изображений.
- **Двухслойное хранилище SQLite:** кэш канонического текста (`canonical_blocks`) отделён от версионированного векторного индекса (`sqlite-vec` + `FTS5` с `snowballstemmer`), поэтому смена эмбеддера не требует повторного OCR.
- **Защита от галлюцинаций:** гибридный RRF-поиск с SQL pre-filtering, калиброванный `Abstention Gate`, дословный extractive-фолбэк и `CitationVerifier`.
- **Два равноправных клиента:** минималистичное окно `pywebview` (WebView2 + локальный FastAPI/SSE) и модульный Headless CLI (`aisearch-cli`).

## Установка (Windows, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

## Подготовка бинарников и моделей

1. Поместите `llama-server.exe` и сопутствующие DLL в `data/bin/` (или `%LOCALAPPDATA%\AISearchCPU\bin\`, либо добавьте в `PATH`).
2. Модели можно скачать через встроенный менеджер моделей (пресеты или URL Hugging Face) либо положить в:
   - `data/models/llm/` (например, `gemma-4-E4B-it-Q4_K_M.gguf`)
   - `data/models/embeddings/` (например, `embeddinggemma-2-Q8_0.gguf`)
   - `data/models/ocr/` (кириллические веса `PP-OCRv6_medium_rec_cyrillic_onnx/inference.onnx`)

## Использование Headless CLI

```powershell
aisearch-cli --workspace global --format json sources list
aisearch-cli --workspace global --format table sources index
aisearch-cli --workspace global --format json ask "Какой срок действия договора?"
aisearch-cli --workspace global --format json db summary
aisearch-cli --workspace global --format json diagnose trace <trace_id>
```

## Запуск Desktop UI

```powershell
python -m aisearch.ui.desktop
```

## Тестирование и проверки качества

```powershell
ruff check src tests
mypy src
pytest -v --cov=aisearch --cov-report=term-missing
```
