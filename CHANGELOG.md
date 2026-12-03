# Журнал изменений (`CHANGELOG.md`)

Все текущие и последующие изменения проекта **im_Translator** документируются в этом файле в соответствии со стандартами [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/) и [SemVer](https://semver.org/lang/ru/).

> **Правило ведения истории:** каждое новое изменение (коммит или Pull Request) фиксируется в разделе **`## [Unreleased]`**, а при выпуске новой версии переносится в секцию `## [X.Y.Z] - YYYY-MM-DD` с соответствующим Git-тегом `vX.Y.Z`. Подробный регламент — в [CONTRIBUTING.md](CONTRIBUTING.md).

---

## [Unreleased]

### Добавлено

### Изменено

### Исправлено

### Безопасность

---

## [0.2.0] - 2026-12-03

Комплексное обновление безопасности, стабильности, производительности и ML-пайплайна (коммиты `c6f0df1`..`2f1348a`).

### Безопасность
- **`S1` — Безопасная валидация и доверие для `postprocess.py` (`pack_loader.py`, `server.py`, `settings.py`):**
  - Валидатор `validate_pack()` больше не исполняет Python-код пакетов через `exec_module`, а использует статический AST-разбор (`_validate_postprocess_ast()`).
  - `load_pack(..., load_postprocess_code=False)` не запускает модули при листинге и инспекции пакетов в Web UI (`/api/packs`, `/api/packs/{pack_id}`), сохраняя путь `postprocess_module_path` для ленивой загрузки.
  - В `AppSettings` добавлены поля `trusted_pack_ids` (по умолчанию `["_example_demo", "mt_hl"]`) и `allow_unsafe_postprocess: bool = False`, предотвращающие запуск недоверенных модулей постобработки в `TranslationPipeline`.
- **`S2` — Защита от Path Traversal (`paths.py`, `pack_loader.py`, `renderer_sprites.py`, `renderer_font.py`, `server.py`):**
  - Введены `PACK_ID_RE`, `validate_pack_id()` и `safe_resolve_under()`, блокирующие абсолютные пути и выход за пределы каталога пакета (`is_relative_to`) в манифесте, `glyphs_meta.yaml`, шрифтах, `create_pack_from_templates()` и HTTP-эндпоинтах (`_resolve_pack_dir`, `/api/packs/validate`).
- **`S3` — Закрытие SSRF и утечки `llm_api_key` (`server.py`, `settings.py`, `index.html`):**
  - Добавлены `masked_dump()`, поддержка `IM_TRANSLATOR_LLM_API_KEY` (`effective_llm_api_key`), права `0o600` при сохранении `config.yaml` на POSIX и `type="password" autocomplete="off"` для `#set-llm-key` в Web UI.
  - В `POST /api/settings/test-llm` и `PUT /api/settings` внедрены `_validate_http_url()` (только `http`/`https`, блокировка link-local адресов и `169.254.169.254` / `metadata.google.internal`) и `_same_url_origin()` — сохранённый ключ больше не пересылается на сторонние URL.
- **`S4` — Защита от Stored/DOM XSS (`app.js`):**
  - Добавлено экранирование `escapeHtml()` для карточек пакетов и таблицы замечаний валидации; JSON манифеста выводится через `.textContent`, а превью кропов формируются безопасными DOM-узлами.
- **`S5` — Защита от CSRF и DNS Rebinding (`server.py`):**
  - Подключён `TrustedHostMiddleware` (`127.0.0.1`, `localhost`, `::1`, `[::1]`, `testserver`, расширяемый через `IM_TRANSLATOR_ALLOWED_HOSTS`) и проверка совпадения `Origin` и `Host` для изменяющих `/api/*` запросов.
- **`S6` — Лимиты против DoS / OOM (`server.py`):**
  - Ограничен размер загружаемых файлов (`MAX_UPLOAD_BYTES = 25 MB` → `413`), разрешение изображений (`MAX_IMAGE_PIXELS = 25_000_000` + перехват `DecompressionBombError` → `413`) и длина текста в `SynthPreviewRequest` (`min_length=1, max_length=500`).
- **`S7` — Безопасность скриптов, лаунчера и LLM-промптов (`build_mt_dataset.py`, `run_web_ui.bat`, `rag.py`, `pivot.py`):**
  - В `build_mt_dataset.py` жёсткий `/tmp/mt_hl_build` заменён на `tempfile.TemporaryDirectory`.
  - В `run_web_ui.bat` путь передаётся в WSL через `WSLENV=IM_TRANSLATOR_WIN_ROOT/p` без подстановки внутри `bash -lc`.
  - Входной OCR-текст в промптах `GlossaryRAG` и `PivotTranslator` изолирован тегами `<source_text>...</source_text>`.

### Добавлено
- **Кэширование моделей и переключение адаптеров (`B2`):**
  - Создан потокобезопасный `ModelManager` (`core/model_manager.py`) с `inference_lock`, кэширующий детекторы и распознаватели между запросами.
  - `VLMPeftRecognizer` хранит одну базовую VLM на модель и динамически переключает адаптеры языковых пакетов (`load_adapter` / `set_adapter` / `disable_adapter()`).
- **Тренеры и экспорт моделей:**
  - В `train_onnx_ocr.py` реализованы компактная архитектура `TinyCRNN`, CTC-обучение (`run_onnx_ocr_training`), оценка CER/WER через `jiwer` и экспорт в `.onnx` (`opset_version=17`, динамическая ширина) + CLI-команда `im-translator train-onnx`.
  - В `train_conlang_lora.py` реализован QLoRA causal-LM SFT тренер `run_conlang_lora_training()` (`[Source] → EN`) + CLI-команда `im-translator train-conlang`, а в `PivotTranslator` подключена маршрутизация `conlang_lora_path` на 1-м шаге перевода.
- **Декодирование ONNX OCR (`B8`):**
  - В `RecognitionConfig` добавлено поле `onnx_decoder: "ctc" | "autoregressive"`; в `OnnxOCRRecognizer` реализован `autoregressive_greedy_decode()` (для PARSeq) и поддержка динамической ширины входа.
- **Инфраструктура, лицензия, регламент изменений и тесты:**
  - Добавлены `LICENSE` (MIT), `.github/workflows/ci.yml` (Python 3.11 / 3.12 + проверка `CHANGELOG.md`), `CONTRIBUTING.md`, `.github/pull_request_template.md` и `.github/release.yml`.
  - В репозиторий включены 26 PNG-спрайтов демо-пакета `_example_demo` (убраны из `.gitignore`) и автогенерация в `tests/conftest.py`.
  - Добавлен регрессионный набор `tests/test_security_and_fixes.py` (46/46 проходящих тестов в `pytest`).

### Исправлено
- **`B1`, `B7`, `B11` — Совместимость по железу, зависимости и схемы:**
  - В `train_vlm_lora.py` исправлен `AttributeError` (`pack.root_dir` → `pack.path`), добавлены проверка `torch.cuda.is_bf16_supported()` (fallback на `fp16`), вызов `prepare_model_for_kbit_training()`, опциональный `cuda_memory_fraction`, удалён `torch.cuda.empty_cache()` на каждом шаге оптимизатора; в `vlm_peft.py` добавлена поддержка `mps` и `torch.inference_mode()`.
  - В `pyproject.toml` добавлены `bitsandbytes>=0.45`, `onnx>=1.16`, `ruff>=0.8`, `mypy>=1.13`.
  - Во все схемы конфигов добавлен `ConfigDict(extra="forbid")`; в `benchmark_detectors_248.py` и `run_mt_hl_e2e_ocr.py` исправлено `DetectionConfig(default_detector=...)`; починен `tests/test_paths_windows_wsl.py`.
- **`B3`, `B10` — Неблокирующий сервер и Web UI:**
  - Тяжёлые синхронные вызовы в `/api/detect` и `/api/pipeline/run` вынесены в `starlette.concurrency.run_in_threadpool`; объект `app` в `server.py` инициализируется лениво через `__getattr__` (`factory=True` в `cli/main.py`); `configure_runtime_caches(overwrite=True)` сбрасывает кэш при смене настроек.
  - В `app.js` проброшены `granularity` и пороги детектора в `/api/pipeline/run`, обновляется лента кропов, клик по перекрывающимся полигонам переключает только верхний регион, устранена утечка `URL.createObjectURL`.
- **`B5` — Постобработка и числительные `mt_hl`:**
  - `RegionResult` и `PipelineResult` сохраняют `original_script`, `postprocess_metadata` и `postprocess_notes`; `decoder_notes` передаются в `GlossaryRAG` (`## Decoder Notes`).
  - В `build_mt_dataset.py` исправлены баскские токены числительных (`kk` → `rr`, `wwww` → `ffff`, `zzz` → `bbb`, `ww` → `ff`, `gg` → `vv`).
- **`B4`, `B6`, `B9` — Синтетика, RTL-диакритика и RAG/Pivot:**
  - В `augmentations.py` холст автоматически расширяется под повёрнутые/наклонённые углы (`new_w × new_h`), окклюзия сделана полупрозрачной (50%); в `dewarp.py` минимальный размер кропа повышен до `2×2`.
  - В `renderer_sprites.py` внедрена графемная кластеризация `_cluster_line()`, сохраняющая привязку `is_combining` диакритики в `RTL`.
  - В `rag.py` добавлена поддержка символов Private Use Area (`\uE000-\uF8FF`), поиск фраз по границам слов и порог префикса ≥ 70%; в `pivot.py` убран `.replace("English", ...)` (добавлен `build_translation_messages`) и на шаг 2 пивота проброшены `PROPER_NOUN`-термины.

---

## [0.1.0] - 2026-11-22

Начальный релиз Phase 1 (коммиты `af07019`..`4cb8183`).

### Добавлено
- Модульный пайплайн `Detect → Dewarp → Recognize → [Postprocess] → Pivot Translate`.
- Архитектура Language Packs (`manifest.yaml`, `glyphs_meta.yaml`, `postprocess.py`, `glossary.json`, `grammar.md`), шаблоны в `docs/templates/` и пакеты `_example_demo` и `mt_hl`.
- Детекторы `CRAFT` и `DBNet++` (ONNX Runtime) + `contour fallback` и геометрическое выпрямление/сортировка (`ltr` / `rtl` / `ttb`).
- Бэкенды распознавания `onnx_ocr`, `vlm_peft` (`Qwen2.5-VL-3B-Instruct` + LoRA) и `vlm_llamacpp`.
- Двойной генератор синтетики (`sprites` и `font`) с реалистичными аугментациями.
- QLoRA обучение `Qwen2.5-VL` (`train_vlm_lora.py`), `GlossaryRAG` + двухшаговый `PivotTranslator`, FastAPI Web UI, Typer CLI и кроссплатформенные пути Windows ↔ WSL2.

[Unreleased]: https://github.com/dsv-lt/Universal-framework-for-OCR-and-translation/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/dsv-lt/Universal-framework-for-OCR-and-translation/compare/4cb8183...v0.2.0
[0.1.0]: https://github.com/dsv-lt/Universal-framework-for-OCR-and-translation/commits/4cb8183
