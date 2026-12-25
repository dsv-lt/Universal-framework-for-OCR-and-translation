# Отчёт по аудиту и архитектуре `im_Translator`

Документ фиксирует архитектуру и поток данных фреймворка `im_Translator`, полный реестр дефектов и уязвимостей, устранённых в текущей серии правок (`Unreleased`), структуру регрессионного тестирования и порядок раздельного запуска в минимальном CI и полном ML-окружении.

---

## 1. Архитектура и поток данных

### 1.1. Основной пайплайн инференса

Точка оркестрации — `TranslationPipeline` (`src/im_translator/core/pipeline.py`). Обработка изображения разделена на независимые стадии:

```text
[Изображение (H, W, C)]
   │
   ▼  1. Detect (`detect_only`)
   │     CRAFTDetector / DBNetDetector (ONNX Runtime)
   │     либо detect_contours_fallback (при demo_contour_fallback=True)
   │     -> group_and_sort_regions (ltr / rtl / ttb, line / block)
   │
   ▼  2. Dewarp (`dewarp_polygon`)
   │     order_polygon_points -> перспективное выпрямление (cv2.warpPerspective)
   │     с ограничением выходного разрешения (max_dim <= 4096) и pad <= 128
   │
   ▼  3. Recognize (`ModelManager.get_recognizer`)
   │     onnx_ocr (CTC / autoregressive greedy decode)
   │     vlm_peft (единая базовая VLM + сменный LoRA-адаптер)
   │     vlm_llamacpp (внешний OpenAI-совместимый сервер; без удержания inference_lock)
   │
   ├─► 4. Postprocess (опционально)
   │     packs/<pack_id>/postprocess.py: transform(raw_text, context=None) -> dict
   │     Выполняется только при включённом флаге и наличии pack_id в trusted_pack_ids
   │     (либо allow_unsafe_postprocess=True). Загрузка ленивая под RLock,
   │     статическая валидация в validate_pack() выполняется через AST без exec_module.
   │
   ▼  5. Pivot Translate (`PivotTranslator` + `GlossaryRAG` + `OpenAICompatibleClient`)
         Шаг 1: Source / Postprocessed -> EN (glossary.json + grammar.md + decoder_notes;
                при заданном conlang_lora_path используется указанная модель)
         Шаг 2: EN -> Target (пропускается, если target_lang == "en" или pivot_via_en=False;
                в системный промпт передаются PROPER_NOUN-совпадения)
```

Все входные OCR-тексты на шагах 1 и 2 оборачиваются в `<source_text>...</source_text>` после экранирования встроенных тегов через `sanitize_source_tag_content()`.

### 1.2. Двойной рендерер синтетики

Генерация обучающих изображений (`src/im_translator/synth/`) поддерживает два бэкенда под общим параметром `script.renderer`:

- **`sprites` (`renderer_sprites.py`):** папка `glyphs/` с прозрачными RGBA PNG-спрайтами и описанием `glyphs_meta.yaml`. Поддерживаются несколько вариантов одного символа, `baseline_offset`, `scale`, `advance_ratio`, графемная кластеризация `_cluster_line()` для сохранения привязки диакритики (`is_combining` / `unicodedata.combining`) в `LTR`, `RTL` и `TTB` (с учётом `anchor: top | bottom | center` и `anchor_offset`), а также кэширование исходных и масштабированных спрайтов (`_cache` и `_resized_cache`).
- **`font` (`renderer_font.py`):** векторные шрифты `.ttf` / `.otf` с поддержкой кернинга, лигатур и направлений письма средствами Pillow / `libraqm`.

Генератор датасетов (`generator.py`) принимает режимы `mode="line"` и `mode="block"` и применяет аугментации (`augmentations.py`): зачёркивания (до геометрической деформации), поворот, сдвиг, перспективу, окклюзию, размытие и шумовые фоны (`clean`, `parchment`, `dark_leather`, `noisy_paper`).

### 1.3. Пайплайны обучения

В `src/im_translator/training/` реализованы три независимых тренера с ленивым импортом тяжёлых ML-библиотек:

1. **`train_onnx_ocr.py` (`im-translator train-onnx`):** обучение компактной модели `TinyCRNN` (CNN + BiLSTM + `CTCLoss`) по `labels.jsonl` или каталогу датасета, опциональный подсчёт CER/WER через `jiwer` и экспорт в `.onnx` (`opset_version=17`, динамическая ширина).
2. **`train_vlm_lora.py` (`im-translator train-vlm`):** QLoRA fine-tuning `Qwen2.5-VL` (`prepare_model_for_kbit_training`, автовыбор `bf16`/`fp16`, опциональный `cuda_memory_fraction`).
3. **`train_conlang_lora.py` (`im-translator train-conlang`):** QLoRA causal-LM SFT (`[Source] -> EN`) с форматированием системных промптов через `GlossaryRAG`.

### 1.4. Кроссплатформенный слой путей Windows <-> WSL2

Модуль `src/im_translator/core/paths.py` обеспечивает единообразную работу в Windows, WSL2 и нативном POSIX:

- `is_wsl()` — определение WSL/WSL2 по `os.name`, `WSL_DISTRO_NAME`, `WSL_INTEROP`, `platform.release()` и `/proc/version` (`lru_cache(maxsize=1)`).
- `win_to_wsl_path()` / `wsl_to_win_path()` — двусторонняя конвертация `D:\ai\packs` <-> `/mnt/d/ai/packs` (включая корневой путь диска `D:`).
- `normalize_user_path()` — приведение пользовательского пути к разрешённому локальному `Path` с учётом `base_dir` и текущего окружения.
- `format_display_path()` — отображение путей в формате `D:\...` в Windows и WSL2.
- `validate_pack_id()` и `safe_resolve_under()` — ограничение идентификаторов пакетов шаблоном `^[a-z0-9_-]+$` и проверка `resolved.is_relative_to(root)` против Path Traversal.
- `validate_llm_http_url()` — единая проверка HTTP/HTTPS URL для LLM/VLM-эндпоинтов против SSRF и обращений к metadata-сервисам.

---

## 2. Реестр найденных дефектов, уязвимостей и исправлений

### Группа 1. Схемы и строгая валидация

| Модуль | Первопричина / риск | Исправление |
| :--- | :--- | :--- |
| `src/im_translator/core/schemas.py` | В `PackManifest`, `GlyphsMetaConfig`, `GlyphMetaEntry` и `GlossaryEntry` отсутствовал `ConfigDict(extra="forbid")` (в отличие от `ScriptConfig`, `DetectionConfig`, `RecognitionConfig`, `PostprocessConfig`, `TranslationConfig`, `AugmentationConfig`). Опечатки вроде `class` вместо `language_class` или `detector` вместо `default_detector` молча игнорировались. | Добавлен `model_config = ConfigDict(extra="forbid")` во все четыре схемы. |
| `src/im_translator/core/schemas.py` | `DetectedRegion.polygon` принимал нечисловые по смыслу значения `NaN`, `inf`, `-inf`, приводившие к ошибкам или непредсказуемому поведению в `cv2.minAreaRect` и `cv2.warpPerspective`. | Добавлен `@field_validator("polygon")` (`validate_finite_polygon`), проверяющий `math.isfinite(x) and math.isfinite(y)` для каждой вершины. |

### Группа 2. Безопасность SSRF, CSRF и DoS

| Модуль | Первопричина / риск | Исправление |
| :--- | :--- | :--- |
| `src/im_translator/core/paths.py`, `src/im_translator/app/server.py`, `src/im_translator/core/pipeline.py`, `src/im_translator/translation/client.py`, `src/im_translator/recognition/vlm_llamacpp.py` | Локальная проверка URL в `server.py` пропускала обходы SSRF: IPv6-mapped IPv4 (`::ffff:169.254.169.254`), AWS IPv6 metadata (`fd00:ec2::254`), Alibaba metadata (`100.100.100.200`), `metadata.azure.internal`, `instance-data`, FQDN с завершающей точкой (`metadata.google.internal.`), unspecified (`0.0.0.0`, `::`), multicast, встроенные `username:password`, CRLF и некорректные `%`-зоны. Проверка не вызывалась централизованно в `pipeline.py`, `client.py` и `vlm_llamacpp.py`. | Введена и экспортирована `validate_llm_http_url(url)` в `core/paths.py`. Отклоняются CRLF/пустые строки, схемы кроме `http`/`https`, учётные данные в URL, некорректный `%` в hostname, нормализованные хосты из `_BLOCKED_METADATA_HOSTS` (`rstrip(".")`), а также IP с учётом распаковки `ipv4_mapped`: `is_link_local`, `is_unspecified`, `is_multicast`, `169.254.169.254`, `100.100.100.200`, `fd00:ec2::254`. Локальные (`127.0.0.1`, `::1`, `localhost`) и приватные LAN-адреса остаются разрешёнными. Проверка подключена в `server.py` (`_validate_http_url`), `pipeline.py` (`_get_llm_client`), `client.py` (`health_check`, `chat_completion`) и `vlm_llamacpp.py` (`recognize`). |
| `src/im_translator/app/server.py` | Middleware `verify_same_origin` для изменяющих `/api/*` запросов не проверял `Sec-Fetch-Site`, пропускал `Origin: null` и пустой `netloc`, а при отсутствии `Origin` не проверял `Referer`. | Запросы отклоняются с HTTP `403`, если `sec-fetch-site == "cross-site"`, если присутствует `Origin` со значением `null`, пустым `netloc` или несовпадающим с `Host`, либо (при отсутствии `Origin`) если присутствует `Referer` с пустым или несовпадающим `netloc`. |
| `src/im_translator/app/server.py` | `POST /api/pipeline/run` принимал неограниченное число элементов в `regions_json`, а также не проверял явно, что разобранный JSON является списком перед валидацией. | Добавлена константа `MAX_REGIONS = 500`. При невалидном JSON, не-массиве или `len(parsed) > MAX_REGIONS` возвращается HTTP `400`. |
| `src/im_translator/detection/dewarp.py` | Вредоносные или ошибочные полигоны с координатами далеко за пределами изображения могли привести к выделению гигабайтных буферов в `cv2.warpPerspective`. | Добавлена проверка входного массива на непустоту и `ndim in (2, 3)`. Выходной размер `dewarp_polygon` ограничивается `max_dim = max(64, min(max(w_img, h_img) * 2, 4096))` с пропорциональным масштабированием `dst_w`/`dst_h`; `padding` зажимается в `[0, 128]`. |

### Группа 3. Настройки, кэш `ModelManager` и потокобезопасная загрузка `postprocess.py`

| Модуль | Первопричина / риск | Исправление |
| :--- | :--- | :--- |
| `src/im_translator/app/server.py` | `PUT /api/settings` принимал полную модель `AppSettings`: сохранение формы из Web UI сбрасывало `allow_unsafe_postprocess` и `trusted_pack_ids` в значения по умолчанию. Кэш `model_manager` не сбрасывался при смене `llm_base_url`, `llm_model` или `effective_llm_api_key`. | Добавлена модель `SettingsUpdateRequest` с `ConfigDict(extra="forbid")` и опциональными `allow_unsafe_postprocess: Optional[bool] = None`, `trusted_pack_ids: Optional[list[str]] = None`. При `None` сохраняются текущие значения из `cur`. Сброс `application.state.model_manager.clear()` выполняется при изменении любого поля из `(models_dir, device, llm_base_url, llm_model, effective_llm_api_key)`. |
| `src/im_translator/core/settings.py` | `load_settings()` молча возвращал дефолтный `AppSettings()`, если файл содержал не-словарь; ошибки `yaml.YAMLError` и `ValidationError` не оборачивались в понятный `ValueError`. | При `raw is None` или отсутствии файла по-прежнему возвращается `AppSettings()`. Ошибки `yaml.YAMLError` и `ValidationError` (включая не-словарь) теперь поднимают `ValueError(f"Invalid settings file '{path}': {exc}")`. |
| `src/im_translator/core/model_manager.py` | Ключ кэша `_recognizers` состоял из 5 элементов и не учитывал `effective_llm_api_key`, из-за чего смена API-ключа возвращала устаревший экземпляр распознавателя. | Ключ кэша расширен до 6-кортежа `(backend, models_path, device, llm_base_url, llm_model, effective_llm_api_key)` с резервным поиском по legacy 5-кортежу `key[:5]` для обратной совместимости с тестами, заполняющими `_recognizers` напрямую. |
| `src/im_translator/core/pipeline.py` | `self.model_manager.inference_lock` удерживался на время сетевого HTTP-запроса к удалённому `vlm_llamacpp`, блокируя локальную детекцию и инференс для параллельных запросов. | Блокировка `inference_lock` вокруг `recognizer.recognize()` теперь берётся только при `rec_backend != RecognizerBackend.VLM_LLAMACPP`. |
| `src/im_translator/core/pack_loader.py` | Ленивая загрузка `postprocess.py` в `LoadedPack.apply_postprocess()` не имела блокировки; `_load_postprocess_fn()` не регистрировал модуль в `sys.modules` до `exec_module`, что ломало `@dataclass` совместно с `from __future__ import annotations` на Python 3.11/3.12; AST-валидатор проверял только `total_pos_args < 1`, пропуская несовместимые сигнатуры вида `def transform(a)` или `def transform(a, b, c)` или с обязательным keyword-only аргументом. | В `LoadedPack` добавлен `_postprocess_lock: threading.RLock` с двойной проверкой `self.postprocess_fn is None`. В `_load_postprocess_fn()` выполняется `sys.modules[spec.name] = module` до `exec_module` и `sys.modules.pop(spec.name, None)` при исключении `BaseException` или отсутствии callable `transform`. В `_validate_postprocess_ast()` проверяется условие `(total_pos_args >= 2 or vararg is not None) and required_pos_args <= 2 and not has_required_kwonly`. |

### Группа 4. Детекция, геометрия и OCR/VLM

| Модуль | Первопричина / риск | Исправление |
| :--- | :--- | :--- |
| `src/im_translator/detection/craft.py`, `src/im_translator/detection/dbnet.py` | `CRAFTDetector` и `DBNetDetector` не нормализовали grayscale / 1- / 4-канальные / пустые массивы и не поддерживали 3D-выходы CRAFT без батч-измерения. | Добавлен helper `_ensure_rgb_uint8(image)` в `craft.py`, проверяющий непустой `np.ndarray` (`ndim in (2, 3)`, 1/3/4 канала) и возвращающий непрерывный `(H, W, 3) uint8`. Helper вызывается в `preprocess()` и `detect()` обоих детекторов. `CRAFTDetector.detect()` теперь принимает 4D `(1, H, W, 2)` / `(1, 2, H, W)` и 3D `(H, W, 2)` / `(2, H, W)`. |
| `src/im_translator/detection/dewarp.py` | `order_polygon_points()` не проверял конечность координат до `cv2.minAreaRect`. `_merge_horizontal_line()` и `_merge_vertical_column()` могли слить отключённый (`enabled=False`) регион с включённым. `group_and_sort_regions()` сравнивал кандидатов только с первым элементом `col[0]`/`line[0]`, что искажало группировку на длинных наклонных строках/колонках. `detect_contours_fallback()` не проверял пустой вход, не поддерживал RGBA/1-канальные массивы и не находил светлый текст на тёмном фоне (`DARK_LEATHER`, тёмные диалоговые окна). | В `order_polygon_points()` добавлена проверка `np.all(np.isfinite(pts_arr))`. В слиянии фрагментов добавлено условие `prev.enabled == current.enabled`. В `group_and_sort_regions()` границы `col_x1`/`col_x2` и `line_y1`/`line_y2` вычисляются как среднее по всем элементам текущей колонки/строки. В `detect_contours_fallback()` добавлены защита от пустого изображения, преобразование 4-канального RGBA и 1-канального ввода, а также автоинверсия размытого grayscale при `float(np.median(blur)) < 110.0`. |
| `src/im_translator/recognition/registry.py` | В `VLMLlamaCppRecognizer` передавался сырой `settings.llm_api_key` вместо `settings.effective_llm_api_key`, из-за чего переменная окружения `IM_TRANSLATOR_LLM_API_KEY` игнорировалась. | Заменено на `api_key=settings.effective_llm_api_key`. |
| `src/im_translator/recognition/onnx_ocr.py` | `crop_to_png_base64()` не обрабатывал пустые и 2D/1/4-канальные кропы. `preprocess_crop()` не принимал высоту/максимальную ширину входа конкретной ONNX-модели и не нормализовал канальность входа. В `ctc_greedy_decode()` и `autoregressive_greedy_decode()` сдвиг `idx - 1` применялся только при `blank_idx == 0` / `eos_idx == 0`. | В `crop_to_png_base64()` добавлены проверка пустого кропа и приведение 2D/1/3/4 каналов к RGB PNG. `preprocess_crop()` проверяет непустой кроп, приводит каналы к целевым `1` или `3` и принимает `target_height`, `target_max_width`. В `recognize()` параметры `channels`, `target_h`, `dynamic_width`, `target_w` извлекаются из `input_meta.shape`. В обоих декодерах формула заменена на `char_pos = idx - 1 if idx > blank_idx else idx` (и аналогично для `eos_idx`). |
| `src/im_translator/recognition/vlm_llamacpp.py`, `src/im_translator/translation/client.py` | При `choices=[]`, не-словарном `choices[0]`, `message=None`, `content=None` или `content` в виде списка частей (`[{"type": "text", "text": "..."}]`) парсеры падали с `AttributeError`/`KeyError`/`IndexError` или возвращали строку `"None"`. | Добавлена безопасная проверка `choices` и извлечение `content`: `None -> ""`, `list -> "".join(...)` по словарным элементам (в `client.py` также защита от `part.get("text") is None`), иначе `str(content).strip()`. |
| `src/im_translator/recognition/vlm_peft.py` | Отсутствие `transformers` или `torch` при вызове `_load_processor()` / `recognize()` приводило к сырому `ModuleNotFoundError` без инструкции по установке. | Импорты `AutoProcessor` и `torch` обёрнуты в `try/except ImportError` с сообщением `pip install 'im-translator[vlm]'`. |

### Группа 5. Синтетика, тренеры и перевод

| Модуль | Первопричина / риск | Исправление |
| :--- | :--- | :--- |
| `src/im_translator/synth/augmentations.py` | На малых холстах глифов вызовы `gen.integers(low, high)` для линии зачёркивания падали при `low >= high`; перспективное искажение запускалось на изображениях меньше `4x4`. | Диапазоны `y1`, `y2`, `x1`, `x2` и `thickness` в блоке `strikethrough_prob` ограничены так, чтобы `low < high` выполнялось для любых `h >= 1, w >= 1`. Перспективный warp выполняется при `cfg.perspective_strength > 0.005 and new_w >= 4 and new_h >= 4`. |
| `src/im_translator/synth/generator.py` | Недопустимое значение `mode` в `generate_dataset()` не отклонялось на входе. | Добавлена проверка `if mode not in ("line", "block"): raise ValueError(...)`. |
| `src/im_translator/synth/renderer_sprites.py` | Повторное масштабирование одинаковых PNG-спрайтов выполнялось на каждой генерации строки. В ветке `WritingDirection.TTB` комбинируемые знаки не учитывали `unicodedata.combining(ch)` и `entry.anchor` (`top`/`bottom`/`center`), смещаясь относительно базового глифа. | Добавлен кэш `_resized_cache` с ключом `(rel_file, target_w, target_h)`. Ветка `TTB` (и проверка `is_comb` в `LTR`/`RTL`) приведена к единой логике с поддержкой `unicodedata.combining(ch) > 0`, `entry.anchor` и горизонтальным центрированием диакритики по базовому глифу. |
| `src/im_translator/training/train_onnx_ocr.py`, `src/im_translator/training/train_vlm_lora.py`, `src/im_translator/training/train_conlang_lora.py`, `src/im_translator/app/server.py` | `prepare_onnx_ocr_training()` и `prepare_vlm_lora_training()` не поддерживали каталог в `dataset_path`. Битый JSONL или не-UTF-8 файлы приводили к необработанным исключениям (включая HTTP `500` в `/api/train/plan`). В `train_vlm_lora.py` отсутствовали `validate_pack_id()` и `safe_resolve_under()`. В `train_onnx_ocr.py` не учитывался флаг `case_sensitive=False` (пропускались заглавные буквы), не контролировалась необходимая длина CTC-последовательности относительно `max_width // 4`, а при `export_onnx=True` вызов `model.to("cpu")` ломал последующую валидацию на CUDA (`RuntimeError` по несовпадению устройств тензора и весов). Отсутствие `torch`/`peft`/`transformers`/`jiwer` не сопровождалось подсказкой по установке. | Добавлено разрешение каталога датасета (`_resolve_ocr_jsonl` / `_resolve_jsonl_path`), строгий разбор JSONL с перехватом `(json.JSONDecodeError, UnicodeDecodeError)` -> `ValueError` и подсчётом только валидных записей-словарей со строковым `image`. В `/api/train/plan` добавлен перехват `(ValueError, json.JSONDecodeError, UnicodeDecodeError)` -> HTTP `400`. В `train_vlm_lora.py` добавлены `validate_pack_id()` и `safe_resolve_under()` в `prepare_vlm_lora_training()` и `run_vlm_lora_training()`. В `train_onnx_ocr.py` добавлены `case_sensitive`-фолбэк при маппинге символов, `_ctc_required_frames()` с ограничением длины `targets` под `max_time_steps = max(1, config.max_width // 4)`, симметричная обрезка эталонной строки для валидации, вычисление `val_device = next(model.parameters()).device` перед валидацией после ONNX-экспорта и явные `ImportError` для `torch` и `jiwer`. Аналогичные `ImportError` добавлены в `train_vlm_lora.py` и `train_conlang_lora.py`. |
| `src/im_translator/translation/rag.py`, `src/im_translator/translation/pivot.py` | Распознанный текст, содержащий `<source_text>` или `</source_text>`, мог разорвать границу блока пользовательских данных в промпте. В `GlossaryRAG._contains_phrase()` многословные фразы искались только с одиночным пробелом `" "` и стандартным `\w`, что ломало поиск по многострочному тексту и по символам Private Use Area (`\uE000-\uF8FF`). | Реализована и экспортирована функция `sanitize_source_tag_content()` (регистронезависимая замена тегов `<source_text ...>` и `</source_text>` на `<source_text_escaped>` / `</source_text_escaped>`), применённая в `GlossaryRAG.build_translation_messages()` и `PivotTranslator.translate()` (шаг 2). В `_contains_phrase()` слова соединяются через `\s+`, границы заданы как `(?<![\w\uE000-\uF8FF])...(?![\w\uE000-\uF8FF])`, а условие многословности заменено на `len(x.split()) > 1`. |
| `packs/mt_hl/postprocess.py` | Поиск кандидатов в римские числительные срабатывал только на повторяющихся буквах или полностью верхнем регистре, из-за чего валидные записи в смешанном/нижнем регистре вроде `jkr` (`[HL] srk`, `61 (LXI)`) и `rk` (`[HL] kr`, `9 (IX)`) пропускались. | Добавлено регулярное выражение `_VALID_ROMAN_RE = re.compile(r"^M{0,4}(CM|CD|D?C{0,4})(XC|XL|L?X{0,4})(IX|IV|V?I{0,4})$")`, множество `_COMMON_NON_NUMERAL_BASQ` расширено значением `"zer"`. Эмитируются подсказки при `is_repeated or is_all_upper_numeral or is_valid_roman`. Подтверждённые результаты: `jkr -> srk = 61 (LXI)`, `rk -> kr = 9 (IX)`, `rrr -> kkk = 3 (III)`; для `ere`, `bere`, `erre`, `zer` ложные срабатывания отсутствуют. |

### Группа 6. Web UI, CLI и CI

| Модуль | Первопричина / риск | Исправление |
| :--- | :--- | :--- |
| `src/im_translator/app/static/app.js` | Часть обработчиков `fetch` не проверяла `res.ok`, из-за чего HTTP `4xx`/`5xx` обрабатывались как успешный ответ (например, при сохранении настроек или построении плана обучения). | Добавлены проверки `if (!res.ok) return;` в `refreshCapabilities`, `refreshPacks`, `inspectPack` и `loadSettingsUI`, вывод ошибки в `#train-plan-out` для `btn-train-plan` и вызов `showBanner(..., "error")` при ошибке сохранения в `settings-form`. |
| `src/im_translator/cli/main.py` | Команды `synth-preview`, `synth-generate` и `infer` конструировали путь `target_packs / pack_id` без `validate_pack_id()`/`safe_resolve_under()`; невалидные `--mode`, отсутствующий `corpus_file` и ошибки открытия/обработки изображения выводили полный traceback. | Добавлен helper `_load_cli_pack(packs_dir, pack_id)` с `validate_pack_id()`, `safe_resolve_under()` и чистым выходом `typer.Exit(code=1)` при `(ValueError, FileNotFoundError)`. В `synth_generate` добавлены проверка `mode in ("line", "block")` и перехват `(FileNotFoundError, OSError, UnicodeDecodeError)` для `corpus_file`; в `infer_cmd` добавлен перехват `(FileNotFoundError, OSError, ValueError)`. |
| `tests/test_security_and_fixes.py` | В тесте `test_b8_autoregressive_decoder_and_tiny_crnn_trainer` вместе с лёгкой проверкой `autoregressive_greedy_decode()` / `ctc_greedy_decode()` безусловно вызывался `run_onnx_ocr_training()`, требующий `torch`. В минимальном CI (`pip install -e ".[dev]"`) это приводило к падению. | Реализовано ветвление по `importlib.util.find_spec("torch")`: при отсутствии `torch` проверяются `prepare_onnx_ocr_training()` (`ready is False`, `"torch" in missing_dependencies`) и `ImportError` от `run_onnx_ocr_training()` с подсказкой `im-translator`; при наличии `torch` выполняется реальное обучение `TinyCRNN`. |

---

## 3. Тестирование и разделение окружений

### 3.1. Набор автотестов

Репозиторий содержит модульные и интеграционные тесты в `tests/`:

- `test_app_api.py` — REST API FastAPI и Web UI.
- `test_detection_dewarp.py` — геометрия, группировка, `dewarp_polygon`, `detect_contours_fallback`.
- `test_e2e_and_imports.py` — сквозные сценарии и проверка ленивых импортов.
- `test_pack_validation.py` — схема `manifest.yaml`, AST-проверка `postprocess.py`, спрайты/шрифты.
- `test_paths_windows_wsl.py` — конвертация путей Windows <-> WSL2.
- `test_security_and_fixes.py` — регрессии безопасности и фиксы `S1`–`S7`, `B1`–`B11`.
- `test_synth.py` — рендереры синтетики и аугментации.
- `test_translation_rag.py` — `GlossaryRAG` и `PivotTranslator`.
- `test_failure_points_and_regressions.py` — целевой набор проверок точек отказа для всех шести групп исправлений (строгие схемы, SSRF/CSRF/DoS, сохранение настроек и кэш `ModelManager`, потокобезопасная загрузка `postprocess.py`, нормализация изображений и автоинверсия тёмного фона, произвольные `blank_idx`/`eos_idx`, безопасный парсинг ответов LLM/VLM, границы аугментаций и `TTB`-диакритика, JSONL/CTC-валидация тренеров, санитизация `<source_text>` и многострочный PUA-поиск в RAG, римские числительные `mt_hl`, обработка ошибок в CLI).

### 3.2. Разделение на минимальный CI и полный ML-стек

1. **Минимальный CI** (`.github/workflows/ci.yml`, Python 3.11 и 3.12):
   - Устанавливается командой `pip install -e ".[dev]"`.
   - Проверяет наличие заголовка `## [Unreleased]` в `CHANGELOG.md` и запускает `pytest -v`.
   - Не требует `torch`, `onnx`, `onnxruntime`, `transformers`, `peft`, `datasets`, `bitsandbytes`, `jiwer`. Все тяжёлые импорты остаются ленивыми внутри функций и методов.
2. **Полный ML-стек** (локальная разработка и обучение):
   - ONNX-инференс и экспорт: `pip install -e ".[onnx]"` (`onnx`, `onnxruntime`).
   - VLM-инференс и обучение LoRA / TinyCRNN: `pip install -e ".[vlm,train]"` (`torch`, `transformers`, `peft`, `accelerate`, `bitsandbytes`, `onnx`, `datasets`, `jiwer`, `tensorboard`).

---

## 4. Установка и запуск

```bash
# 1. Базовое окружение (CLI, Web UI, синтетика, RAG, валидатор, тесты)
uv venv ~/.venvs/im_translator --python 3.12
source ~/.venvs/im_translator/bin/activate
uv pip install -e ".[dev]"

# 2. Опциональные ML-расширения
# uv pip install -e ".[onnx]"          # CRAFT / DBNet++ / ONNX OCR
# uv pip install -e ".[vlm,train]"     # PyTorch + Transformers + PEFT + jiwer + ONNX

# 3. Линтер и тесты
ruff check src packs/mt_hl/postprocess.py
pytest -v

# 4. CLI
im-translator list-packs
im-translator validate-pack packs/_example_demo
im-translator init-pack my_lang --name "My Language" --class conlang --renderer sprites
im-translator synth-preview _example_demo "hello world" -o preview.png
im-translator synth-generate _example_demo datasets/_example_demo --num-samples 20 --mode line
im-translator infer _example_demo sample.png --demo-contour-fallback --skip-translation

# 5. Web UI и REST API (http://127.0.0.1:8000)
im-translator serve --host 127.0.0.1 --port 8000
```
