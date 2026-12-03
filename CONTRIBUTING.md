# Правила внесения и документирования изменений (`CONTRIBUTING.md`)

Все текущие и последующие изменения в репозитории `Universal-framework-for-OCR-and-translation` (**im_Translator**) должны быть прослеживаемыми как в истории Git, так и в журнале [CHANGELOG.md](CHANGELOG.md).

---

## 1. Формат коммитов (Conventional Commits)

Используйте префикс типа изменения в заголовке коммита:
- `feat:` — новая функциональность (бэкенд, CLI-команда, опция пакета, элемент UI);
- `fix:` — исправление ошибки;
- `security:` — устранение уязвимости или усиление политики безопасности;
- `perf:` — оптимизация производительности или расхода памяти/VRAM;
- `docs:` — изменения документации и шаблонов;
- `test:` — добавление или обновление тестов;
- `ci:` / `chore:` — настройка CI/CD, зависимостей, сборочной инфраструктуры.

Пример:
```text
feat(recognition): add beam-search decoder for ONNX CTC models
```

---

## 2. Обязательное описание изменений в `CHANGELOG.md`

**Каждое** последующее изменение (в том же коммите или Pull Request) должно сопровождаться:
1. Краткой записью в соответствующей подсекции раздела **`## [Unreleased]`** файла [CHANGELOG.md](CHANGELOG.md):
   - `### Добавлено`
   - `### Изменено`
   - `### Исправлено`
   - `### Безопасность`
2. Указанием затронутых модулей/файлов и сути изменения (что именно изменилось для пользователя или API).
3. Обновлением релевантной документации ([README.md](README.md), [docs/architecture.md](docs/architecture.md), [docs/pack_guide.md](docs/pack_guide.md)), если поменялись CLI-флаги, формат `manifest.yaml` или API-эндпоинты.

---

## 3. Проверка перед публикацией изменений

Перед `git push` или открытием Pull Request обязательно выполните локальный прогон тестов:
```bash
pytest -v
```
Для проверки безопасности и регрессий добавляйте тесты в `tests/test_security_and_fixes.py` или тематический тестовый модуль.

---

## 4. Процедура выпуска новой версии (Release)

1. Перенесите накопленные пункты из `## [Unreleased]` в новую секцию `## [X.Y.Z] - YYYY-MM-DD` в [CHANGELOG.md](CHANGELOG.md) (оставив `## [Unreleased]` пустым шаблоном для следующих изменений) и обновите ссылки сравнения в конце файла.
2. Обновите номер версии в [pyproject.toml](pyproject.toml) и [src/im_translator/\_\_init\_\_.py](src/im_translator/__init__.py).
3. Сделайте релизный коммит, создайте аннотированный тег и отправьте их на GitHub:
   ```bash
   git add CHANGELOG.md pyproject.toml src/im_translator/__init__.py
   git commit -m "chore(release): vX.Y.Z"
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin main vX.Y.Z
   ```
   *(На основе `.github/release.yml` GitHub автоматически сгруппирует заметки релиза при создании GitHub Release по тегу `vX.Y.Z`.)*
