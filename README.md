# Urusov

Автор: Чуфистов Георгий (@asitcomes), студент 1-ого курса AI Talent Hub

# Тема проекта

Интеллектуальный помощник по юридическим вопросам Urusov.

# Бизнес-цель

Создать автоматизиированную систему, способную проводить юридические консультации в любое время суток, что позволит:
- Обеспечить доступ к юридической информации 24/7
- Снизить затраты на содержание штата консультантов
- Повысить скорость получения ответов на типовые вопросы

# Структура проекта

Код приложения находится в [urusov/](urusov/). В [evaluation/README.md](evaluation/README.md) собраны результаты сравнения моделей и методов поиска, описание метрик и команды для повторного запуска экспериментов.

```text
urusov_ai_consultations/
├── urusov/                       # Приложение
│   ├── app.py                    # FastAPI и OpenAI-совместимый API
│   ├── chat.py                   # Подготовка контекста и списка источников
│   ├── configs.py                # Настройки моделей и подключения к Qdrant
│   ├── retrieval.py              # Гибридный поиск BM25 и BGE-M3
│   ├── db_creating/              # Загрузка корпуса из CSV и построение индекса
│   ├── prompts/                  # Шаблон юридического ответа и сборка сообщений
│   ├── Dockerfile                # Сборка образа приложения
│   └── requirements.txt          # Зависимости приложения
├── evaluation/                   # Оценка качества поиска и генерации
│   ├── README.md                 # Сводные таблицы, выводы и методика оценки
│   ├── reports/                  # Подробные отчёты
│   │   ├── baseline.md           # Метрики по типам запросов
│   │   ├── generation.md         # Сравнение четырёх генеративных моделей
│   │   └── ranking.md            # Качество и скорость пяти методов поиска
│   ├── scripts/
│   │   ├── build_dataset.py      # Подготовка двух тестовых выборок
│   │   ├── collect_retrieval.py  # Сбор результатов поиска
│   │   ├── collect_generation.py # Сбор ответов моделей
│   │   ├── collect_ranking.py    # Запуск сравнения методов поиска
│   │   ├── ranking_backend.py    # Реализация сравниваемых методов
│   │   ├── run_evaluation.py     # Расчёт метрик Ragas
│   │   ├── generation_report.py  # Парное сравнение генераторов
│   │   └── ranking_report.py     # Отчёт о качестве и задержке поиска
│   └── requirements.txt          # Зависимости для оценки качества
├── assessment/
│   └── test_prompts.py           # Тесты формирования сообщений для модели
├── .github/workflows/urusov.yml  # Проверки, сборка и тестовый запуск API
├── .env.example                  # Шаблон переменных окружения
├── .pre-commit-config.yaml       # Проверки перед коммитом
├── docker-compose.yml            # Urusov, Qdrant, vLLM и Open WebUI
├── pyproject.toml                # Настройки проекта и инструментов разработки
├── requirements.txt              # Зависимости приложения и разработки
└── README.md                     # Описание и запуск проекта
```

## Локальные данные

- Для запуска приложения подготовьте `.env` по образцу `.env.example` и поместите корпус документов в `urusov/db_creating/all_legal_documents.csv`. Docker Compose сохраняет индекс Qdrant в `qdrant_data/`.
- Для повторения экспериментов нужны локальные выборки JSONL или исходный корпус и `evaluation/scenarios.tsv` для их сборки. Результаты прогонов сохраняются в `evaluation/runs/`. Готовые отчёты можно читать сразу после клонирования.

# Как запустить проект

## Требования

- Python 3.11 или выше

## Пошаговые инструкции

### 1. Клонирование репозитория

```bash
git clone https://github.com/georgechufff/urusov_ai_consultations.git
cd urusov_ai_consultations
```

### 2. Создание виртуального окружения

```bash
python -m venv .venv
```

Активация окружения:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS/Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Установка зависимостей

```bash
pip install uv
uv pip install -r requirements.txt
```

Этот файл устанавливает зависимости Urusov и инструменты разработки. Для установки только приложения используйте `urusov/requirements.txt`.

### 4. Настройка pre-commit hooks

```bash
pre-commit install
```

Это автоматически будет запускать проверки кода перед каждым коммитом.

### 5. Запуск проверок кода

```bash
ruff check .
ruff format .
```

### 6. Запуск Urusov с Open WebUI

Скопируйте `.env.example` в `.env` и задайте `BASE_URL` и `API_KEY` для OpenAI-совместимого провайдера. Подготовьте CSV в UTF-8 с колонками `content` (текст документа) и `metadata` (название, реквизиты или ссылка). По умолчанию используется `urusov/db_creating/all_legal_documents.csv`. Корпус нужно предоставить отдельно.

```bash
docker compose run --rm --build urusov python -m urusov.db_creating
docker compose up -d --build
```

Откройте [Open WebUI](http://localhost:7860), создайте локальную учётную запись администратора при первом запуске и выберите модель `urusov`. История чатов сохраняется в томе `open_webui_data`. Для другого CSV передайте путь относительно контейнера, например `python -m urusov.db_creating urusov/db_creating/custom.csv`.

Для уже запущенного Open WebUI на той же сети Docker добавьте OpenAI-совместимое подключение `http://urusov:7860/v1` в **Admin Settings → Connections**. Для передачи текста вложений задайте `RAG_SYSTEM_CONTEXT=true` в окружении Open WebUI и включите **Bypass Embedding and Retrieval** в **Admin Settings → Documents**. Используйте шаблон RAG `{{CONTEXT}}`. [Документация Open WebUI](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/)

Вложения обрабатывает Open WebUI и передаёт извлечённый текст в Urusov. Urusov использует до 16 000 символов этого текста на запрос.

В `urusov/configs.py` класс `Config` задаёт модели и параметры поиска. По умолчанию поиск сочетает BM25 для русского языка и плотные векторы BGE-M3 с объединением рангов через RRF. После изменения `DENSE_MODEL`, `SPARSE_MODEL` или `BM25_LANGUAGE` повторно запустите индексацию. Сборка публикует индекс после загрузки всех фрагментов. Предыдущие коллекции остаются в Qdrant и занимают место.

Файл `docker-compose.yml` запускает vLLM на одной NVIDIA GPU. Docker должен иметь доступ к GPU. При первом запуске веса модели загружаются в том `embedding_model_cache`. При переходе с локальных эмбеддингов проиндексируйте корпус заново. Существующий индекс vLLM можно использовать повторно.

### 7. Запуск без Docker в Windows

Выполняйте команды в PowerShell из корня проекта. Используйте Python 3.11 и отдельные виртуальные окружения для Urusov и Open WebUI.

Для индексации и поиска нужен доступный сервер vLLM с моделью BGE-M3. По умолчанию приложение подключается к `http://127.0.0.1:8000/v1`. Для другого адреса задайте `DENSE_BASE_URL` в `.env`.

Скопируйте `.env.example` в `.env`, если файла ещё нет. Заполните `BASE_URL`, `API_KEY` и `MAIN_MODEL` для вашего провайдера. Добавьте `QDRANT_PATH=.local/qdrant` в `.env`, чтобы Urusov хранил индекс на диске без отдельного сервера Qdrant. Подготовьте CSV с колонками `content` и `metadata`, как в предыдущем разделе.

Первое окно PowerShell для индексации и запуска Urusov:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r urusov/requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m urusov.db_creating
.\.venv\Scripts\python.exe -X utf8 -m urusov.app
```

Второе окно PowerShell для Open WebUI:

```powershell
py -3.11 -m venv .local\webui-venv
.\.local\webui-venv\Scripts\python.exe -m pip install open-webui==0.13.5
$env:DATA_DIR = Join-Path $PWD '.local\webui-data'
$env:ENABLE_OLLAMA_API = 'false'
$env:OPENAI_API_BASE_URL = 'http://127.0.0.1:7860/v1'
$env:OPENAI_API_KEY = 'urusov-internal'
$env:DEFAULT_MODELS = 'urusov'
$env:ENABLE_TITLE_GENERATION = 'false'
$env:ENABLE_TAGS_GENERATION = 'false'
$env:ENABLE_FOLLOW_UP_GENERATION = 'false'
$env:ENABLE_RETRIEVAL_QUERY_GENERATION = 'false'
$env:BYPASS_EMBEDDING_AND_RETRIEVAL = 'true'
$env:RAG_SYSTEM_CONTEXT = 'true'
$env:RAG_TEMPLATE = '{{CONTEXT}}'
.\.local\webui-venv\Scripts\open-webui.exe serve --host 127.0.0.1 --port 8080
```

Откройте [Open WebUI](http://127.0.0.1:8080), создайте локальную учётную запись и выберите `urusov`. Держите оба окна открытыми. Остановите Urusov через Ctrl+C перед повторной индексацией. Локальный индекс Qdrant допускает доступ из одного процесса за раз.
