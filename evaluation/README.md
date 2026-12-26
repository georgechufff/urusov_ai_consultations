# Оценка извлечения и генерации Urusov

## Результаты сравнения моделей

### Генерация ответов

**Gemini 3 Flash Preview** получила самые высокие средние оценки по обеим метрикам. Среди локальных моделей лидировала **Qwen3‑4B Instruct**. Её преимущество над GPT‑5 Nano по средним оценкам невелико. Для обеих метрик 95%-е интервалы парных разниц включают ноль.

| Модель | Faithfulness | Factual Correctness F1 |
|---|---:|---:|
| Gemini 3 Flash Preview | **0,726** | **0,595** |
| Qwen3‑4B Instruct | 0,672 | 0,508 |
| GPT‑5 Nano | 0,647 | 0,496 (99 из 100) |
| Qwen2.5‑1.5B Instruct | 0,551 | 0,421 |

Все модели получили одинаковые 100 вопросов и фрагменты законов в одном порядке. GPT‑4.1 mini с помощью Ragas оценивал, насколько контекст подтверждает утверждения ответа (Faithfulness) и насколько точно и полно ответ передаёт факты из эталона (F1). Для одного ответа GPT‑5 Nano судья не смог рассчитать F1.

В выборке всего три прикладных вопроса. По ним нельзя уверенно выбрать лучшую модель для реальных консультаций. [Парные сравнения и оценки на прикладных вопросах](reports/generation.md).

### Поиск по правовому корпусу

**RRF** показал самые высокие средние Recall и Precision среди методов, оценённых на всех 100 запросах. **BM25** оказался самым быстрым. Переход от BM25 к RRF повысил Recall@4 с 0,810 до 0,917, а время поиска на уровне p95 выросло с 2,85 до 15,39 мс.

| Метод | Context Recall@4 | Context Precision@4 | Поиск p50 / p95, мс |
|---|---:|---:|---:|
| RRF (BM25 + BGE‑M3) | **0,917** | **0,782** | 13,87 / 15,39 |
| BGE‑M3 | 0,830 | 0,725 | 13,84 / 23,74 |
| TF-IDF | 0,827 | 0,758 | 19,02 / 26,80 |
| BM25 | 0,810 | 0,668 | **2,32 / 2,85** |
| Gemini Embedding 001 (OpenRouter) | 0,958 (60 из 100) | 0,879 (59 из 100) | 924,73 / 1 516,46 |

В отдельном эксперименте оценивали первые четыре фрагмента выдачи. Время включает подготовку запроса и поиск. Генерация ответа и работа судьи измерение не затрагивают. Из-за лимита OpenRouter оценки Gemini Embedding 001 получены лишь для части запросов. [Подробные замеры и интервалы разниц относительно RRF](reports/ranking.md).

В [базовом прогоне](reports/baseline.md) приведены результаты на двух выборках по 500 запросов с разбивкой по типам вопросов.

В Git хранятся методика, код и сводные отчёты. Выборки, сценарии и каталог `evaluation/runs/` остаются локальными. Для чтения отчётов и запуска CI доступ к ним не нужен.

## Состав выборок

Две выборки JSONL в UTF-8 содержат 500 запросов каждая. Запросы и эталонные статьи между выборками не пересекаются.

| Тип запроса | `retrieval.jsonl` | `generation.jsonl` |
|---|---:|---:|
| Поиск по заголовку статьи | 304 | 303 |
| Поиск по номеру статьи | 102 | 103 |
| Два положения из разных статей одной главы | 80 | 80 |
| Прикладной вопрос | 14 | 14 |
| Всего | 500 | 500 |

## Поля JSONL

| Поле | Назначение |
|---|---|
| `id`, `category` | Идентификатор строки и категория для разбивки результатов |
| `user_input` | Запрос к системе |
| `reference` | Эталонное содержание ответа, с отдельным положением для каждой целевой статьи |
| `reference_contexts` | По одной эталонной выдержке на статью с указанием кодекса и номера |
| `evidence_groups` | Целевая статья, поддерживаемое утверждение и исходные свидетельства. Внутри одной группы `sources` перечисляет взаимозаменяемые копии выдержки с метаданными индекса |
| `generation_contexts` | Фиксированный контекст для генерации. Включает эталонные выдержки и два дополнительных фрагмента из других статей того же кодекса в перемешанном порядке |

## Эксперимент с извлечением

Передайте `user_input` в `HybridRetriever.retrieve`. Сохраните фрагменты как `retrieved_contexts` в порядке выдачи. Для сравнения конфигураций используйте одинаковое значение `k`, например 4 по текущей конфигурации Urusov. Записывайте пустую выдачу отдельно и учитывайте её как 0 для обеих метрик, поскольку у каждой строки есть хотя бы одна эталонная статья.

| Метрика Ragas | Поля | Что измеряет |
|---|---|---|
| `ContextRecall` | `user_input`, `retrieved_contexts`, `reference` | Долю эталонных утверждений, поддержанных найденными фрагментами |
| `ContextPrecision` с эталонным ответом | `user_input`, `retrieved_contexts`, `reference` | Насколько высоко в выдаче стоят фрагменты, полезные для эталонного ответа |

Для оценки можно передавать `page_content` каждого фрагмента вместе с его исходным `metadata`, если в эксперименте эти поля доступны модели. Сохраняйте границы фрагментов и их порядок. В 80 строках с двумя статьями есть несколько эталонных утверждений, поэтому извлечение только части материала может дать промежуточный Recall. [Context Recall](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/) · [Context Precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/)

## Эксперимент с генерацией

Передайте модели `user_input` и `generation_contexts` через тот же шаблон ответа, который используется в Urusov. Передавайте каждый элемент как отдельный источник с порядковым идентификатором. Сохраните полученный текст как `response`. Для всех сравниваемых генераторов используйте одинаковый контекст, включая порядок выдержек.

| Метрика Ragas | Поля | Что измеряет |
|---|---|---|
| `Faithfulness` | `user_input`, `response`, `retrieved_contexts` | Долю утверждений модели, которые следуют из переданного ей контекста |
| `FactualCorrectness` в режиме `f1` | `response`, `reference` | Совпадение фактов ответа и эталона с учётом правильности и полноты |

В контролируемом эксперименте подставляйте в поле Ragas `retrieved_contexts` тот же `generation_contexts`, который получила модель. При отдельном сквозном прогоне используйте фактическую выдачу поиска, переданную генератору. Factual Correctness дополняет Faithfulness, поскольку ответ может точно пересказать соседний фрагмент и упустить запрошенную норму. Отдельно сохраняйте число пустых ответов и ответов без проверяемых утверждений, для которых оценщик Faithfulness не возвращает число. [Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/) · [Factual Correctness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/)

## Корпус и воспроизведение

По 486 запросов в каждой выборке сформированы по шаблонам. Результаты по 14 прикладным вопросам показывайте отдельно. Эталонные утверждения привязаны к редакциям локального корпуса. Итоги приведены в [базовом отчёте](reports/baseline.md).

Строки исходного CSV с меткой ТК РФ содержат тексты УК РФ, а строки с меткой УК РФ дублируют тексты КоАП РФ. Целевой кодекс определяется по заголовку в самом документе. Для аудита источников `evidence_groups` сохраняет исходные метаданные индекса. Трудовые вопросы без найденного эталона и запросы на уточнение сюда не включены, чтобы метрики считались на примерах с подтверждаемым ответом.

Для запуска нужны локальные `evaluation/retrieval.jsonl` и `evaluation/generation.jsonl`. Если они уже есть, пропустите пересборку. Для точного воспроизведения без готовых выборок понадобятся исходный корпус `urusov/db_creating/all_legal_documents.csv` и исходный файл `evaluation/scenarios.tsv` в UTF-8 с колонками `code`, `article`, `question`, `evidence_anchor`, `answer` через табуляцию. Оба файла поставляются отдельно.

Команда `python -X utf8 -m evaluation.scripts.build_dataset` из корня проекта перезаписывает обе выборки. Для новых экспериментов используйте отдельную рабочую копию. SHA-256 корпуса для этой версии — `41ef5e905b92f224b0226a2ce2e97e7f0c93b5b2484cf0292f49f7744cf8a8e7`.

## Запуск оценки

Все команды PowerShell выполняются из корня репозитория. Установите Python 3.11 и создайте отдельное окружение для оценки.

```powershell
py -3.11 -m venv .local/eval-venv
$evalPython = ".\.local\eval-venv\Scripts\python.exe"
& $evalPython -m pip install -r evaluation/requirements.txt
```

### Подключение моделей

Для OpenRouter укажите в корневом `.env` `BASE_URL=https://openrouter.ai/api/v1`, свой `API_KEY` и `MAIN_MODEL=openai/gpt-5-nano`. Судья в командах ниже — `openai/gpt-4.1-mini`.

Для локального запуска моделей используйте генеративный сервер vLLM с OpenAI-совместимым API. Укажите его адрес в `BASE_URL`, имя модели из `/v1/models` в `MAIN_MODEL` и ключ сервера в `API_KEY`. Если сервер запущен без проверки ключа, SDK принимает непустое значение-заглушку. Задайте имя модели судьи через `--judge`. Для отдельного сервера судьи задайте `EVAL_JUDGE_BASE_URL` и `EVAL_JUDGE_API_KEY`. Модель судьи должна поддерживать структурированные ответы через вызов функций. Существующий сервер vLLM с BGE‑M3 выполняет только эмбеддинг.

### Новый прогон через Docker

Запустите сервисы из [инструкции Urusov](../README.md). Для проверки исправленного корпуса выполните `docker compose exec urusov python -m urusov.db_creating urusov/db_creating/all_legal_documents_fixed.csv`. Это меняет активный индекс для поиска. Затем соберите выдачу и запустите оценку в новых папках.

```powershell
docker compose ps
$evalDocker = (Get-Command docker.exe).Source
$evalContainer = docker compose ps -q urusov
$evalDockerContext = docker context show
& $evalPython -m evaluation.scripts.collect_retrieval $evalDocker $evalContainer evaluation/runs/new-retrieved.jsonl --context $evalDockerContext
& $evalPython -m evaluation.scripts.run_evaluation retrieval evaluation/runs/new-retrieval --retrieved evaluation/runs/new-retrieved.jsonl --judge openai/gpt-4.1-mini --limit 5
& $evalPython -m evaluation.scripts.run_evaluation generation evaluation/runs/new-generation --judge openai/gpt-4.1-mini --limit 5
```

Если CLI по умолчанию указывает на другой движок, задайте путь к нужному `docker.exe` и его контекст при выполнении всех команд. Для полного прогона повторите две последние команды без `--limit 5`. Чтобы заранее сохранить все ответы отдельно, используйте `python -m evaluation.scripts.collect_generation evaluation/runs/new-responses.jsonl` и передайте этот файл через `--responses`.

### Новый прогон с Qdrant и vLLM вне Docker

Если Qdrant и сервер эмбеддингов доступны непосредственно из Windows, установите дополнительно `fastembed==0.6.1` и `qdrant-client==1.20.0` в окружение оценки. Настройте `QDRANT_URL` или `QDRANT_PATH` и `DENSE_BASE_URL` в `.env`. Запустите команду оценки извлечения с новой папкой результатов без аргумента `--retrieved`. Для локального файлового Qdrant запускайте оценку, когда его каталог свободен от другого процесса.

Каждый прогон сохраняет `settings.json`, `results.jsonl` и `summary.json`. Повторный запуск в той же папке продолжает обработку и повторяет строки с ошибками. Для другого датасета, индекса или модели судьи используйте новую папку. HTTP 402 от OpenRouter означает, что для продолжения нужен доступ к платной модели‑судье.

## Сравнение ранжирования на 100 запросах

Используйте одну и ту же стратифицированную выборку для BM25, TF-IDF, BGE‑M3, ru-en-RoSBERTa и RRF. По умолчанию seed равен 42. Скрипт берёт чанки из действующей коллекции Qdrant, а отдельный индекс RoSBERTa строит с теми же идентификаторами чанков. RRF использует действующую конфигурацию Urusov с пулом кандидатов из BM25 и BGE‑M3. TF-IDF использует разреженные списки в памяти с косинусной близостью, логарифмической частотой терма и сглаженным IDF.

```powershell
$rankRun = 'evaluation/runs/new-ranking-100-seed42'
& $evalPython -m evaluation.scripts.collect_ranking base $rankRun --docker $evalDocker --context $evalDockerContext --container $evalContainer
docker run --rm -d --name urusov-ranking-rosberta --network urusov_ai_consultations_default --gpus all --shm-size 1g -v urusov_ai_consultations_embedding_model_cache:/root/.cache/huggingface vllm/vllm-openai:v0.20.0 --model ai-forever/ru-en-RoSBERTa --runner pooling --model-impl transformers --max-model-len 512 --gpu-memory-utilization 0.25 --enforce-eager
docker logs --tail 10 urusov-ranking-rosberta
```

После запуска HTTP-сервера vLLM выполните команды ниже. Задайте `--embed-url`, если дополнительный сервер запущен по другому адресу. Имена Docker-сети и тома в примере соответствуют Compose-проекту `urusov_ai_consultations`.

```powershell
& $evalPython -m evaluation.scripts.collect_ranking extra $rankRun --docker $evalDocker --context $evalDockerContext --container $evalContainer
foreach ($rankMethod in @('bm25','tfidf','bge-m3','rosberta','rrf')) {
  & $evalPython -m evaluation.scripts.run_evaluation retrieval "$rankRun/$rankMethod" --dataset "$rankRun/sample.jsonl" --retrieved "$rankRun/$rankMethod.jsonl" --judge openai/gpt-4.1-mini
}
& $evalPython -m evaluation.scripts.ranking_report $rankRun
```

`comparison.md` и `comparison.json` содержат показатели качества и p50/p95 задержки. Замеры выполняются при последовательных запросах после трёх прогревочных запросов на метод. `ranking_ms` включает поиск и возврат топ‑4 после подготовки запроса. `total_ms` дополнительно включает токенизацию или эмбеддинг запроса. Задержка судьи в эти поля не входит. Замеры отражают конкретные реализации на этой машине, включая in-memory TF-IDF и Qdrant.

Для облачного сравнения используйте `--model google/gemini-embedding-001 --method gemini` в команде `collect_ranking extra`. Gemini вызывается через настроенный OpenRouter с размерностью 768, с режимами `search_document` при индексации и `search_query` при поиске. Оцените `gemini.jsonl` той же командой Ragas. Полная задержка Gemini включает сетевой вызов API.
