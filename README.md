# HW1 — инференс-сервис по KServe Open Inference Protocol (MNIST, ONNX)

Веб-сервис, реализующий контракт [KServe Open Inference Protocol v2 (REST)](https://github.com/kserve/open-inference-protocol),
упакованный в Docker-образ и публикуемый в публичный registry через GitHub Actions.

## Соответствие заданию

| Пункт | Реализация |
|---|---|
| 1. Модель на HF | [`onnxmodelzoo/mnist-12`](https://huggingface.co/onnxmodelzoo/mnist-12) — CNN для распознавания рукописных цифр (ONNX Model Zoo, лицензия Apache-2.0/MIT, 26 КБ, top-1 error 1.1%) |
| 2. Веб-сервис по контракту | FastAPI, полный набор эндпоинтов v2 REST (см. ниже), строгая валидация сигнатуры инпута |
| 3. Docker-образ | `Dockerfile`, python:3.12-slim, non-root, **308 MiB** (< 1 ГБ) |
| 4. CI/CD | GitHub Actions (`.github/workflows/ci.yml`): тесты → сборка → smoke+fuzz → проверка размера → SBOM → публикация |
| 5. Публичный registry | GHCR: `ghcr.io/rukhasyan/mlops-hw1-mnist:latest` (теги `latest`, `<sha>`, `v*`) |
| 6. Доп: нагрузочный тест | [`reports/load_test_report.md`](reports/load_test_report.md): **270 req/s**, p95 = 189 мс, 0 ошибок |

## Модель и сигнатура

`mnist-12` — свёрточная сеть (Conv→MaxPool→Conv→MaxPool→FC→FC), обученная на MNIST (CNTK, ONNX opset 12).
Файл модели лежит в репозитории: `model/mnist-12.onnx` (скачан с HF, воспроизводимо: `python scripts/download_model.py`).

**Вход** (строго по нему сервер валидирует запросы и по нему пойдёт fuzzing):

| name | datatype | shape | описание |
|---|---|---|---|
| `Input3` | `FP32` | `[1, 1, 28, 28]` | grayscale 28×28, значения в `[0, 1]`, белая цифра на чёрном фоне, flat-массив из 784 чисел |

**Выход:**

| name | datatype | shape | описание |
|---|---|---|---|
| `Plus214_Output_0` | `FP32` | `[1, 10]` | логиты классов 0–9 (softmax — на стороне клиента, пример в `scripts/demo.py`) |

Батч фиксирован (`1`) — так задано самой моделью; сервер отражает это в метаданных и отклоняет другие shape кодом 400.

## Эндпоинты (KServe v2 REST)

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/v2` | метаданные сервера (`name`, `version`, `extensions: []`) |
| GET | `/v2/health/live` | liveness |
| GET | `/v2/health/ready` | readiness |
| GET | `/v2/models/mnist-12` | метаданные модели: версия, платформа, **inputs/outputs сигнатура** |
| GET | `/v2/models/mnist-12/ready` | готовность модели |
| GET | `/v2/models/mnist-12/versions/1` | метаданные версии |
| GET | `/v2/models/mnist-12/versions/1/ready` | готовность версии |
| POST | `/v2/models/mnist-12/infer` | инференс |
| POST | `/v2/models/mnist-12/versions/1/infer` | инференс версии |

Поведение при fuzzing: любой невалидный запрос (не-JSON, неверные имя/тип/shape/длина/значения,
`NaN`/`Inf`, выход за диапазон FP32, тело > 1 MiB) → `400`/`413` с JSON `{"error": "..."}`;
неизвестная модель/версия → `404`. Сервер не отдаёт 5xx на пользовательском вводе и не падает
(проверено 500 fuzz-запросами локально и 300 в CI).

### Пример запроса

```bash
curl -s http://localhost:8080/v2/models/mnist-12/infer \
  -H "Content-Type: application/json" \
  -d '{"id":"1","inputs":[{"name":"Input3","datatype":"FP32","shape":[1,1,28,28],"data":[0.0, ...784 значения...]}]}'
```

Ответ:

```json
{
  "model_name": "mnist-12",
  "model_version": "1",
  "id": "1",
  "outputs": [
    {"name": "Plus214_Output_0", "datatype": "FP32", "shape": [1, 10], "data": [-1.92, 0.77, ...]}
  ]
}
```

Живое демо на реальной цифре из MNIST test (метка 7 → предсказание 7, p≈1.0):

```bash
python scripts/demo.py --base-url http://localhost:8080
```

## Зависимости (строго по списку задания)

Runtime образа: **fastapi, uvicorn, onnx** — больше ничего напрямую не устанавливается.
Инференс выполняется reference-исполнителем, встроенным в пакет `onnx` (`onnx.reference.ReferenceEvaluator`),
поэтому `onnxruntime`, `torch`, `pillow` и т.п. в образе отсутствуют.
Транзитивные зависимости разрешённых пакетов: numpy, protobuf, ml-dtypes (для onnx),
pydantic/starlette/anyio и пр. (для fastapi/uvicorn). Полный список — в SBOM (артефакт CI `sbom.spdx.json`).

Версии зафиксированы в `requirements.txt` (fastapi 0.168.3, uvicorn 0.58.0, onnx 1.24.0).

## Запуск

### Из публичного registry (после первого успешного CI)

```bash
docker pull ghcr.io/rukhasyan/mlops-hw1-mnist:latest
docker run -d --name mnist -p 8080:8080 --cpus 4 --memory 16g ghcr.io/rukhasyan/mlops-hw1-mnist:latest
curl http://localhost:8080/v2/models/mnist-12
```

### Локальная сборка

```bash
docker build -t mnist-kserve .
docker run -d --name mnist -p 8080:8080 --cpus 4 mnist-kserve
```

Внутри: uvicorn, 4 worker'а (по числу CPU тестового стенда), порт 8080, непривилегированный пользователь.
Размер образа: **322 899 335 байт ≈ 308 MiB**.

### Разработка и тесты

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt   # Windows
.venv\Scripts\python -m pytest -q                                        # 52 теста (контракт + env + признаки)
```

### Конфигурация через окружение (используется в HW2/Kubernetes)

- `MODEL_NAME` — имя модели в метаданных и путях (по умолчанию `mnist-12`);
- `MODEL_PATH` — путь к файлу модели (по умолчанию `model/mnist-12.onnx`);
  если файл ещё не появился (например, Job ещё качает его на PVC), сервис ждёт
  до `MODEL_LOAD_TIMEOUT` секунд (по умолчанию 180);
- `SERVER_VERSION` — версия сервера в `GET /v2` (по умолчанию `1.0.0`);
- `FEATURE_DB_HOST/PORT/NAME/USER/PASSWORD` — подключение к базе признаков
  Postgres (клиент на stdlib, без новых зависимостей). Запрос с
  `parameters.feature_id` берёт входной вектор из таблицы `features`.

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml`, запускается на push в `main`, на теги `v*` и на PR:

1. **test** — Python 3.12, `pytest` (контрактные тесты, включая негативные кейсы и точность на реальной цифре).
2. **build-publish** — сборка образа buildx (с кэшем GHA):
   - проверка размера `< 1 GiB` (иначе пайплайн падает);
   - запуск контейнера с `--cpus 4 --memory 16g`, ожидание readiness;
   - `scripts/smoke.py` — проверка всех эндпоинтов контракта;
   - `scripts/fuzz_smoke.py` — 300 случайных/мусорных запросов, asserts: нет 5xx, сервер жив;
   - генерация **SBOM** (SPDX, anchore/sbom-action) → артефакт `sbom.spdx.json`;
   - на push: логин в GHCR через `GITHUB_TOKEN` и публикация тегов `latest` + `<sha>` (+ тег версии для `v*`).

Секреты не нужны: используется встроенный `GITHUB_TOKEN` с правом `packages: write`.

### Публикация (один раз)

1. Создать на GitHub **публичный** репозиторий `mlops-hw1-mnist` (без README/.gitignore).
2. Запушить этот проект (см. шаги ниже в чате/инструкции).
3. После первого CI-прогона сделать пакет публичным:
   GitHub → профиль → **Packages** → `mlops-hw1-mnist` → **Package settings** →
   **Change package visibility** → Public.

## Нагрузочное тестирование (доп. балл)

Отчёт: [`reports/load_test_report.md`](reports/load_test_report.md). Методика: `scripts/load_test.py`
(только stdlib), потоки с keep-alive соединениями, валидный тензор FP32 [1,1,28,28], по 15 с на уровень.
Контейнер ограничен `--cpus 4` (стенд задания: 4 CPU / 16 GB RAM; локально Docker Desktop выделено 8 GB,
поэтому память контейнера ограничена 4 GB — сервису хватает с запасом, ~0.6 ГБ на 4 worker'а).

| Concurrency | RPS | p50, мс | p95, мс | p99, мс | Ошибки |
|---:|---:|---:|---:|---:|---:|
| 1 | 20.8 | 48.0 | 49.1 | 52.1 | 0 |
| 8 | 157.6 | 50.0 | 55.9 | 82.3 | 0 |
| 32 | 270.0 | 117.4 | 189.2 | 197.2 | 0 |

Задержки включают накладной расход проброса портов Docker Desktop (Windows); на Linux-хосте они ниже.
Чистый инференс: ~4.5 мс/запрос на ядро (reference-исполнитель onnx).

Воспроизвести:

```bash
docker run -d --name mnist -p 8080:8080 --cpus 4 mnist-kserve
python scripts/load_test.py --base-url http://localhost:8080 --seconds 15 --levels 1,8,32
```

## Структура проекта

```
HW1/
├── app/
│   ├── main.py            # FastAPI: эндпоинты KServe v2, строгая валидация
│   └── inference.py       # обёртка над onnx.reference.ReferenceEvaluator
├── model/mnist-12.onnx    # модель с HF (26 КБ)
├── tests/
│   ├── test_api.py        # контрактные тесты (pytest + TestClient)
│   ├── test_env.py        # MODEL_NAME / SERVER_VERSION / ожидание модели
│   ├── test_features.py   # слой признаков (live-тесты с Postgres)
│   └── data/sample_digit.json  # реальная цифра MNIST (метка 7)
├── scripts/
│   ├── download_model.py  # воспроизводимая загрузка модели с HF
│   ├── inspect_model.py   # сигнатура + бенчмарк инференса
│   ├── prepare_sample.py  # подготовка примера (dev-only, нужен pillow)
│   ├── demo.py            # демо распознавания через живой сервер
│   ├── smoke.py           # контрактный smoke (stdlib, используется в CI)
│   ├── fuzz_smoke.py      # мини-фаззер (stdlib, используется в CI)
│   └── load_test.py       # нагрузочный тест → Markdown-отчёт
├── reports/load_test_report.md
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt / requirements-dev.txt
└── README.md
```

## Лицензии

- Модель `mnist-12`: ONNX Model Zoo (Apache-2.0 в карточке HF, MIT в README модели).
- Код проекта: MIT.