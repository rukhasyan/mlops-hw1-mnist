# Отчёт о нагрузочном тестировании

- Дата: 2026-12-18 16:17:44
- Сервер: `http://localhost:8080` (образ mnist-kserve, 4 uvicorn worker'а)
- Эндпоинт: `POST /v2/models/mnist-12/infer`, валидный тензор FP32 [1,1,28,28]
- Клиент: Windows 10, Python 3.13.7, потоки http.client с keep-alive
- Длительность каждого уровня: 15.0 с
- Условия: Сервер: Docker-контейнер, лимит --cpus 4 (Docker Desktop, Windows); клиент на том же хосте, поэтому в задержки входит накладной расход проброса портов Docker Desktop.

| Concurrency | Requests | OK | Errors | RPS | mean, ms | p50, ms | p95, ms | p99, ms | max, ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 313 | 313 | 0 | 20.8 | 48.01 | 48.0 | 49.08 | 52.06 | 52.43 |
| 8 | 2376 | 2376 | 0 | 157.6 | 50.63 | 50.01 | 55.86 | 82.27 | 100.42 |
| 32 | 4084 | 4084 | 0 | 270.0 | 117.79 | 117.38 | 189.15 | 197.22 | 257.39 |

## Выводы

- Пиковая пропускная способность: **270.0 req/s** (concurrency=32).
- Ошибок (не-200 / сетевых): **0**.
- Инференс выполняется reference-исполнителем из пакета `onnx` (numpy), без onnxruntime — в соответствии с ограничением списка зависимостей.

## Как воспроизвести

```bash
docker run -d --name mnist -p 8080:8080 --cpus 4 ghcr.io/rukhasyan/mlops-hw1-mnist:latest
python scripts/load_test.py --base-url http://localhost:8080 --seconds 15.0 --levels 1,8,32
```
