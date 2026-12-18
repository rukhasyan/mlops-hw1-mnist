"""Threaded load test for the infer endpoint (stdlib only).

Usage:
    python scripts/load_test.py --base-url http://localhost:8080 \
        --seconds 15 --levels 1,8,32 --out reports/load_test_report.md

Writes a Markdown report and a JSON dump next to it.
"""
import argparse
import http.client
import json
import platform
import random
import statistics
import threading
import time
from pathlib import Path
from urllib.parse import urlparse


def make_payload(seed: int = 42) -> bytes:
    rng = random.Random(seed)
    return json.dumps(
        {
            "inputs": [
                {
                    "name": "Input3",
                    "datatype": "FP32",
                    "shape": [1, 1, 28, 28],
                    "data": [round(rng.random(), 6) for _ in range(784)],
                }
            ]
        }
    ).encode()


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def run_level(host: str, port: int, path: str, body: bytes, concurrency: int, seconds: float):
    latencies: list[list[float]] = [[] for _ in range(concurrency)]
    errors: list[int] = [0] * concurrency
    statuses: dict[int, int] = {}
    lock = threading.Lock()
    deadline = time.perf_counter() + seconds

    def worker(idx: int):
        conn = http.client.HTTPConnection(host, port, timeout=30)
        local: list[float] = []
        err = 0
        while time.perf_counter() < deadline:
            t0 = time.perf_counter()
            try:
                conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                dt = (time.perf_counter() - t0) * 1000
                if resp.status != 200:
                    err += 1
                with lock:
                    statuses[resp.status] = statuses.get(resp.status, 0) + 1
                local.append(dt)
            except Exception:
                err += 1
                try:
                    conn.close()
                except Exception:
                    pass
                conn = http.client.HTTPConnection(host, port, timeout=30)
        conn.close()
        latencies[idx] = local
        errors[idx] = err

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t_start

    all_lat = sorted(v for lst in latencies for v in lst)
    total = len(all_lat) + sum(errors)
    return {
        "concurrency": concurrency,
        "seconds": round(elapsed, 2),
        "requests": total,
        "ok": len(all_lat),
        "errors": sum(errors),
        "rps": round(len(all_lat) / elapsed, 1) if elapsed else 0,
        "mean_ms": round(statistics.fmean(all_lat), 2) if all_lat else None,
        "p50_ms": round(percentile(all_lat, 0.50), 2) if all_lat else None,
        "p95_ms": round(percentile(all_lat, 0.95), 2) if all_lat else None,
        "p99_ms": round(percentile(all_lat, 0.99), 2) if all_lat else None,
        "max_ms": round(all_lat[-1], 2) if all_lat else None,
        "statuses": statuses,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--levels", default="1,8,32")
    parser.add_argument("--out", default="reports/load_test_report.md")
    parser.add_argument(
        "--note",
        default="Сервер: Docker-контейнер, лимит --cpus 4 (Docker Desktop, Windows); "
        "клиент на том же хосте, поэтому в задержки входит накладной расход "
        "проброса портов Docker Desktop.",
    )
    args = parser.parse_args()

    parsed = urlparse(args.base_url)
    host, port = parsed.hostname, parsed.port or 80
    path = "/v2/models/mnist-12/infer"
    body = make_payload()
    levels = [int(x) for x in args.levels.split(",")]

    results = []
    for c in levels:
        print(f"load level: concurrency={c}, {args.seconds}s ...", flush=True)
        r = run_level(host, port, path, body, c, args.seconds)
        results.append(r)
        print(f"  {r['rps']} req/s, p50={r['p50_ms']}ms, p95={r['p95_ms']}ms, errors={r['errors']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Отчёт о нагрузочном тестировании",
        "",
        f"- Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Сервер: `{args.base_url}` (образ mnist-kserve, 4 uvicorn worker'а)",
        f"- Эндпоинт: `POST {path}`, валидный тензор FP32 [1,1,28,28]",
        f"- Клиент: {platform.system()} {platform.release()}, Python {platform.python_version()}, "
        f"потоки http.client с keep-alive",
        f"- Длительность каждого уровня: {args.seconds} с",
        f"- Условия: {args.note}",
        "",
        "| Concurrency | Requests | OK | Errors | RPS | mean, ms | p50, ms | p95, ms | p99, ms | max, ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['concurrency']} | {r['requests']} | {r['ok']} | {r['errors']} | {r['rps']} "
            f"| {r['mean_ms']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | {r['max_ms']} |"
        )
    lines += [
        "",
        "## Выводы",
        "",
        f"- Пиковая пропускная способность: **{max(r['rps'] for r in results)} req/s** "
        f"(concurrency={max(results, key=lambda r: r['rps'])['concurrency']}).",
        f"- Ошибок (не-200 / сетевых): **{sum(r['errors'] for r in results)}**.",
        "- Инференс выполняется reference-исполнителем из пакета `onnx` (numpy), "
        "без onnxruntime — в соответствии с ограничением списка зависимостей.",
        "",
        "## Как воспроизвести",
        "",
        "```bash",
        "docker run -d --name mnist -p 8080:8080 --cpus 4 ghcr.io/rukhasyan/mlops-hw1-mnist:latest",
        f"python scripts/load_test.py --base-url http://localhost:8080 --seconds {args.seconds} --levels {args.levels}",
        "```",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())