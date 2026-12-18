"""Mini-fuzzer: throws garbage at the infer endpoint and asserts the server
never answers 5xx and stays alive afterwards (stdlib only). Used in CI.

Usage: python scripts/fuzz_smoke.py --base-url http://localhost:8080 --requests 300
"""
import argparse
import json
import random
import string
import sys
import urllib.error
import urllib.request


def post(url: str, body: bytes, content_type: str = "application/json"):
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return -1


def rand_tensor(rng: random.Random):
    shape = rng.choice([[1, 1, 28, 28], [1, 1, 28, 28], [2, 1, 28, 28], [1, 3, 224, 224], [], [1, 784]])
    n = 1
    for d in shape:
        n *= d
    n = min(n, 2000)
    data = [rng.choice([rng.random(), rng.uniform(-1e6, 1e6), 0, 1, -1]) for _ in range(n)]
    return {
        "name": rng.choice(["Input3", "Input3", "input", "pixel_values", ""]),
        "datatype": rng.choice(["FP32", "FP32", "FP64", "INT32", "BYTES"]),
        "shape": shape,
        "data": data,
    }


def mutate(rng: random.Random) -> bytes:
    kind = rng.randrange(8)
    if kind == 0:
        return json.dumps({"inputs": [rand_tensor(rng)]}).encode()
    if kind == 1:
        payload = {"inputs": [rand_tensor(rng)]}
        key = rng.choice(["id", "outputs", "parameters", "extra"])
        payload[key] = rng.choice([None, 42, "x", [], {}, [1, 2]])
        return json.dumps(payload).encode()
    if kind == 2:
        return rng.randbytes(rng.randrange(0, 256))
    if kind == 3:
        return "".join(rng.choices(string.printable, k=rng.randrange(0, 200))).encode()
    if kind == 4:
        return json.dumps(rng.choice([None, 1, "s", [], [1, 2], {}])).encode()
    if kind == 5:
        t = rand_tensor(rng)
        t["data"] = rng.choice([None, "abc", [None], ["1"], [True], [[0.0]], [float("nan")], [1e308]])
        return json.dumps({"inputs": [t]}).encode()
    if kind == 6:
        return b"x" * rng.randrange(1024, 4096)
    return json.dumps({"inputs": rng.choice([None, {}, "x", [None], [1]])}).encode()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    url = f"{base}/v2/models/mnist-12/infer"
    rng = random.Random(args.seed)

    codes: dict[int, int] = {}
    for i in range(args.requests):
        body = mutate(rng)
        ct = rng.choice(["application/json", "application/json", "text/plain", "application/octet-stream"])
        status = post(url, body, ct)
        codes[status] = codes.get(status, 0) + 1
        if status >= 500 or status == -1:
            print(f"FAIL: request #{i} returned {status}; body={body[:200]!r}")
            return 1

    try:
        with urllib.request.urlopen(f"{base}/v2/health/ready", timeout=10) as resp:
            alive = resp.status == 200
    except Exception:
        alive = False
    if not alive:
        print("FAIL: server not ready after fuzzing")
        return 1

    print(f"PASS: {args.requests} fuzz requests, status distribution: {codes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())