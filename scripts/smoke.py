"""Smoke test against a running server (stdlib only). Used in CI.

Usage: python scripts/smoke.py --base-url http://localhost:8080
"""
import argparse
import json
import math
import sys
import urllib.error
import urllib.request


def request(method: str, url: str, body: bytes | None = None):
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return e.code, {"raw": raw[:200].decode(errors="replace")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8080")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    failures = []

    def check(name: str, ok: bool, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
        if not ok:
            failures.append(name)

    status, body = request("GET", f"{base}/v2/health/live")
    check("health/live", status == 200)
    status, body = request("GET", f"{base}/v2/health/ready")
    check("health/ready", status == 200)

    status, body = request("GET", f"{base}/v2")
    check("server metadata", status == 200 and "name" in body and "extensions" in body)

    status, meta = request("GET", f"{base}/v2/models/mnist-12")
    check(
        "model metadata",
        status == 200
        and meta.get("inputs")
        == [{"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28]}]
        and meta.get("outputs")
        == [{"name": "Plus214_Output_0", "datatype": "FP32", "shape": [1, 10]}],
    )
    status, _ = request("GET", f"{base}/v2/models/mnist-12/ready")
    check("model ready", status == 200)

    payload = {
        "id": "smoke-1",
        "inputs": [
            {
                "name": "Input3",
                "datatype": "FP32",
                "shape": [1, 1, 28, 28],
                "data": [0.5] * 784,
            }
        ],
    }
    status, body = request("POST", f"{base}/v2/models/mnist-12/infer", json.dumps(payload).encode())
    ok = status == 200 and body.get("id") == "smoke-1"
    if ok:
        (out,) = body["outputs"]
        ok = (
            out["name"] == "Plus214_Output_0"
            and out["shape"] == [1, 10]
            and len(out["data"]) == 10
            and all(v is None or math.isfinite(v) for v in out["data"])
        )
    check("infer", ok, str(body)[:120])

    status, _ = request("POST", f"{base}/v2/models/nope/infer", json.dumps(payload).encode())
    check("unknown model -> 404", status == 404)

    bad = {"inputs": [{"name": "Input3", "datatype": "FP32", "shape": [1], "data": [0.0]}]}
    status, body = request("POST", f"{base}/v2/models/mnist-12/infer", json.dumps(bad).encode())
    check("bad shape -> 400", status == 400 and "error" in body)

    status, body = request("POST", f"{base}/v2/models/mnist-12/infer", b"{broken")
    check("malformed json -> 400", status == 400)

    if failures:
        print(f"\n{len(failures)} check(s) failed: {failures}")
        return 1
    print("\nAll smoke checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())