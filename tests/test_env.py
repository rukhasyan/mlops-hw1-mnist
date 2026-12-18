"""Env-driven configuration tests (MODEL_NAME / SERVER_VERSION / model wait).

Each case runs in a subprocess so module-level constants stay isolated.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ENV_SCRIPT = """
import json
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
meta = client.get("/v2").json()
assert meta["version"] == "9.9.9", meta
mm = client.get("/v2/models/custom-model").json()
assert mm["name"] == "custom-model", mm
assert client.get("/v2/models/custom-model/ready").status_code == 200
assert client.get("/v2/models/mnist-12").status_code == 404
payload = {"inputs": [{"name": "Input3", "datatype": "FP32",
                       "shape": [1, 1, 28, 28], "data": [0.0] * 784}]}
r = client.post("/v2/models/custom-model/infer", json=payload)
assert r.status_code == 200, r.text
assert r.json()["model_name"] == "custom-model"
print("ENV-OK")
"""

WAIT_SCRIPT = """
try:
    import app.main  # noqa: F401
except FileNotFoundError as e:
    print("WAIT-OK:", e)
else:
    raise SystemExit("expected FileNotFoundError for missing model file")
"""


def run_script(script: str, extra_env: dict) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(extra_env)
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_model_name_and_server_version_from_env():
    proc = run_script(
        ENV_SCRIPT, {"MODEL_NAME": "custom-model", "SERVER_VERSION": "9.9.9"}
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ENV-OK" in proc.stdout


def test_missing_model_waits_then_fails():
    proc = run_script(
        WAIT_SCRIPT,
        {
            "MODEL_PATH": str(ROOT / "model" / "definitely-missing.onnx"),
            "MODEL_LOAD_TIMEOUT": "1",
        },
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "WAIT-OK" in proc.stdout