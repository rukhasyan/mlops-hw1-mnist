"""Contract tests for the KServe v2 REST endpoints (run with pytest)."""
import json
import math

import pytest
from fastapi.testclient import TestClient

from app.inference import MODEL_VERSION
from app.main import app

client = TestClient(app)

MODEL = "mnist-12"
INFER_URL = f"/v2/models/{MODEL}/infer"


def valid_payload(data=None, **extra):
    payload = {
        "id": "test-1",
        "inputs": [
            {
                "name": "Input3",
                "datatype": "FP32",
                "shape": [1, 1, 28, 28],
                "data": data if data is not None else [0.0] * 784,
            }
        ],
    }
    payload.update(extra)
    return payload


def test_server_metadata():
    r = client.get("/v2")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] and body["version"]
    assert body["extensions"] == []


def test_health():
    assert client.get("/v2/health/live").status_code == 200
    assert client.get("/v2/health/ready").status_code == 200


def test_model_metadata_signature():
    r = client.get(f"/v2/models/{MODEL}")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == MODEL
    assert body["versions"] == [MODEL_VERSION]
    assert body["inputs"] == [
        {"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28]}
    ]
    assert body["outputs"] == [
        {"name": "Plus214_Output_0", "datatype": "FP32", "shape": [1, 10]}
    ]


def test_model_ready_and_versioned():
    assert client.get(f"/v2/models/{MODEL}/ready").status_code == 200
    assert client.get(f"/v2/models/{MODEL}/versions/{MODEL_VERSION}").status_code == 200
    assert client.get(f"/v2/models/{MODEL}/versions/{MODEL_VERSION}/ready").status_code == 200


def test_unknown_model_and_version():
    assert client.get("/v2/models/nope").status_code == 404
    assert client.get("/v2/models/nope/ready").status_code == 404
    assert client.post("/v2/models/nope/infer", json=valid_payload()).status_code == 404
    assert client.get(f"/v2/models/{MODEL}/versions/99").status_code == 404
    r = client.post(f"/v2/models/{MODEL}/versions/99/infer", json=valid_payload())
    assert r.status_code == 404


def test_infer_ok():
    r = client.post(INFER_URL, json=valid_payload())
    assert r.status_code == 200
    body = r.json()
    assert body["model_name"] == MODEL
    assert body["id"] == "test-1"
    (out,) = body["outputs"]
    assert out["name"] == "Plus214_Output_0"
    assert out["datatype"] == "FP32"
    assert out["shape"] == [1, 10]
    assert len(out["data"]) == 10
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in out["data"])


def test_infer_versioned_ok():
    r = client.post(f"/v2/models/{MODEL}/versions/{MODEL_VERSION}/infer", json=valid_payload())
    assert r.status_code == 200


def test_infer_random_input_ok():
    import random

    rng = random.Random(0)
    r = client.post(INFER_URL, json=valid_payload([rng.random() for _ in range(784)]))
    assert r.status_code == 200


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("inputs"),
        lambda p: p.update(inputs=[]),
        lambda p: p["inputs"].append(dict(p["inputs"][0])),
        lambda p: p["inputs"][0].update(name="wrong"),
        lambda p: p["inputs"][0].update(datatype="FP64"),
        lambda p: p["inputs"][0].update(datatype="INT64"),
        lambda p: p["inputs"][0].update(shape=[1, 1, 28, 27]),
        lambda p: p["inputs"][0].update(shape=[2, 1, 28, 28]),
        lambda p: p["inputs"][0].update(shape=["1", 1, 28, 28]),
        lambda p: p["inputs"][0].pop("shape"),
        lambda p: p["inputs"][0].update(data=[0.0] * 783),
        lambda p: p["inputs"][0].update(data=[0.0] * 785),
        lambda p: p["inputs"][0].update(data=["x"] * 784),
        lambda p: p["inputs"][0].update(data=[True] * 784),
        lambda p: p["inputs"][0].update(data=[None] * 784),
        lambda p: p["inputs"][0].update(data=[[0.0] * 28] * 28),
        lambda p: p["inputs"][0].update(data=[float("nan")] * 784),
        lambda p: p["inputs"][0].update(data=[float("inf")] * 784),
        lambda p: p["inputs"][0].update(data=[1e308] * 784),
        lambda p: p.update(id=123),
        lambda p: p.update(outputs=[{"name": "nope"}]),
        lambda p: p.update(parameters="not-a-dict"),
        lambda p: p.update(inputs="not-a-list"),
    ],
)
def test_infer_bad_request(mutate):
    payload = valid_payload()
    mutate(payload)
    # content= instead of json=: the test client refuses to serialize NaN/Inf
    r = client.post(
        INFER_URL,
        content=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 400, r.text
    assert "error" in r.json()


def test_infer_malformed_json():
    r = client.post(
        INFER_URL, content=b"{not json", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 400


def test_infer_empty_body():
    r = client.post(INFER_URL, content=b"")
    assert r.status_code == 400


def test_infer_non_object_body():
    r = client.post(INFER_URL, json=[1, 2, 3])
    assert r.status_code == 400


def test_infer_body_too_large():
    r = client.post(INFER_URL, content=b"x" * (1 << 20) + b" ")
    assert r.status_code == 413


def test_real_mnist_digit_accuracy():
    from pathlib import Path

    sample = json.loads(
        (Path(__file__).parent / "data" / "sample_digit.json").read_text(encoding="utf-8")
    )
    r = client.post(INFER_URL, json=valid_payload(sample["data"]))
    assert r.status_code == 200
    (out,) = r.json()["outputs"]
    predicted = max(range(10), key=lambda i: out["data"][i])
    assert predicted == sample["label"]


def test_infer_extreme_values_no_crash():
    r = client.post(INFER_URL, json=valid_payload([3.4e38] * 784))
    assert r.status_code == 200
    (out,) = r.json()["outputs"]
    assert len(out["data"]) == 10