"""Feature-store (Redis) tests.

Unit tests run everywhere with a faked Redis reply; live tests require a real
Redis and are enabled by setting FEATURE_DB_HOST/FEATURE_DB_PASSWORD.
"""
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.featuredb as featuredb
import app.main as main
from app.featuredb import FeatureDBError

client = TestClient(main.app)
INFER_URL = "/v2/models/mnist-12/infer"

LIVE = bool(os.environ.get("FEATURE_DB_HOST"))
SAMPLE = json.loads(
    (Path(__file__).parent / "data" / "sample_digit.json").read_text(encoding="utf-8")
)


def payload():
    return {
        "id": "feat-1",
        "inputs": [
            {
                "name": "Input3",
                "datatype": "FP32",
                "shape": [1, 1, 28, 28],
                "data": SAMPLE["data"],
            }
        ],
    }


def argmax(resp):
    data = resp.json()["outputs"][0]["data"]
    return max(range(10), key=lambda i: data[i])


@pytest.fixture
def store_configured(monkeypatch):
    monkeypatch.setattr(main.feature_store, "host", "fake-redis")
    monkeypatch.setattr(main.feature_store, "password", "x")
    monkeypatch.setattr(main.feature_store, "key", "features")


def test_override_changes_prediction(store_configured, monkeypatch):
    monkeypatch.setattr(featuredb.RedisClient, "get", lambda self, key: None)
    baseline = client.post(INFER_URL, json=payload())
    assert baseline.status_code == 200
    assert argmax(baseline) == SAMPLE["label"]
    assert "parameters" not in baseline.json()

    monkeypatch.setattr(
        featuredb.RedisClient, "get", lambda self, key: json.dumps([0.0] * 784)
    )
    r = client.post(INFER_URL, json=payload())
    assert r.status_code == 200
    assert r.json()["parameters"] == {"feature_source": "redis", "feature_key": "features"}
    assert r.json()["outputs"][0]["data"] != baseline.json()["outputs"][0]["data"]


@pytest.mark.parametrize(
    "value",
    ["not json", json.dumps([0.0] * 10), json.dumps(["x"] * 784), json.dumps([True] * 784)],
)
def test_invalid_value_ignored(store_configured, monkeypatch, value):
    monkeypatch.setattr(featuredb.RedisClient, "get", lambda self, key: value)
    r = client.post(INFER_URL, json=payload())
    assert r.status_code == 200
    assert argmax(r) == SAMPLE["label"]
    assert "parameters" not in r.json()


def test_missing_key_ignored(store_configured, monkeypatch):
    monkeypatch.setattr(featuredb.RedisClient, "get", lambda self, key: None)
    r = client.post(INFER_URL, json=payload())
    assert r.status_code == 200
    assert argmax(r) == SAMPLE["label"]


def test_redis_down_falls_back(store_configured, monkeypatch):
    def boom(self, key):
        raise FeatureDBError("connection refused")

    monkeypatch.setattr(featuredb.RedisClient, "get", boom)
    r = client.post(INFER_URL, json=payload())
    assert r.status_code == 200
    assert argmax(r) == SAMPLE["label"]


@pytest.mark.skipif(not LIVE, reason="live Redis not configured")
def test_live_redis_override_and_delete():
    db = featuredb.RedisClient(
        os.environ["FEATURE_DB_HOST"],
        int(os.environ.get("FEATURE_DB_PORT", "6379")),
        os.environ.get("FEATURE_DB_PASSWORD", ""),
    )
    key = os.environ.get("FEATURE_DB_KEY", "features")
    db.delete(key)
    baseline = client.post(INFER_URL, json=payload())
    assert baseline.status_code == 200
    assert argmax(baseline) == SAMPLE["label"]
    assert "parameters" not in baseline.json()

    db.set(key, json.dumps([0.0] * 784))
    try:
        r = client.post(INFER_URL, json=payload())
        assert r.status_code == 200
        assert r.json()["parameters"]["feature_key"] == key
        assert r.json()["outputs"][0]["data"] != baseline.json()["outputs"][0]["data"]
    finally:
        db.delete(key)