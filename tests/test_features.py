"""Feature-store tests.

Unit tests run everywhere; live tests require a real Postgres and are enabled
by setting FEATURE_DB_HOST/FEATURE_DB_USER/FEATURE_DB_PASSWORD (see README).
"""
import os

import pytest
from fastapi.testclient import TestClient

from app.featuredb import FeatureDBError, parse_vector
from app.main import app

client = TestClient(app)
INFER_URL = "/v2/models/mnist-12/infer"

LIVE = bool(os.environ.get("FEATURE_DB_HOST"))


def feature_payload(feature_id="digit-7", **extra):
    payload = {
        "id": "feat-1",
        "inputs": [{"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28]}],
        "parameters": {"feature_id": feature_id},
    }
    payload.update(extra)
    return payload


def test_parse_vector_ok():
    v = parse_vector("{" + ",".join(["0.5"] * 784) + "}")
    assert v == [0.5] * 784


@pytest.mark.parametrize("bad", ["", "[]", "{1,2}", "{" + ",".join(["x"] * 784) + "}"])
def test_parse_vector_bad(bad):
    with pytest.raises(FeatureDBError):
        parse_vector(bad)


@pytest.mark.parametrize("fid", ["a b", "'; DROP TABLE features;--", "", "x" * 65, 123])
def test_bad_feature_id_400(fid):
    r = client.post(INFER_URL, json=feature_payload(fid))
    assert r.status_code == 400, r.text


@pytest.mark.skipif(LIVE, reason="feature store is configured in this run")
def test_feature_id_without_db_configured_400():
    r = client.post(INFER_URL, json=feature_payload())
    assert r.status_code == 400
    assert "not configured" in r.json()["error"]


@pytest.mark.skipif(not LIVE, reason="live Postgres not configured")
def test_live_digit7_predicted_7():
    r = client.post(INFER_URL, json=feature_payload("digit-7"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["parameters"]["feature_id"] == "digit-7"
    assert body["parameters"]["feature_label"] == 7
    logits = body["outputs"][0]["data"]
    assert max(range(10), key=lambda i: logits[i]) == 7


@pytest.mark.skipif(not LIVE, reason="live Postgres not configured")
def test_live_unknown_feature_404():
    r = client.post(INFER_URL, json=feature_payload("no-such-feature"))
    assert r.status_code == 404