"""KServe Open Inference Protocol v2 (REST) server for the MNIST-12 ONNX model.

Contract: https://github.com/kserve/open-inference-protocol
Input signature (see GET /v2/models/mnist-12):
    Input3  FP32  [1, 1, 28, 28]  — grayscale 28x28 image, values in [0, 1]
Output:
    Plus214_Output_0  FP32  [1, 10]  — raw logits for digits 0..9
"""
from __future__ import annotations

import json
import logging
import math
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .featuredb import FEATURE_ID_RE, FeatureDBError, FeatureNotFound, feature_store
from .inference import (
    INPUT_DATATYPE,
    INPUT_NAME,
    INPUT_SHAPE,
    MODEL_METADATA,
    MODEL_NAME,
    MODEL_VERSION,
    OUTPUT_NAME,
    runner,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kserve-mnist")

SERVER_NAME = "mnist-kserve"
SERVER_VERSION = os.environ.get("SERVER_VERSION", "1.0.0")
MAX_BODY_BYTES = 1 << 20  # 1 MiB; a valid request is ~10 KB
FP32_MAX = 3.4028234663852886e38
INPUT_SIZE = 784  # 1 * 1 * 28 * 28

app = FastAPI(
    title="MNIST KServe v2 inference server",
    version=SERVER_VERSION,
    description="KServe Open Inference Protocol v2 (REST) over ONNX reference runtime",
)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def check_model(model_name: str, version: str | None = None) -> JSONResponse | None:
    if model_name != MODEL_NAME:
        return error(404, f"model '{model_name}' not found")
    if version is not None and version != MODEL_VERSION:
        return error(404, f"version '{version}' of model '{model_name}' not found")
    return None


def validate_infer(
    payload: Any,
) -> tuple[list[float] | None, str | None, str | None, str | None]:
    """Return (data, request_id, feature_id, error_message). Strict per the v2 signature.

    With parameters.feature_id the input vector comes from the feature database,
    so tensor 'data' may be omitted.
    """
    if not isinstance(payload, dict):
        return None, None, None, "request body must be a JSON object"

    request_id = payload.get("id")
    if request_id is not None and not isinstance(request_id, str):
        return None, None, None, "'id' must be a string"

    inputs = payload.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != 1:
        return None, None, None, "'inputs' must be an array with exactly one tensor"
    tensor = inputs[0]
    if not isinstance(tensor, dict):
        return None, None, None, "each input tensor must be a JSON object"

    if tensor.get("name") != INPUT_NAME:
        return None, None, None, f"unknown input name; expected '{INPUT_NAME}'"
    if tensor.get("datatype") != INPUT_DATATYPE:
        return None, None, None, f"unsupported datatype; expected '{INPUT_DATATYPE}'"

    shape = tensor.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != len(INPUT_SHAPE)
        or any(isinstance(d, bool) or not isinstance(d, int) for d in shape)
        or shape != INPUT_SHAPE
    ):
        return None, None, None, f"'shape' must be {INPUT_SHAPE}"

    parameters = payload.get("parameters")
    if parameters is not None and not isinstance(parameters, dict):
        return None, None, None, "'parameters' must be a JSON object"
    feature_id = (parameters or {}).get("feature_id")
    if feature_id is not None and (
        not isinstance(feature_id, str) or not FEATURE_ID_RE.match(feature_id)
    ):
        return None, None, None, "'feature_id' must match [A-Za-z0-9_-]{1,64}"

    data = tensor.get("data")
    if feature_id is not None:
        data = None  # the vector is fetched from the feature database
    else:
        if not isinstance(data, list) or len(data) != INPUT_SIZE:
            return None, None, None, f"'data' must be a flat array of {INPUT_SIZE} numbers"
        for v in data:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None, None, None, "'data' must contain only numbers"
            if not math.isfinite(v) or abs(v) > FP32_MAX:
                return None, None, None, "'data' values must be finite and within FP32 range"

    outputs = payload.get("outputs")
    if outputs is not None:
        if not isinstance(outputs, list):
            return None, None, None, "'outputs' must be an array"
        for o in outputs:
            if not isinstance(o, dict) or o.get("name") != OUTPUT_NAME:
                return None, None, None, f"unknown output requested; expected '{OUTPUT_NAME}'"

    return data, request_id, feature_id, None


@app.get("/")
def root() -> dict:
    return {
        "service": SERVER_NAME,
        "protocol": "KServe Open Inference Protocol v2 (REST)",
        "server_metadata": "/v2",
        "model_metadata": f"/v2/models/{MODEL_NAME}",
        "docs": "/docs",
    }


@app.get("/v2")
def server_metadata() -> dict:
    return {"name": SERVER_NAME, "version": SERVER_VERSION, "extensions": []}


@app.get("/v2/health/live")
def health_live() -> dict:
    return {}


@app.get("/v2/health/ready")
def health_ready() -> dict:
    return {}


@app.get("/v2/models/{model_name}")
def model_metadata(model_name: str):
    if (err := check_model(model_name)) is not None:
        return err
    return MODEL_METADATA


@app.get("/v2/models/{model_name}/ready")
def model_ready(model_name: str):
    if (err := check_model(model_name)) is not None:
        return err
    return {}


@app.get("/v2/models/{model_name}/versions/{version}")
def model_metadata_versioned(model_name: str, version: str):
    if (err := check_model(model_name, version)) is not None:
        return err
    return MODEL_METADATA


@app.get("/v2/models/{model_name}/versions/{version}/ready")
def model_ready_versioned(model_name: str, version: str):
    if (err := check_model(model_name, version)) is not None:
        return err
    return {}


async def _infer(request: Request, model_name: str, version: str | None = None):
    if (err := check_model(model_name, version)) is not None:
        return err

    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        return error(413, "request body too large")
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return error(400, "request body is not valid JSON")

    data, request_id, feature_id, message = validate_infer(payload)
    if message is not None:
        return error(400, message)

    feature_label = None
    if feature_id is not None:
        if not feature_store.configured:
            return error(400, "feature store is not configured (FEATURE_DB_HOST)")
        try:
            data, feature_label = feature_store.fetch(feature_id)
        except FeatureNotFound as e:
            return error(404, str(e))
        except FeatureDBError as e:
            logger.warning("feature store error: %s", e)
            return error(503, f"feature store unavailable: {e}")

    try:
        logits = runner.run(data)
    except Exception:
        logger.exception("inference failed")
        return error(500, "inference failed")

    # JSON has no Inf/NaN; extreme (but valid) inputs may overflow FP32.
    safe = [v if math.isfinite(v) else None for v in logits]
    response: dict[str, Any] = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "outputs": [
            {
                "name": OUTPUT_NAME,
                "datatype": "FP32",
                "shape": [1, 10],
                "data": safe,
            }
        ],
    }
    if request_id is not None:
        response["id"] = request_id
    if feature_id is not None:
        response["parameters"] = {"feature_id": feature_id, "feature_label": feature_label}
    return response


@app.post("/v2/models/{model_name}/infer")
async def infer(request: Request, model_name: str):
    return await _infer(request, model_name)


@app.post("/v2/models/{model_name}/versions/{version}/infer")
async def infer_versioned(request: Request, model_name: str, version: str):
    return await _infer(request, model_name, version)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return error(500, "internal server error")