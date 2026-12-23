"""ONNX inference backend.

Runs the model with the reference evaluator shipped inside the `onnx`
package, so the runtime dependency list stays exactly:
fastapi, uvicorn, onnx (+ its transitive numpy/protobuf).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

logger = logging.getLogger("kserve-mnist")

MODEL_NAME = os.environ.get("MODEL_NAME", "mnist-12")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "2")
PLATFORM = "onnx_reference"

_DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "mnist-12.onnx"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", _DEFAULT_MODEL_PATH))
# The model file may arrive on a PVC after the pod starts (download Job).
MODEL_LOAD_TIMEOUT = float(os.environ.get("MODEL_LOAD_TIMEOUT", "180"))

INPUT_NAME = "Input3"
INPUT_SHAPE = [1, 1, 28, 28]
INPUT_DATATYPE = "FP32"
OUTPUT_NAME = "Plus214_Output_0"
OUTPUT_SHAPE = [1, 10]
OUTPUT_DATATYPE = "FP32"

MODEL_METADATA = {
    "name": MODEL_NAME,
    "versions": [MODEL_VERSION],
    "platform": PLATFORM,
    "inputs": [
        {"name": INPUT_NAME, "datatype": INPUT_DATATYPE, "shape": INPUT_SHAPE}
    ],
    "outputs": [
        {"name": OUTPUT_NAME, "datatype": OUTPUT_DATATYPE, "shape": OUTPUT_SHAPE}
    ],
}


def _wait_for_model(path: Path) -> None:
    if path.exists():
        return
    logger.info("model file %s not found yet; waiting up to %.0fs", path, MODEL_LOAD_TIMEOUT)
    deadline = time.monotonic() + MODEL_LOAD_TIMEOUT
    while not path.exists():
        if time.monotonic() > deadline:
            raise FileNotFoundError(f"model file {path} did not appear within {MODEL_LOAD_TIMEOUT}s")
        time.sleep(2)
    logger.info("model file %s appeared", path)


class ModelRunner:
    def __init__(self, path: Path = MODEL_PATH) -> None:
        _wait_for_model(path)
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        self._sess = ReferenceEvaluator(model)
        self._lock = threading.Lock()

    def run(self, data: list[float]) -> list[float]:
        x = np.asarray(data, dtype=np.float32).reshape(INPUT_SHAPE)
        with self._lock:
            (y,) = self._sess.run(None, {INPUT_NAME: x})
        return np.asarray(y, dtype=np.float32).reshape(-1).tolist()


runner = ModelRunner()