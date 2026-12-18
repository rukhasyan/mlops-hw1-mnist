"""Print model I/O signature and benchmark the onnx reference evaluator."""
import time
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "mnist-12.onnx"


def main() -> None:
    model = onnx.load(str(MODEL_PATH))
    onnx.checker.check_model(model)
    print("ir_version:", model.ir_version)
    print("opset:", [(o.domain, o.version) for o in model.opset_import])
    print("producer:", model.producer_name, model.producer_version)
    for inp in model.graph.input:
        t = inp.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in t.shape.dim]
        print("input:", inp.name, onnx.TensorProto.DataType.Name(t.elem_type), dims)
    for out in model.graph.output:
        t = out.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in t.shape.dim]
        print("output:", out.name, onnx.TensorProto.DataType.Name(t.elem_type), dims)

    sess = ReferenceEvaluator(str(MODEL_PATH))
    x = np.random.rand(1, 1, 28, 28).astype(np.float32)
    (y,) = sess.run(None, {"Input3": x})
    print("output sample:", np.round(y, 3))

    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        sess.run(None, {"Input3": x})
    dt = (time.perf_counter() - t0) / n
    print(f"mean inference: {dt * 1000:.2f} ms  (~{1 / dt:.0f} req/s single thread)")


if __name__ == "__main__":
    main()