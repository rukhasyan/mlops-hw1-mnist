"""Send the real MNIST sample to a running server and print the prediction.

Usage: python scripts/demo.py --base-url http://localhost:8080
"""
import argparse
import json
import math
import urllib.request
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[1] / "tests" / "data" / "sample_digit.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8080")
    args = parser.parse_args()

    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    payload = {
        "id": "demo-1",
        "inputs": [
            {
                "name": "Input3",
                "datatype": "FP32",
                "shape": [1, 1, 28, 28],
                "data": sample["data"],
            }
        ],
    }
    req = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/v2/models/mnist-12/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read())
    logits = body["outputs"][0]["data"]
    probs = [math.exp(v) for v in logits]
    total = sum(probs)
    probs = [p / total for p in probs]
    predicted = max(range(10), key=lambda i: probs[i])
    print(f"true label: {sample['label']}")
    print(f"predicted:  {predicted}  (p={probs[predicted]:.4f})")
    print("probabilities:", [round(p, 4) for p in probs])


if __name__ == "__main__":
    main()