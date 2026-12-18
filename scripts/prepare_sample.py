"""Fetch one real MNIST test image and store it as a v2 tensor payload.

Dev-only helper: requires `pillow` in the development venv (NOT in the image).
Output: tests/data/sample_digit.json  {"label": int, "data": [784 floats]}
"""
import json
import urllib.request
from pathlib import Path

from PIL import Image

API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=ylecun/mnist&config=mnist&split=test&offset=0&length=1"
)
DEST = Path(__file__).resolve().parents[1] / "tests" / "data" / "sample_digit.json"


def main() -> None:
    with urllib.request.urlopen(API, timeout=60) as resp:
        row = json.loads(resp.read())["rows"][0]["row"]
    label = row["label"]
    with urllib.request.urlopen(row["image"]["src"], timeout=60) as resp:
        img = Image.open(resp).convert("L").resize((28, 28))
    data = [round(p / 255.0, 6) for p in img.getdata()]
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps({"label": label, "data": data}), encoding="utf-8")
    print(f"saved {DEST}: label={label}, {len(data)} values")


if __name__ == "__main__":
    main()