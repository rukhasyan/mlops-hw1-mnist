"""Download the model from Hugging Face (reproducibility helper, stdlib only)."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/onnxmodelzoo/mnist-12/resolve/main/mnist-12.onnx"
DEST = Path(__file__).resolve().parents[1] / "model" / "mnist-12.onnx"
EXPECTED_SIZE = 26143


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        data = resp.read()
    DEST.write_bytes(data)
    print(f"saved {DEST} ({len(data)} bytes, sha256={hashlib.sha256(data).hexdigest()})")
    if len(data) != EXPECTED_SIZE:
        print(f"WARNING: size differs from expected {EXPECTED_SIZE}")


if __name__ == "__main__":
    main()