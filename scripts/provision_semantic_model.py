#!/usr/bin/env python3
"""Put the local embedding model on disk before the OCR runtime starts, and prove it ranks.

The OCR runtime never downloads anything: `FSA_OCR_SEMANTIC_ENABLED` with no model on disk is a
runtime that matches fields on the lexicon alone and says so. This script is the one step in a
deployment that is allowed to reach the network.

    sudo -u fsa /opt/fsa/.venv/bin/python scripts/provision_semantic_model.py \\
        --env-file /etc/fsa/ocr.env

It reads FSA_OCR_SEMANTIC_MODEL_DIR from that file - the file the service reads - then:

1. downloads `model_quantized.onnx` (int8) and `tokenizer.json` from the pinned revision of
   `Xenova/multilingual-e5-small`, writing each atomically and only after its SHA-256 matches
   the one pinned below;
2. loads them with the service's own loader and checks that the model ranks a field name
   nearer the label that names it than a label that does not.

The weights are an ONNX int8 conversion of `intfloat/multilingual-e5-small`, which is MIT
licensed. The conversion repository does not restate a licence in its own metadata, so a
deployment that redistributes the file should have its provenance reviewed. The model is
~118 MB and needs about 640 MB of resident memory in this service's process (measured).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPOSITORY = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
URL = "https://huggingface.co/%s/resolve/%s/%s"
#: (name on disk, path in the repository, SHA-256 verified when this was written)
FILES = (
    (
        "model_quantized.onnx",
        "onnx/model_quantized.onnx",
        "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    ),
    (
        "tokenizer.json",
        "tokenizer.json",
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
)


def settings_from(env_file: str | None):
    from app.core.config import Settings

    os.environ["FSA_RUNTIME_ROLE"] = "ocr"

    return Settings(_env_file=env_file)


def fetch(name: str, remote: str, digest: str, directory: Path) -> str:
    target = directory / name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        return "already present"

    with urllib.request.urlopen(URL % (REPOSITORY, REVISION, remote), timeout=300) as response:  # noqa: S310
        data = response.read()

    found = hashlib.sha256(data).hexdigest()
    if found != digest:
        raise SystemExit(
            f"{name}: the download does not match the pinned hash "
            f"({found[:12]}... != {digest[:12]}...); nothing was installed."
        )

    descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".part")
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.replace(temporary, target)

    return f"downloaded ({len(data)} bytes)"


def check(directory: Path) -> dict:
    """The model is the one pinned, loads here, and ranks as a model should."""
    from app.services.ocr.fields.semantic import OnnxEmbeddingScorer

    scorer = OnnxEmbeddingScorer.from_directory(directory, threads=1)
    field, near, far = scorer.embed(["tanggal lahir", "Date of Birth", "Total Pembayaran"])
    near_score, far_score = float(field @ near), float(field @ far)

    return {
        "loads": True,
        "near_label_similarity": round(near_score, 3),
        "far_label_similarity": round(far_score, 3),
        "ranks_correctly": near_score > far_score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--env-file", help="The OCR runtime's env file.")
    parser.add_argument("--directory", help="Overrides FSA_OCR_SEMANTIC_MODEL_DIR.")
    parser.add_argument("--verify-only", action="store_true", help="Do not download.")
    args = parser.parse_args()

    configured = settings_from(args.env_file).ocr_semantic_model_dir
    target = args.directory or configured
    if not target:
        parser.error("FSA_OCR_SEMANTIC_MODEL_DIR is not set (or pass --directory).")

    directory = Path(target)
    report: dict[str, str] = {}
    if not args.verify_only:
        directory.mkdir(parents=True, exist_ok=True)
        for name, remote, digest in FILES:
            report[name] = fetch(name, remote, digest, directory)

    for name, _, digest in FILES:
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name}: missing or not the pinned file in {directory}")

    result = check(directory)
    print(json.dumps({"directory": str(directory), "files": report, **result}, indent=2))
    if not result["ranks_correctly"]:
        raise SystemExit("the model loaded but does not rank as expected")


if __name__ == "__main__":
    main()
