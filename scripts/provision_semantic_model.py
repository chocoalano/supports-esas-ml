#!/usr/bin/env python3
"""Put the local embedding model on disk before the OCR runtime starts, and prove what it is.

The OCR runtime never downloads anything: `FSA_OCR_SEMANTIC_ENABLED` with no model on disk is a
runtime that matches fields on the lexicon alone and says so. This script is the one step in a
deployment that is allowed to reach the network, and it only reaches the model's own publisher:

    sudo -u faceapi /opt/face-api/venv/bin/python scripts/provision_semantic_model.py \\
        --env-file /opt/face-api/ocr.env

Run it as the user the service runs as (or any user: the files are installed world-readable,
mode 0644, so the service can read what another account provisioned).

1. downloads two files from the *publisher's* repository, `intfloat/multilingual-e5-small`, at a
   pinned revision - the publisher's own int8 ONNX export and its tokenizer, not a third party's
   conversion - writing each atomically and only after its SHA-256 matches the one pinned below
   (which is also the hash the publisher's repository lists for the file);
2. writes `model_manifest.json` beside them: repository, revision, upstream path and digest of
   each file, the licence the publisher declares, and what is *not* settled about using it. The
   service refuses a model directory without a manifest, and refuses one whose files no longer
   match it (checked once, at load);
3. loads the files with the service's own loader and checks that the model ranks a field name
   nearer the label that names it than one that does not.

Licence and what it does not settle. The publisher's model card declares `license: mit`, which
permits commercial use of the weights. The same card lists the data the model was trained and
fine-tuned on, which includes MS MARCO, and MS MARCO's own terms say its datasets are "intended
for non-commercial research purposes only" (https://microsoft.github.io/msmarco/) and recommend
an independent legal review of "research outputs in your products or services". Whether those
terms reach a model trained on the data is a legal question this project has not answered, so the
model is **not authorised for a commercial release** until someone has: the manifest says so, the
model is off by default, and every other part of the service works without it
(`FSA_OCR_SEMANTIC_ENABLED=false`).

`--verify-only` checks an existing directory against its manifest without touching the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPOSITORY = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
URL = "https://huggingface.co/%s/resolve/%s/%s"
#: (name on disk, path in the publisher's repository, SHA-256, size). The digests are the ones
#: the publisher's repository lists for these files.
FILES = (
    (
        "model_quantized.onnx",
        "onnx/model_qint8_avx512_vnni.onnx",
        "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
        118346824,
    ),
    (
        "tokenizer.json",
        "tokenizer.json",
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        17082730,
    ),
)
MODEL_CARD_SHA256 = "0038de97aee16258cecbad7ffda4b4febd6953e747a00e0ddbc8e6ed241e9c1c"
LICENCE_STATEMENT = {
    "declared_by_publisher": "mit",
    "where": f"model card of {REPOSITORY} @ {REVISION} (README.md, sha256 {MODEL_CARD_SHA256})",
    "commercial_release": "NOT AUTHORISED",
    "why": (
        "The card lists MS MARCO among the fine-tuning data; MS MARCO's terms state its "
        "datasets are 'intended for non-commercial research purposes only'. Whether that "
        "reaches the weights has not been reviewed. Obtain an independent legal review "
        "before any commercial release, or run with FSA_OCR_SEMANTIC_ENABLED=false."
    ),
}


def settings_from(env_file: str | None):
    from app.core.config import Settings

    os.environ["FSA_RUNTIME_ROLE"] = "ocr"

    return Settings(_env_file=env_file)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)

    return digest.hexdigest()


def fetch(name: str, remote: str, digest: str, directory: Path) -> str:
    target = directory / name
    if target.exists() and sha256_of(target) == digest:
        return "already present"

    url = URL % (REPOSITORY, REVISION, remote)
    with urllib.request.urlopen(url, timeout=300) as response:  # noqa: S310
        data = response.read()

    found = hashlib.sha256(data).hexdigest()
    if found != digest:
        raise SystemExit(
            f"{name}: the download does not match the pinned hash "
            f"({found[:12]}... != {digest[:12]}...); nothing was installed."
        )

    # Beside the target and moved into place, so a reader never sees half a model. `mkstemp`
    # makes the file 0600 and a rename keeps that: provisioned as root, the model was unreadable
    # to the service user while this script - still root - reported that it loads.
    handle, temporary = tempfile.mkstemp(dir=directory, suffix=".part")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise

    return f"downloaded ({len(data)} bytes)"


def write_manifest(directory: Path) -> Path:
    artifacts = {
        name: {
            "upstream_path": remote,
            "sha256": digest,
            "size": size,
        }
        for name, remote, digest, size in FILES
    }
    manifest = {
        "schema": 1,
        "source": {
            "repository": REPOSITORY,
            "revision": REVISION,
            "url": f"https://huggingface.co/{REPOSITORY}/tree/{REVISION}",
            "artifact": "the publisher's own int8 ONNX export and tokenizer, unconverted",
        },
        "model": "multilingual-e5-small (int8, ONNX Runtime CPU)",
        "licence": LICENCE_STATEMENT,
        "artifacts": artifacts,
        "provisioned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "provisioned_by": "scripts/provision_semantic_model.py",
    }
    path = directory / "model_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return path


def check(directory: Path) -> dict:
    """The model is the one pinned, loads here, and ranks as a model should."""
    from app.services.ocr.fields.semantic import OnnxEmbeddingScorer, verify_manifest

    problem = verify_manifest(directory)
    if problem:
        raise SystemExit(f"manifest check failed: {problem}")

    scorer = OnnxEmbeddingScorer.from_directory(directory, threads=1)
    field, near, far = scorer.embed(["tanggal lahir", "Date of Birth", "Total Pembayaran"])
    near_score, far_score = float(field @ near), float(field @ far)

    return {
        "manifest_matches_files": True,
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
    parser.add_argument("--verify-only", action="store_true", help="Do not download or rewrite.")
    args = parser.parse_args()

    configured = settings_from(args.env_file).ocr_semantic_model_dir
    target = args.directory or configured
    if not target:
        parser.error("FSA_OCR_SEMANTIC_MODEL_DIR is not set (or pass --directory).")

    directory = Path(target)
    report: dict[str, str] = {}
    if not args.verify_only:
        directory.mkdir(parents=True, exist_ok=True)
        for name, remote, digest, _ in FILES:
            report[name] = fetch(name, remote, digest, directory)
        report["model_manifest.json"] = f"written ({write_manifest(directory).name})"

    result = check(directory)
    print(json.dumps({"directory": str(directory), "files": report, **result}, indent=2))
    if not result["ranks_correctly"]:
        raise SystemExit("the model loaded but does not rank as expected")


if __name__ == "__main__":
    main()
