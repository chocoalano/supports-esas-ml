#!/usr/bin/env python3
# ruff: noqa: E501
"""Which third-party code the OCR runtime actually loads, and what each piece's licence says.

    PYTHONPATH=. .venv/bin/python scripts/audit_ocr_dependencies.py --tessdata <dir> \\
        --semantic-dir <dir> [--output inventory.json]

It starts the OCR application in a child process, makes it read a PNG, a text PDF and a scanned
PDF and answer a schema (so the model, Tesseract and the PDF worker really run), then lists the
distributions behind every third-party module that ended up loaded - in the service process and
in the PDF worker - with the licence each distribution declares. *Reachable* is what matters: a
package that is installed and never imported by this runtime (a Speech or Face dependency, a
download helper) is reported as absent from the OCR path, not as a risk.

A declared licence is a claim by the package, not legal advice: the column to read is
`commercial_use`, which is only `yes` for permissive and weak-copyleft licences this project has
decided it can ship without paying anyone, and `review` for everything else.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROBE = r"""
import importlib.metadata as md, json, os, sys
sys.path.insert(0, os.getcwd())
import field_corpus
from fastapi.testclient import TestClient
from app.main import create_app
from tests import ocr_samples as samples

cases = {c.id: c for c in field_corpus.build_all()}
with TestClient(create_app(), headers={"X-API-Key": "audit-key"}) as client:
    for name in ("dev-05-invoice", "dev-04-ktp", "heldout-20-invoice_2p"):
        case = cases[name]
        data, ext = field_corpus.render(case)
        client.post("/api/v1/ocr/extract-fields",
                    files={"file": ("d." + ext, data, "application/octet-stream")},
                    data={"schema": json.dumps(case.schema), "options": json.dumps(case.options)})
    client.post("/api/v1/ocr/extract", files={"file": ("d.png", samples.png(samples.render_text(["Faktur"])), "image/png")})
    scanned = samples.scanned_pdf(samples.render_text(["Faktur 14 Maret 2026"], size=(900, 1200), font_px=30))
    client.post("/api/v1/ocr/extract", files={"file": ("d.pdf", scanned, "application/pdf")})

stdlib = set(sys.stdlib_module_names)
tops = {m.split(".")[0] for m in sys.modules if not m.startswith("_")}
third = sorted(t for t in tops if t not in stdlib and t not in ("app", "tests", "field_corpus", "scripts"))
owner = md.packages_distributions()
dists = {}
for t in third:
    for d in owner.get(t, [t]):
        dists.setdefault(d, []).append(t)
print(json.dumps({"modules": third, "dists": dists}))
"""

WORKER = r"""
import importlib.metadata as md, json, os, sys
sys.path.insert(0, os.getcwd())
from app.services.ocr.pdf import PdfFile
from app.services.ocr import pdf_wire  # noqa
import tempfile
sys.path.insert(0, "scripts")
from tests import ocr_samples as samples
path = tempfile.mktemp(suffix=".pdf")
open(path, "wb").write(samples.digital_pdf(["Nomor: INV/2026/001"]))
with PdfFile(path) as pdf:
    pdf.info(0); pdf.native(0, with_words=True); pdf.render_gray(0, 72)
stdlib = set(sys.stdlib_module_names)
tops = {m.split(".")[0] for m in sys.modules if not m.startswith("_")}
third = sorted(t for t in tops if t not in stdlib and t not in ("app", "tests", "scripts"))
owner = md.packages_distributions()
dists = {}
for t in third:
    for d in owner.get(t, [t]):
        dists.setdefault(d, []).append(t)
print(json.dumps({"modules": third, "dists": dists}))
"""

PERMISSIVE = ("mit", "bsd", "apache", "isc", "psf", "python software foundation", "zlib", "hpnd",
              "mpl", "mozilla public", "unlicense", "0bsd", "bsd-3", "lgpl")  # fmt: skip
NETWORK_CAPABLE = {
    "httpx", "requests", "urllib3", "aiohttp", "websockets", "huggingface_hub", "httpcore",
    "h11", "certifi", "edge_tts", "av", "faster_whisper", "ctranslate2", "insightface", "onnx",
}  # fmt: skip


def licence_of(name: str) -> tuple[str, str]:
    import importlib.metadata as md

    meta = md.metadata(name)
    declared = meta.get("License-Expression") or ""
    if not declared:
        text = meta.get("License") or ""
        declared = text if 0 < len(text) < 120 else ""
    classifiers = [
        c.split("::")[-1].strip()
        for c in meta.get_all("Classifier") or []
        if c.startswith("License ::")
    ]
    shown = declared or "; ".join(classifiers) or "undeclared"
    low = shown.lower()
    verdict = "yes" if any(p in low for p in PERMISSIVE) else "review"

    return shown, verdict


def run(code: str, env: dict[str, str]) -> dict:
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=300
    )
    if out.returncode != 0:
        raise SystemExit(out.stderr[-2000:])

    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tessdata", required=True)
    parser.add_argument("--semantic-dir", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    base = {k: v for k, v in os.environ.items() if not k.startswith("FSA_")}
    base.update(
        PYTHONPATH=f"{ROOT}:{ROOT / 'scripts'}", PYTHONDONTWRITEBYTECODE="1",
        FSA_RUNTIME_ROLE="ocr", FSA_OCR_ENABLED="true", FSA_OCR_TESSDATA_DIR=args.tessdata,
        FSA_OCR_SEMANTIC_ENABLED="true", FSA_OCR_SEMANTIC_MODEL_DIR=args.semantic_dir,
        FSA_API_KEYS="audit:audit-key", FSA_RATE_LIMIT_PER_MINUTE="0",
    )  # fmt: skip
    service, worker = run(PROBE, base), run(WORKER, base)

    import importlib.metadata as md

    rows = []
    for where, report in (("service", service), ("pdf_worker", worker)):
        for dist, modules in sorted(report["dists"].items()):
            try:
                version = md.version(dist)
                shown, verdict = licence_of(dist)
            except md.PackageNotFoundError:
                version, shown, verdict = "?", "not a distribution", "review"
            rows.append({
                "component": dist, "version": version, "loaded_in": where, "modules": modules,
                "declared_license": shown, "commercial_use": verdict,
                "can_open_network": bool(NETWORK_CAPABLE & set(modules)),
            })  # fmt: skip

    absent = ["huggingface_hub", "requests", "httpx", "urllib3", "aiohttp", "websockets",
              "insightface", "faster_whisper", "ctranslate2", "edge_tts", "av"]  # fmt: skip
    loaded = {m for r in rows for m in r["modules"]}
    report = {
        "rows": rows,
        "network_capable_modules_loaded_on_the_ocr_path": sorted(set(absent) & loaded),
        "installed_here_but_not_loaded_on_the_ocr_path": sorted(set(absent) - loaded),
    }
    for row in rows:
        print(f"{row['loaded_in']:10} {row['component']:24} {row['version']:12} {row['commercial_use']:7} "
              f"{row['declared_license'][:48]}")  # fmt: skip
    print(
        "network-capable modules LOADED on the OCR path:",
        report["network_capable_modules_loaded_on_the_ocr_path"],
    )
    print(
        "installed but NOT loaded on the OCR path:",
        report["installed_here_but_not_loaded_on_the_ocr_path"],
    )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
