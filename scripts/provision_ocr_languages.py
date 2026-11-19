#!/usr/bin/env python3
"""Put the OCR language data on disk before the OCR runtime starts, and prove it reads.

The OCR runtime never downloads anything: a language whose data is not on disk is a 503 that
names it. This script is the one step in a deployment that is allowed to reach the network.

    sudo -u fsa /opt/fsa/.venv/bin/python scripts/provision_ocr_languages.py \\
        --env-file /etc/fsa/ocr.env

It reads FSA_OCR_TESSDATA_DIR, FSA_OCR_TESSERACT_BINARY and the language lists from that file -
the same file the service reads, so what is provisioned is what will be loaded - then:

1. downloads `<lang>.traineddata` (and `osd`, which turning a sideways page upright needs) from
   the `tessdata_fast` repository at a pinned tag, into the directory, writing each file
   atomically and only after its SHA-256 matches the one pinned below;
2. runs the service's own readiness check against the directory.

Exit status 0 means the OCR runtime will find these languages. The Tesseract program itself is
installed with the operating system's package manager (`apt install tesseract-ocr`,
`brew install tesseract`), not by this script.

`tessdata_fast` (Apache-2.0) is the smaller, faster set of models; a deployment that wants the
`best` set provisions it by hand into the same directory.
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

TAG = "4.1.0"
URL = "https://github.com/tesseract-ocr/tessdata_fast/raw/%s/%s.traineddata"
#: Verified when this was written; a file that differs is refused, not installed.
SHA256 = {
    "eng": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
    "ind": "69786901da87ab8766c1ea7fbb10b28f2110c14da3f6c8f2735df131fba95d88",
    "osd": "9cf5d576fcc47564f11265841e5ca839001e7e6f38ff7f7aacf46d15a96b00ff",
}


def settings_from(env_file: str | None):
    from app.core.config import Settings

    # Role forced to ocr: the file is validated as the OCR runtime will read it.
    os.environ["FSA_RUNTIME_ROLE"] = "ocr"

    return Settings(_env_file=env_file)


def fetch(language: str, directory: Path) -> str:
    target = directory / f"{language}.traineddata"
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256[language]:
        return "already present"

    with urllib.request.urlopen(URL % (TAG, language), timeout=120) as response:  # noqa: S310
        data = response.read()

    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256[language]:
        raise SystemExit(
            f"{language}: the download does not match the pinned hash "
            f"({digest[:12]}... != {SHA256[language][:12]}...); nothing was installed."
        )

    # Written beside the target and moved into place, so a reader never sees half a model.
    descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".part")
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.replace(temporary, target)

    return f"downloaded ({len(data)} bytes)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--env-file", help="The OCR runtime's env file.")
    parser.add_argument(
        "--verify-only", action="store_true", help="Do not download; only check readiness."
    )
    args = parser.parse_args()

    settings = settings_from(args.env_file)
    if not settings.ocr_tessdata_dir:
        parser.error(
            "FSA_OCR_TESSDATA_DIR is not set. Production keeps language data in a persistent "
            "directory it names."
        )

    directory = Path(settings.ocr_tessdata_dir)
    wanted = sorted({*settings.ocr_default_languages, *settings.ocr_allowed_languages, "osd"})
    unknown = [code for code in wanted if code not in SHA256]
    if unknown and not args.verify_only:
        parser.error(
            "No pinned hash for: " + ", ".join(unknown) + ". Provision those by hand, or add "
            "their hashes to SHA256 in this script after checking them."
        )

    report: dict[str, str] = {}
    if not args.verify_only:
        directory.mkdir(parents=True, exist_ok=True)
        for code in wanted:
            report[code] = fetch(code, directory)

    from app.services.ocr.tesseract import TesseractEngine

    engine = TesseractEngine(settings)
    status = engine.readiness()
    print(
        json.dumps(
            {
                "tessdata_dir": str(directory),
                "files": report,
                "engine": engine.name,
                "engine_version": engine.version(),
                "languages_installed": list(status.languages),
                "ready": status.ready,
                "reason": status.reason,
            },
            indent=2,
        )
    )
    if not status.ready:
        raise SystemExit(f"not ready: {status.reason}")


if __name__ == "__main__":
    main()
