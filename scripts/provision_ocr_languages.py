#!/usr/bin/env python3
"""Put the OCR language data on disk before the OCR runtime starts, and prove it reads.

The OCR runtime never downloads anything: a language whose data is not on disk is a 503 that
names it. This script is the one step in a deployment that is allowed to reach the network.

    sudo -u faceapi /opt/face-api/venv/bin/python \\
        /opt/face-api/app/scripts/provision_ocr_languages.py --env-file /opt/face-api/ocr.env

Run it as the user the service runs as. It reads FSA_OCR_TESSDATA_DIR, FSA_OCR_TESSERACT_BINARY
and the language lists from that file - the same file the service reads, so what is provisioned
is what will be loaded - then:

1. downloads `<lang>.traineddata` (and `osd`, which turning a sideways page upright needs) from
   the `tessdata_fast` repository at a pinned tag, into the directory, writing each file
   atomically, world-readable (0644), and only after its SHA-256 matches the one pinned below.
   A file already there with the pinned hash is kept - and made readable if an earlier run left
   it 0600;
2. reads a small picture this script draws ("OCR 2026") with each language, through the
   service's own engine wrapper, and checks what comes back; `osd` is asked to load;
3. runs the service's own readiness check against the directory.

`--verify-only` downloads nothing: it checks the pinned hash of every file on disk (a language
with no pinned hash is reported as not checked), then does steps 2 and 3.

Exit status 0 means: the files are the pinned ones, every language read the picture, and the
OCR runtime - started as this user - will be ready. The Tesseract program itself is installed
with the operating system's package manager (`apt install tesseract-ocr`,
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


#: What a model file is installed as. `mkstemp` makes 0600 - readable by whoever ran the script
#: and nobody else - and a script run as root then left files the service user could not open:
#: listed by the engine, refused on every request.
FILE_MODE = 0o644
#: What the picture drawn for the reading proof says, and the part of it every pinned language
#: is required to read back.
PROOF_TEXT = "OCR 2026"
PROOF_MUST_READ = "2026"


def download(language: str) -> bytes:
    with urllib.request.urlopen(URL % (TAG, language), timeout=120) as response:  # noqa: S310
        return response.read()


def fetch(language: str, directory: Path) -> str:
    target = directory / f"{language}.traineddata"
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256[language]:
        if (target.stat().st_mode & 0o777) != FILE_MODE:
            os.chmod(target, FILE_MODE)
            return "already present, hash verified; made readable (0644)"
        return "already present, hash verified"

    data = download(language)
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
    os.chmod(temporary, FILE_MODE)
    os.replace(temporary, target)

    return f"downloaded ({len(data)} bytes), hash verified"


def verify(language: str, directory: Path) -> tuple[bool, str]:
    """Is the file on disk the pinned one? Downloads nothing and changes nothing."""
    target = directory / f"{language}.traineddata"
    if not target.is_file():
        return False, "missing"
    if language not in SHA256:
        return True, "present; not pinned, hash not checked"
    try:
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError as exc:
        return False, f"cannot be read by this user ({type(exc).__name__})"
    if digest != SHA256[language]:
        return False, f"hash does not match the pinned one ({digest[:12]}...)"
    if not target.stat().st_mode & 0o004:
        # Not a failure: it is fine when the owner is the service user. Said, because it is
        # exactly what goes wrong when it is not.
        return True, "hash verified; not world-readable (run without --verify-only to fix)"

    return True, "hash verified"


def proof_picture():  # noqa: ANN201 - an ndarray
    """A small picture of `PROOF_TEXT`, black on white, drawn here: nothing is downloaded."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (480, 120), 255)
    ImageDraw.Draw(image).text((30, 25), PROOF_TEXT, fill=0, font=ImageFont.load_default(size=56))

    return np.asarray(image)


def prove(engine, languages: list[str]) -> tuple[bool, dict[str, str]]:  # noqa: ANN001
    """Read the proof picture with each language. `osd` does not read text; it is loaded.

    A language whose hash is pinned must read the picture back; another one (provisioned by
    hand, perhaps for another script) must load and run, and what it read is reported.
    """
    from app.core.errors import AppError
    from app.services.ocr.lifecycle import Deadline

    try:
        picture = proof_picture()
    except ImportError as exc:
        picture = None
        cannot_draw = f"not read: {exc.name} is not installed here"

    said: dict[str, str] = {}
    for code in languages:
        if problem := engine.load_problem(code):
            said[code] = f"FAILED: {problem}"
            continue
        if code == "osd":
            said[code] = "loaded"
            continue
        if picture is None:
            said[code] = f"loaded; {cannot_draw}"
            continue
        try:
            words = engine.recognize(picture, (code,), Deadline(120))
        except AppError as exc:
            said[code] = f"FAILED: {exc.code}"
            continue
        text = " ".join(word.text for word in words)
        if code in SHA256 and PROOF_MUST_READ not in text:
            said[code] = f"FAILED: loaded, but read {text!r} from a picture of {PROOF_TEXT!r}"
        else:
            said[code] = f"loaded; read {text!r}"

    return not any(v.startswith("FAILED") for v in said.values()), said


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
    files_ok = True
    if args.verify_only:
        for code in wanted:
            good, report[code] = verify(code, directory)
            files_ok = files_ok and good
    else:
        directory.mkdir(parents=True, exist_ok=True)
        for code in wanted:
            report[code] = fetch(code, directory)

    from app.services.ocr.tesseract import TesseractEngine

    engine = TesseractEngine(settings)
    reads_ok, read = prove(engine, wanted)
    status = engine.readiness()
    print(
        json.dumps(
            {
                "tessdata_dir": str(directory),
                "files": report,
                "read": read,
                "engine": engine.name,
                "engine_version": engine.version(),
                "languages_installed": list(status.languages),
                "ready": status.ready,
                "reason": status.reason,
                "degraded": status.degraded,
            },
            indent=2,
        )
    )
    if not files_ok:
        raise SystemExit("not verified: a file on disk is missing or is not the pinned one")
    if not reads_ok:
        raise SystemExit("not proved: a language did not load, or did not read the picture")
    if not status.ready:
        raise SystemExit(f"not ready: {status.reason}")
    if status.degraded:
        raise SystemExit(f"ready, but not as configured: {status.degraded}")


if __name__ == "__main__":
    main()
