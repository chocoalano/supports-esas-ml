#!/usr/bin/env python3
"""Put the face models on disk before the Face runtime starts, and prove they load.

The Face runtime never downloads anything: a directory without the pinned files is a 503 that says
which file is missing. This script is the one step of a deployment allowed to reach the network.

    sudo -u faceapi /opt/face-api/venv/bin/python scripts/provision_face_models.py \\
        --dir /opt/face-api/models/face       # or --env-file /opt/face-api/app/.env

It fetches YuNet (detection) and SFace (embedding) from the OpenCV Zoo *at the commit pinned in
`app/services/face_models.py`* - Git LFS serves the bytes, the repository holds a pointer - and
writes each file atomically, and only after its SHA-256 equals the pin. A file that already matches
is left alone. Then it writes `model_manifest.json` (what these files are, where they came from, and
what is *not* established about using them) and loads them through the service's own engine.

What this does NOT do: it does not make the weights licensed for commercial use. The manifest says
`commercial_use: unverified`, because it is, and the engine will not run the models until the
operator sets `FSA_FACE_MODEL_LICENSE_ACK` (see the README, "Face engine" - "Status lisensi
komersial"). `--check-load` sets the acknowledgement for this process only, to prove the files
load; it changes nothing on disk.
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

from app.services import face_models  # noqa: E402


def fetch(model: face_models.ModelFile, directory: Path) -> str:
    """Install one pinned file; return what was done."""
    target = directory / model.filename
    if (
        target.is_file()
        and target.stat().st_size == model.size
        and face_models.sha256_of(target) == model.sha256
    ):
        return "already present, hash verified"

    with urllib.request.urlopen(model.url, timeout=300) as response:  # noqa: S310 - pinned https URL
        data = response.read()

    digest = hashlib.sha256(data).hexdigest()
    if len(data) != model.size or digest != model.sha256:
        raise SystemExit(
            f"{model.filename}: got {len(data)} bytes, sha256 {digest}; pinned {model.size} bytes, "
            f"{model.sha256}. Refusing to install it."
        )

    handle, name = tempfile.mkstemp(dir=directory, prefix=".part-")
    with os.fdopen(handle, "wb") as out:
        out.write(data)
    os.chmod(name, 0o644)
    os.replace(name, target)

    return "downloaded, hash verified"


def directory_from(args: argparse.Namespace) -> Path:
    if args.dir:
        return Path(args.dir).expanduser()
    if args.env_file:
        from app.core.config import Settings

        found = Settings(_env_file=args.env_file).face_model_dir
        if found:
            return Path(found).expanduser()

    raise SystemExit("Give --dir, or an --env-file that sets FSA_FACE_MODEL_DIR.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dir", help="Where the files go.")
    parser.add_argument("--env-file", help="The Face runtime's env file (for FSA_FACE_MODEL_DIR).")
    parser.add_argument("--verify-only", action="store_true", help="Do not download.")
    parser.add_argument(
        "--check-load",
        action="store_true",
        help="Also load the files through the service's engine (acknowledgement set for this "
        "process only).",
    )
    args = parser.parse_args()

    directory = directory_from(args)
    report: dict[str, str] = {}
    if not args.verify_only:
        directory.mkdir(parents=True, exist_ok=True)
        for model in face_models.MODEL_FILES:
            report[model.filename] = fetch(model, directory)
        (directory / face_models.MANIFEST_NAME).write_text(
            json.dumps(face_models.describe(), indent=1) + "\n"
        )

    problem = face_models.model_dir_problem(directory)
    result: dict[str, object] = {
        "model_dir": str(directory),
        "model_id": face_models.MODEL_ID,
        "files": report,
        "problem": problem,
        "commercial_use": face_models.COMMERCIAL_USE,
    }

    if args.check_load and problem is None:
        from app.core.config import Settings
        from app.services.face_opencv import OpenCvFaceEngine

        engine = OpenCvFaceEngine(
            Settings(
                _env_file=None,
                face_model_dir=str(directory),
                face_model_license_ack=face_models.LICENSE_ACK,
            )
        )
        engine.load()
        result["loads"] = engine.is_loaded()

    print(json.dumps(result, indent=1))
    sys.exit(0 if problem is None else 1)


if __name__ == "__main__":
    main()
