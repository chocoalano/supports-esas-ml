#!/usr/bin/env python3
"""The arithmetic of `scripts/linux_validation.sh`, where it can be tested.

These were Python programs written inside a shell script: nothing ran them until the script ran,
and the script runs on a Linux host nobody has yet had. As a file they are imported and exercised
by the suite (tests/test_ops_scripts.py); the shell script only calls them.

    validation_helpers.py drift <base-freeze> <feature-freeze> <out.json>
        Compare two `pip freeze` outputs. A package both installs have at different versions is
        drift (exit 1). A package only the base had is reported, not failed: the legacy model
        package and what it pulled in left the default install on purpose.

    validation_helpers.py versions [--legacy]
        Import the native libraries and print the versions of the stack, as JSON. `--legacy`
        also imports the legacy Face provider's package.

    validation_helpers.py same-scores <first.json> <other.json> [...]
        Compare the `cases` of smoke_face.py outputs: same engine, same photographs, same
        scores - or exit 1. Only for runs of ONE engine; scores of two engines are not
        comparable and are never compared here.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

#: Native libraries a full install must be able to import, each in the same interpreter.
MODULES = (
    "av",
    "cv2",
    "edge_tts",
    "faster_whisper",
    "onnxruntime",
    "pypdfium2",
    "PIL",
    "tokenizers",
)
#: Only where requirements-legacy-insightface.txt was installed.
LEGACY_MODULES = ("insightface",)
PACKAGES = (
    "numpy", "onnxruntime", "opencv-python-headless", "av", "faster-whisper", "ctranslate2",
    "edge-tts", "huggingface-hub", "tokenizers", "pypdfium2", "pillow", "fastapi", "starlette",
    "pydantic", "pydantic-settings", "uvicorn", "anyio",
)  # fmt: skip
LEGACY_PACKAGES = ("insightface",)


def pins(path: Path) -> dict[str, str]:
    """`name==version` lines of a `pip freeze`, names normalised."""
    found: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, pinned = line.strip().split("==", 1)
            found[name.lower().replace("_", "-").replace(".", "-")] = pinned

    return found


def drift(base_file: Path, feature_file: Path, out: Path) -> int:
    base, feature = pins(base_file), pins(feature_file)
    moved = {
        name: [pinned, feature[name]]
        for name, pinned in sorted(base.items())
        if name in feature and feature[name] != pinned
    }
    report = {
        "drift": moved,
        "only_in_base": sorted(set(base) - set(feature)),
        "added": sorted(set(feature) - set(base)),
    }
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    return 1 if moved else 0


def versions(legacy: bool) -> int:
    for module in (*MODULES, *(LEGACY_MODULES if legacy else ())):
        importlib.import_module(module)

    report = {"python": platform.python_version(), "platform": platform.platform()}
    for name in (*PACKAGES, *(LEGACY_PACKAGES if legacy else ())):
        try:
            report[name] = version(name)
        except PackageNotFoundError:
            report[name] = None
    print(json.dumps(report, indent=2))

    return 1 if any(value is None for value in report.values()) else 0


def same_scores(files: list[Path]) -> int:
    first, *others = files
    reference = json.loads(first.read_text())["cases"]
    verdict = {
        f"{other.name}_equals_{first.name}": json.loads(other.read_text())["cases"] == reference
        for other in others
    }
    print(json.dumps(verdict, indent=2))

    return 0 if all(verdict.values()) else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("drift")
    command.add_argument("base", type=Path)
    command.add_argument("feature", type=Path)
    command.add_argument("out", type=Path)
    command = commands.add_parser("versions")
    command.add_argument("--legacy", action="store_true")
    command = commands.add_parser("same-scores")
    command.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "drift":
        sys.exit(drift(args.base, args.feature, args.out))
    if args.command == "versions":
        sys.exit(versions(args.legacy))
    if len(args.files) < 2:
        parser.error("same-scores needs at least two files")
    sys.exit(same_scores(args.files))


if __name__ == "__main__":
    main()
