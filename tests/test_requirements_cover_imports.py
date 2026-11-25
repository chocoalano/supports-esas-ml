"""Every third-party import is provided by the requirements file meant to provide it.

`requirements-test.txt` is the light install the README offers for running the suite. It once
lacked uvicorn while six test modules imported it at the top: `make install-test && make test`
ended in collection errors, and nothing noticed, because the venv everybody actually used had
been built from the full set. These tests read the imports and the requirement files and compare
them, so a new import cannot arrive without the line that installs it.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent

#: Import name -> distribution name, where the two differ.
DISTRIBUTION = {
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "edge_tts": "edge-tts",
    "faster_whisper": "faster-whisper",
    "pydantic_settings": "pydantic-settings",
}
#: Imported directly, installed by a declared requirement that cannot work without it.
PROVIDED_BY = {
    "starlette": "fastapi",
    "ctranslate2": "faster-whisper",
    # pytest declares `packaging`; this file is the only place that imports it.
    "packaging": "pytest",
}
#: The legacy Face provider: its own requirements file, never the default install.
LEGACY = {"insightface"}


def requirements(name: str) -> dict[str, Requirement]:
    """The requirements a file installs, by canonical name, `-r` includes followed."""
    found: dict[str, Requirement] = {}
    for raw in (ROOT / name).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r"):
            found.update(requirements(line[2:].strip()))
            continue
        requirement = Requirement(line)
        found[canonicalize_name(requirement.name)] = requirement

    return found


def local_modules() -> set[str]:
    """Top-level names that are this repository's own code."""
    names = {"app", "tests"}
    for directory in (ROOT / "scripts", ROOT / "tests"):
        names |= {path.stem for path in directory.glob("*.py")}

    return names


def third_party_imports(directory: str) -> dict[str, str]:
    """Top-level third-party module -> one file that imports it."""
    local = local_modules()
    found: dict[str, str] = {}
    for path in sorted((ROOT / directory).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top not in sys.stdlib_module_names and top not in local:
                    found.setdefault(top, str(path.relative_to(ROOT)))

    return found


def missing(directory: str, requirement_file: str, *, skip: set[str] = frozenset()) -> dict:
    declared = requirements(requirement_file)
    absent = {}
    for module, where in third_party_imports(directory).items():
        if module in skip:
            continue
        distribution = PROVIDED_BY.get(module) or DISTRIBUTION.get(module, module)
        if canonicalize_name(distribution) not in declared:
            absent[module] = where

    return absent


def test_the_light_install_provides_everything_the_suite_imports():
    assert missing("tests", "requirements-test.txt") == {}


def test_the_runtime_install_provides_everything_the_application_imports():
    assert missing("app", "requirements.txt", skip=LEGACY) == {}


def test_the_legacy_provider_is_installed_by_its_own_file_and_no_other():
    assert "insightface" in requirements("requirements-legacy-insightface.txt")
    for name in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt"):
        assert "insightface" not in requirements(name), name


def test_the_light_install_resolves_to_the_versions_production_runs():
    """A package both files name has one range. The light set once allowed OpenCV 5 and any
    NumPy while the runtime capped both: a green suite on a stack production never runs."""
    runtime, light = requirements("requirements.txt"), requirements("requirements-test.txt")
    different = {
        name: (str(light[name].specifier), str(runtime[name].specifier))
        for name in sorted(set(runtime) & set(light))
        if (light[name].specifier, light[name].extras)
        != (runtime[name].specifier, runtime[name].extras)
    }

    assert different == {}


def test_development_adds_only_tools_to_the_runtime_set():
    runtime, development = requirements("requirements.txt"), requirements("requirements-dev.txt")

    assert set(runtime) <= set(development)
    assert set(development) - set(runtime) == {"pytest", "httpx", "ruff"}
