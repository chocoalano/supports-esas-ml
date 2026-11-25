"""`model_manifest.json`: what a provisioned STT model directory is supposed to hold.

Written once, by `scripts/provision_stt_model.py`, beside the model's files: each file's
size and SHA-256, the model's name, and the revision it was fetched at. Read by the engine,
which refuses a directory that has none or that no longer matches it.

There is no table of expected hashes here, and there cannot be: which model a deployment
runs is its own choice, and a revision cannot be looked up offline. What the manifest pins
is *this copy* - the files as they were when somebody provisioned and verified them - so a
copy cut short, a file replaced, or a directory that quietly became another revision is a
refusal instead of a different transcript.

Nothing here knows which engine reads the model: it is files, sizes and digests.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MANIFEST_FILE = "model_manifest.json"
SCHEMA = 1


@dataclass(frozen=True)
class Manifest:
    model: str | None
    repository: str | None
    revision: str | None
    #: name -> (sha256, size in bytes)
    artifacts: dict[str, tuple[str, int]]
    #: Digest of the manifest file itself: which manifest a verification was made against.
    fingerprint: str


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)

    return digest.hexdigest()


def model_files(directory: Path) -> list[Path]:
    """The files a manifest speaks for: everything in the directory but itself.

    Not hidden files - a download cache and an editor both leave those - and not
    directories: a model is a flat set of files.
    """
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.name != MANIFEST_FILE and not path.name.startswith(".")
    )


def build(
    directory: Path, *, model: str | None, repository: str | None, revision: str | None
) -> dict:
    """The manifest of `directory` as it is now. Reads every file: call it when provisioning."""
    return {
        "schema": SCHEMA,
        "model": model,
        "source": {"repository": repository, "revision": revision},
        "artifacts": {
            # `stat` and `open` both follow links, so a download cache - a directory of
            # links into a blob store - is recorded as the files a load would read.
            path.name: {"sha256": sha256_of(path), "size": path.stat().st_size}
            for path in model_files(directory)
        },
    }


def write(directory: Path, manifest: dict) -> Path:
    path = directory / MANIFEST_FILE
    temporary = directory / (MANIFEST_FILE + ".part")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Replaced in one step: a reader never sees half a manifest.
    temporary.replace(path)

    return path


def read(directory: Path) -> Manifest | str:
    """The manifest of `directory`, or why there is none to use - as a reason code."""
    path = directory / MANIFEST_FILE
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "model_manifest_missing"
    except OSError:
        return "model_manifest_invalid"

    try:
        content = json.loads(raw)
        source = content.get("source") or {}
        artifacts = {
            str(name): (str(entry["sha256"]), int(entry["size"]))
            for name, entry in content["artifacts"].items()
        }
        if not artifacts:
            return "model_manifest_invalid"

        return Manifest(
            model=content.get("model"),
            repository=source.get("repository"),
            revision=source.get("revision"),
            artifacts=artifacts,
            fingerprint=hashlib.sha256(raw).hexdigest(),
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return "model_manifest_invalid"


def size_problem(directory: Path, manifest: Manifest) -> str | None:
    """What a look at names and sizes finds wrong, or None. No file is opened."""
    for name, (_, size) in manifest.artifacts.items():
        try:
            found = (directory / name).stat().st_size
        except OSError:
            return f"{name} is in its manifest and not on disk"
        if found != size:
            return f"{name} is {found} bytes, its manifest says {size}"

    for path in model_files(directory):
        if path.name not in manifest.artifacts:
            # A file nobody provisioned, where the engine's library may prefer it to the
            # one that was: not something to load around.
            return f"{path.name} is on disk and not in its manifest"

    return None


def content_problem(directory: Path, manifest: Manifest) -> str | None:
    """What reading every file finds wrong, or None. Seconds for a large model: once."""
    for name, (digest, _) in manifest.artifacts.items():
        try:
            found = sha256_of(directory / name)
        except OSError:
            return f"{name} cannot be read"
        if found != digest:
            return f"{name} does not match its manifest"

    return None
