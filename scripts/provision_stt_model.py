"""Put the STT model on disk before the Speech runtime starts, and prove it loads offline.

The Speech runtime never downloads anything: a model that is not on disk - or that is not
the model that was provisioned - makes every transcription a 503. This script is the one
step in a deployment that is allowed to reach HuggingFace.

    sudo -u faceapi /opt/face-api/venv/bin/python scripts/provision_stt_model.py \\
        --env-file /opt/face-api/speech.env

It reads FSA_STT_MODEL, FSA_STT_MODEL_ROOT, FSA_STT_MODEL_REVISION, FSA_STT_DEVICE and
FSA_STT_COMPUTE_TYPE from that file - the same file the service reads, so what is
provisioned is what will be loaded - then:

1. downloads the model into FSA_STT_MODEL_ROOT (a no-op when already there), at
   FSA_STT_MODEL_REVISION or `--revision` when one is given, else the publisher's latest;
2. checks every downloaded file against the digest the hub stored it under;
3. writes `model_manifest.json` beside the files: each file's size and SHA-256, the model
   and the commit it resolved to. The service refuses a model directory without one, and
   one whose files no longer match it;
4. in a fresh interpreter with HF_HUB_OFFLINE=1, runs the service's own boot check - which
   reads every file against that manifest - loads the model through the service's own
   engine, and transcribes a second of generated audio.

Exit status 0 means the Speech runtime will find, verify and load this model offline. The
output names the commit: put it in the env file as FSA_STT_MODEL_REVISION, and from then on
neither this script nor the service will take another revision for the same name.

`--verify-only` does step 4 only, without touching the network. `--write-manifest` does
steps 3 and 4 for a model that is already on disk - a directory converted elsewhere and
copied here, or one provisioned before manifests existed. It records what is there, so it
vouches for nothing but that the files stay as they are now: use it for a copy you trust.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")


def settings_from(env_file: str | None):
    from app.core.config import Settings

    # Role forced to speech: the file is validated as the Speech runtime will
    # validate it, whatever else it says.
    os.environ["FSA_RUNTIME_ROLE"] = "speech"
    return Settings(_env_file=env_file) if env_file else Settings()


def download(settings, revision: str | None = None) -> Path:
    """Fetch the model's files, or find them already fetched. The only download there is."""
    from faster_whisper.utils import download_model

    if Path(settings.stt_model).is_absolute():
        return Path(settings.stt_model)

    return Path(
        download_model(
            settings.stt_model,
            cache_dir=settings.stt_model_root,
            revision=revision or settings.stt_model_revision,
        )
    )


def provision(settings, revision: str | None = None) -> Path:
    """Download, check against the hub's own digests, and write the manifest."""
    path = download(settings, revision)

    if damaged := upstream_mismatches(path):
        raise SystemExit(
            f"downloaded files do not match the digests the hub stored them under: "
            f"{', '.join(damaged)}. Delete {path} and run this again; no manifest was written."
        )

    write_manifest(settings, path, revision)

    return path


def write_manifest(settings, path: Path, revision: str | None = None) -> Path:
    from app.services.speech import model_manifest

    return model_manifest.write(
        path,
        model_manifest.build(
            path,
            model=settings.stt_model,
            repository=repository_of(settings.stt_model),
            revision=resolved_revision(path) or revision or settings.stt_model_revision,
        ),
    )


def repository_of(model: str) -> str | None:
    """Where a model name is fetched from; None for a directory that was put there by hand."""
    if Path(model).is_absolute():
        return None

    from faster_whisper import utils

    return model if "/" in model else getattr(utils, "_MODELS", {}).get(model)


def resolved_revision(path: Path) -> str | None:
    """The commit a download resolved to: the hub cache keeps each one in a directory
    named after it. A model directory of any other kind does not say."""
    if path.parent.name == "snapshots" and COMMIT.fullmatch(path.name):
        return path.name

    return None


def upstream_mismatches(path: Path) -> list[str]:
    """Downloaded files whose contents are not what the hub stored them as.

    No table of expected hashes is needed for this: the hub cache names every blob by
    its digest - SHA-256 for large files, git's blob hash for small ones - and each file
    in the snapshot is a link to its blob. A file that does not hash to the name it was
    stored under was damaged between the hub and this disk. Files that are not such
    links (a directory copied by hand) have no name to be checked against and are left
    to the manifest.
    """
    damaged = []

    for file in sorted(path.iterdir()):
        if not file.is_symlink() or not file.is_file():
            continue
        stored_as = file.resolve().name
        if SHA256.fullmatch(stored_as):
            found = _digest(file, hashlib.sha256())
        elif COMMIT.fullmatch(stored_as):
            header = b"blob %d\0" % file.stat().st_size
            found = _digest(file, hashlib.sha1(header))  # noqa: S324 - git's object id
        else:
            continue
        if found != stored_as:
            damaged.append(file.name)

    return damaged


def _digest(path: Path, digest) -> str:  # noqa: ANN001 - a hashlib object
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def verify_offline(settings) -> dict:
    """Run in a child with HF_HUB_OFFLINE=1, so nothing it does can reach the network."""
    import time

    from app.services.speech.audio import decode_audio
    from app.services.speech.providers.faster_whisper import (
        FasterWhisperEngine,
        provisioning_problem,
    )
    from app.services.speech.stt import TranscribeOptions

    # The service's boot check, contents included: every file against the manifest.
    if problem := provisioning_problem(settings, verify_contents=True):
        raise SystemExit(f"boot check failed: {problem}")

    engine = FasterWhisperEngine(settings)
    started = time.perf_counter()
    engine.load()
    loaded = time.perf_counter() - started

    with tempfile.TemporaryDirectory() as directory:
        clip = Path(directory) / "tone"
        write_tone(clip)
        # As a request runs it: decoded once by the service, and the samples handed over.
        decoded = decode_audio(clip, max_seconds=settings.stt_max_audio_seconds)
        engine.transcribe(decoded.audio, TranscribeOptions(language=settings.stt_default_language))

    return {"load_seconds": round(loaded, 2)}


def write_tone(path: Path, seconds: float = 1.0, rate: int = 16000) -> None:
    """A second of 440 Hz as 16-bit mono WAV - stdlib only, no test helpers deployed."""
    import math
    import struct
    import wave

    samples = (
        int(0.3 * 32767 * math.sin(2 * math.pi * 440 * index / rate))
        for index in range(int(seconds * rate))
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))


def describe(path: Path) -> dict:
    from app.services.speech import model_manifest

    manifest = model_manifest.read(path)
    if isinstance(manifest, str):
        raise SystemExit(f"{path} has no usable {model_manifest.MANIFEST_FILE} ({manifest})")

    digest, size = manifest.artifacts["model.bin"]

    return {
        "path": str(path),
        "manifest": str(path / model_manifest.MANIFEST_FILE),
        "revision": manifest.revision,
        "files": sorted(manifest.artifacts),
        "model_bin_bytes": size,
        "model_bin_sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--env-file", help="The Speech runtime's env file.")
    parser.add_argument(
        "--revision",
        help="Fetch this revision of the model: a commit hash, or a branch or tag to\n"
        "resolve once. Default: FSA_STT_MODEL_REVISION, else the publisher's latest.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only", action="store_true", help="Do not download; only prove it loads."
    )
    mode.add_argument(
        "--write-manifest",
        action="store_true",
        help="Do not download; record the model already on disk, then prove it loads.",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    settings = settings_from(args.env_file)

    if args.child:
        print(json.dumps(verify_offline(settings)))
        return

    if not settings.stt_model_root and not Path(settings.stt_model).is_absolute():
        parser.error(
            "FSA_STT_MODEL_ROOT is not set. Production keeps the model in a persistent "
            "directory it names - not in a home directory, not under /tmp."
        )

    if args.verify_only or args.write_manifest:
        os.environ["HF_HUB_OFFLINE"] = "1"
        path = download(settings, args.revision)
        if args.write_manifest:
            write_manifest(settings, path, args.revision)
    else:
        path = provision(settings, args.revision)
    print(f"model '{settings.stt_model}' is at {path}", file=sys.stderr)

    commit = resolved_revision(path)
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if commit and args.revision:
        # Verified as the service will see it once the commit below is in its env file:
        # a snapshot fetched by commit is not the cache's `main`, so without the pin the
        # service would look for another one.
        environment["FSA_STT_MODEL_REVISION"] = commit

    command = [sys.executable, __file__, "--child"]
    if args.env_file:
        command += ["--env-file", args.env_file]
    child = subprocess.run(command, env=environment, capture_output=True, text=True)
    if child.returncode != 0:
        sys.stderr.write(child.stderr)
        raise SystemExit("offline verification failed: the Speech runtime would not load it")

    report = {
        "model": settings.stt_model,
        "model_root": settings.stt_model_root,
        "compute_type": settings.stt_compute_type,
        **describe(path),
        "offline_verification": json.loads(child.stdout.strip().splitlines()[-1]),
    }
    if commit and settings.stt_model_revision != commit:
        report["pin"] = f"FSA_STT_MODEL_REVISION={commit}"
        print(
            f"not pinned: add {report['pin']} to the env file, so that neither this script "
            "nor the service takes another revision for the same name",
            file=sys.stderr,
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
