"""Stand-ins for the provider libraries, installed into `sys.modules`.

They let the suite run the *real* provider classes - lazy import, locked load,
chunk filtering, rate formatting - without half a gigabyte of weights or a
connection to Microsoft. Each records what was asked of it.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from app.services.speech import model_manifest
from app.services.speech.audio import SAMPLE_RATE, AudioSamples


@dataclass
class WhisperRecord:
    constructed: list[tuple[str, dict]] = field(default_factory=list)
    transcribed: list[dict] = field(default_factory=list)
    #: (name, local_files_only, cache_dir) for every model lookup.
    resolved: list[tuple[str, bool, str | None]] = field(default_factory=list)
    #: Where the stand-in "downloads" models to: one directory holding a model's files.
    model_dir: str = ""
    #: Times a model was *built*, whether or not it came up: `constructed` holds the ones
    #: that did.
    attempts: int = 0
    #: The revision every lookup asked for; None is "whatever was provisioned".
    revisions: list[str | None] = field(default_factory=list)


class LocalEntryNotFoundError(Exception):
    """What huggingface_hub raises when a model is not cached and it may not download."""


#: What a provisioned CTranslate2 Whisper model directory holds.
MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.json")

#: What CTranslate2 reports a CPU-only build supports.
CPU_COMPUTE_TYPES = {"int8", "int8_float32", "float32"}


def write_model_files(directory: Path, *, revision: str | None = None) -> Path:
    """Make `directory` look like a provisioned model: every file the engine checks for,
    and the manifest the provisioning script would have written beside them."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        (directory / name).write_bytes(b"weights")
    model_manifest.write(
        directory,
        model_manifest.build(directory, model="small", repository="stub/model", revision=revision),
    )

    return directory


def install_faster_whisper(
    monkeypatch: pytest.MonkeyPatch,
    *,
    load_seconds: float = 0.0,
    text: str = " halo dunia ",
    missing: bool = False,
    broken: bool = False,
    cuda_devices: int = 0,
    revision: str | None = None,
) -> WhisperRecord:
    """`missing=True`: the model is not provisioned and may not be downloaded.
    `broken=True`: it is on disk and the library cannot load it.

    Installs a matching `ctranslate2` too, reporting a CPU-only host unless
    `cuda_devices` says otherwise.
    """
    record = WhisperRecord(model_dir=tempfile.mkdtemp(prefix="fsa-stub-model-"))
    write_model_files(Path(record.model_dir), revision=revision)
    lock = threading.Lock()

    def download_model(
        name: str, *, local_files_only: bool = False, cache_dir=None, revision=None, **_
    ):
        record.resolved.append((name, local_files_only, cache_dir))
        record.revisions.append(revision)
        if missing:
            raise LocalEntryNotFoundError("outgoing traffic has been disabled")
        return record.model_dir

    class WhisperModel:
        supported_languages = ["en", "id", "ms"]

        def __init__(self, model_size_or_path: str, **kwargs) -> None:
            if load_seconds:
                time.sleep(load_seconds)  # widen the window a racing load would use
            with lock:
                record.attempts += 1
                if broken:
                    raise RuntimeError("Unsupported model binary version")
                record.constructed.append((model_size_or_path, kwargs))

        def transcribe(self, audio, **kwargs):  # noqa: ANN001 - the samples, as an array
            record.transcribed.append({"audio": audio, **kwargs})
            segment = types.SimpleNamespace(start=0.0, end=1.5, text=text)
            info = types.SimpleNamespace(
                language=kwargs.get("language") or "id", language_probability=0.91234
            )
            return iter([segment]), info

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    utils = types.ModuleType("faster_whisper.utils")
    utils.download_model = download_model
    module.utils = utils
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)

    def supported_compute_types(device: str) -> set[str]:
        if device == "cuda":
            if not cuda_devices:
                raise ValueError("This CTranslate2 package was not compiled with CUDA support")
            return CPU_COMPUTE_TYPES | {"float16", "int8_float16"}
        return set(CPU_COMPUTE_TYPES)

    ctranslate2 = types.ModuleType("ctranslate2")
    ctranslate2.get_cuda_device_count = lambda: cuda_devices
    ctranslate2.get_supported_compute_types = supported_compute_types
    monkeypatch.setitem(sys.modules, "ctranslate2", ctranslate2)

    return record


@dataclass
class EdgeRecord:
    communicated: list[dict] = field(default_factory=list)


def install_edge_tts(
    monkeypatch: pytest.MonkeyPatch, *, chunks: list[dict] | None = None
) -> EdgeRecord:
    record = EdgeRecord()
    stream_chunks = chunks if chunks is not None else []

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            record.communicated.append({"text": text, "voice": voice, **kwargs})

        async def stream(self):
            for chunk in stream_chunks:
                yield chunk

    module = types.ModuleType("edge_tts")
    module.Communicate = Communicate
    monkeypatch.setitem(sys.modules, "edge_tts", module)

    return record


def block_imports(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Make `import name` raise ImportError, as if the package were not installed."""
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)


def a_second_of_audio() -> AudioSamples:
    """What the service hands an engine: decoded samples. The stand-in model never listens."""
    return AudioSamples(samples=np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
