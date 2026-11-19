"""The local embedding model that helps match a requested field to a label in the document.

What it is for, and what it is not for: it turns short phrases into vectors, so that `Golongan
Darah` can be seen to be close to a field called `blood_type` when no word list says so. It
never reads a document into a prompt and never writes a value: it ranks *labels that are
already in the document*, and every value that comes out of this service is text the page
contained. Without the model, extraction still runs on the lexicon alone.

The model is `multilingual-e5-small`, int8, run with ONNX Runtime on the CPU. It is
provisioned ahead of time (`scripts/provision_semantic_model.py`); no request ever downloads
anything. Nothing is cached between calls - the texts are the document's, and a cache of them
would be a copy that outlives the request.

`onnxruntime` and `tokenizers` are imported only when the model is loaded, so an application
that does not use it, or has not provisioned it, never pays for them or fails without them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.core.config import Settings

logger = logging.getLogger(__name__)

MODEL_FILE = "model_quantized.onnx"
TOKENIZER_FILE = "tokenizer.json"
#: Written by `scripts/provision_semantic_model.py`: where each file came from and its SHA-256.
#: A model directory without it is not used - a file nobody can account for is not a model this
#: service will run, however it got there.
MANIFEST_FILE = "model_manifest.json"
#: Directories whose files did not match their manifest, remembered so the reason outlives the
#: attempt to build (the service then reports it instead of a generic failure).
_INTEGRITY_FAILED: set[str] = set()
#: e5 models are trained with this prefix on both sides of a symmetric comparison.
PREFIX = "query: "


class SemanticUnavailable(Exception):
    """The model cannot be used. `reason` is a stable code, never a library message."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class SemanticScorer(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Unit-length vectors, one row per text."""


class OnnxEmbeddingScorer:
    name = "multilingual-e5-small"

    def __init__(
        self,
        *,
        session: Any,
        tokenizer: Any,
        batch_size: int = 32,
    ) -> None:
        self._session = session
        self._tokenizer = tokenizer
        self._batch = max(1, batch_size)
        self._inputs = {i.name for i in session.get_inputs()}

    @classmethod
    def from_directory(cls, directory: Path, *, threads: int) -> OnnxEmbeddingScorer:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, threads)
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(directory / MODEL_FILE), options, providers=["CPUExecutionProvider"]
            )
            tokenizer = Tokenizer.from_file(str(directory / TOKENIZER_FILE))
            tokenizer.enable_truncation(max_length=64)
        except Exception as exc:  # the library's message stays in the log, not in an answer
            logger.warning("ocr.semantic load failed: %s", type(exc).__name__)
            raise SemanticUnavailable("model_failed_to_load") from None

        return cls(session=session, tokenizer=tokenizer)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = [
            self._embed_batch(texts[i : i + self._batch]) for i in range(0, len(texts), self._batch)
        ]

        return np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float32)

    def _embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch([PREFIX + t for t in texts])
        width = max(len(e.ids) for e in encoded)

        ids = np.zeros((len(encoded), width), dtype=np.int64)
        mask = np.zeros((len(encoded), width), dtype=np.int64)
        for row, encoding in enumerate(encoded):
            ids[row, : len(encoding.ids)] = encoding.ids
            mask[row, : len(encoding.ids)] = 1

        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)

        hidden = np.asarray(self._session.run(None, feed)[0], dtype=np.float32)
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1.0)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)

        return pooled / np.maximum(norms, 1e-12)


def _manifest(directory: Path) -> dict | str:
    """The manifest's digests by file name, or the reason it cannot be used."""
    path = directory / MANIFEST_FILE
    if not path.is_file():
        return "model_manifest_missing"
    try:
        artifacts = json.loads(path.read_text(encoding="utf-8"))["artifacts"]
        return {
            name: (str(artifacts[name]["sha256"]), artifacts[name].get("size"))
            for name in (MODEL_FILE, TOKENIZER_FILE)
        }
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return "model_manifest_invalid"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)

    return digest.hexdigest()


def verify_manifest(directory: Path) -> str | None:
    """None if both files are exactly the ones that were provisioned, else why not."""
    manifest = _manifest(directory)
    if isinstance(manifest, str):
        return manifest
    for name, (digest, _) in manifest.items():
        if _sha256(directory / name) != digest:
            return "model_integrity_failed"

    return None


def semantic_problem(settings: Settings) -> str | None:
    """Why the model cannot be used right now, or None when it can be tried."""
    if not settings.ocr_semantic_enabled:
        return "disabled"
    if not settings.ocr_semantic_model_dir:
        return "model_dir_not_set"

    directory = Path(settings.ocr_semantic_model_dir)
    if not (directory / MODEL_FILE).is_file() or not (directory / TOKENIZER_FILE).is_file():
        return "model_files_missing"

    manifest = _manifest(directory)
    if isinstance(manifest, str):
        return manifest
    if any(
        size is not None and (directory / name).stat().st_size != size
        for name, (_, size) in manifest.items()
    ):
        return "model_integrity_failed"  # cheap, every call; the digest is checked once, on build
    if str(directory) in _INTEGRITY_FAILED:
        return "model_integrity_failed"

    if any(importlib.util.find_spec(name) is None for name in ("onnxruntime", "tokenizers")):
        return "library_missing"

    return None


def build_scorer(settings: Settings) -> OnnxEmbeddingScorer | None:
    """The model, or None - never an exception: raw OCR must not depend on it."""
    if semantic_problem(settings) is not None:
        return None

    directory = Path(settings.ocr_semantic_model_dir)
    if (reason := verify_manifest(directory)) is not None:
        logger.warning("ocr.semantic refused the model directory: %s", reason)
        if reason == "model_integrity_failed":
            _INTEGRITY_FAILED.add(str(directory))
        return None

    try:
        return OnnxEmbeddingScorer.from_directory(directory, threads=settings.ocr_semantic_threads)
    except SemanticUnavailable:
        return None
