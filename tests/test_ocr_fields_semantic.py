"""The local embedding model: what it is asked for, what it may not do, and what happens without it.

The model only ranks labels against field names. These tests drive the wrapper with a stand-in
session so the suite needs no weights; the real model is exercised by `scripts/verify_fields.py`.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from app.core.config import Settings
from app.services.ocr.fields.semantic import (
    OnnxEmbeddingScorer,
    SemanticUnavailable,
    build_scorer,
    semantic_problem,
)


class FakeTokenizer:
    """Whitespace tokens, ids = 1.. ; the encoding exposes what the real one does."""

    def encode_batch(self, texts):
        class Encoding:
            def __init__(self, ids):
                self.ids = ids
                self.attention_mask = [1] * len(ids)

        return [Encoding(list(range(1, len(t.split()) + 1))) for t in texts]


class FakeSession:
    """Hidden state = the token id in every dimension, so the pooled vector is easy to derive."""

    def __init__(self):
        self.calls = []

    def get_inputs(self):
        return [type("I", (), {"name": n}) for n in ("input_ids", "attention_mask")]

    def run(self, _outputs, feed):
        self.calls.append({k: v.copy() for k, v in feed.items()})
        ids = feed["input_ids"].astype(np.float32)
        hidden = np.repeat(ids[..., None], 3, axis=2)  # (batch, tokens, 3)

        return [hidden]


def scorer(**kwargs) -> OnnxEmbeddingScorer:
    return OnnxEmbeddingScorer(session=FakeSession(), tokenizer=FakeTokenizer(), **kwargs)


def test_vectors_are_mean_pooled_over_real_tokens_and_unit_length():
    vectors = scorer().embed(["a b", "a b c d"])

    assert vectors.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    # every dimension holds the same mean, so the direction is (1,1,1)/sqrt(3) for both
    assert np.allclose(vectors[0], 1 / np.sqrt(3), atol=1e-6)


def test_padding_does_not_leak_into_the_pooled_vector():
    session = FakeSession()
    OnnxEmbeddingScorer(session=session, tokenizer=FakeTokenizer()).embed(["a", "a b c"])
    feed = session.calls[0]

    # "query: a" is two tokens and "query: a b c" is four: the shorter row is padded, and masked
    assert feed["input_ids"].shape == (2, 4)
    assert feed["attention_mask"].tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]
    assert feed["input_ids"].dtype == np.int64


def test_every_text_is_embedded_as_a_query_the_way_the_model_was_trained():
    seen = []

    class Recording(FakeTokenizer):
        def encode_batch(self, texts):
            seen.extend(texts)
            return super().encode_batch(texts)

    OnnxEmbeddingScorer(session=FakeSession(), tokenizer=Recording()).embed(["nama lengkap"])

    assert seen == ["query: nama lengkap"]


def test_a_large_request_is_embedded_in_bounded_batches():
    session = FakeSession()
    OnnxEmbeddingScorer(session=session, tokenizer=FakeTokenizer(), batch_size=4).embed(
        [f"t{i}" for i in range(10)]
    )

    assert [c["input_ids"].shape[0] for c in session.calls] == [4, 4, 2]


def test_nothing_is_remembered_between_calls():
    s = scorer()
    s.embed(["rahasia"])

    assert not any(
        isinstance(v, (dict, list)) and v
        for k, v in vars(s).items()
        if k not in {"_session", "_tokenizer"}
    )


# --- availability ------------------------------------------------------------------------------


def settings(**kwargs) -> Settings:
    return Settings(_env_file=None, runtime_role="ocr", ocr_enabled=True, **kwargs)


def test_semantic_is_off_unless_asked_for():
    assert semantic_problem(settings()) == "disabled"
    assert build_scorer(settings()) is None


def test_asked_for_but_not_provisioned_says_why_and_never_raises_at_build_time(tmp_path: Path):
    assert semantic_problem(settings(ocr_semantic_enabled=True)) == "model_dir_not_set"
    assert (
        semantic_problem(settings(ocr_semantic_enabled=True, ocr_semantic_model_dir=str(tmp_path)))
        == "model_files_missing"
    )
    assert build_scorer(settings(ocr_semantic_enabled=True)) is None


def test_a_model_directory_that_is_not_a_model_is_reported_not_trusted(tmp_path: Path):
    (tmp_path / "model_quantized.onnx").write_bytes(b"not an onnx file")
    (tmp_path / "tokenizer.json").write_text("{}")
    config = settings(ocr_semantic_enabled=True, ocr_semantic_model_dir=str(tmp_path))

    with pytest.raises(SemanticUnavailable) as caught:
        OnnxEmbeddingScorer.from_directory(tmp_path, threads=1)

    assert caught.value.reason == "model_failed_to_load"
    assert build_scorer(config) is None


def test_importing_the_module_does_not_load_the_heavy_libraries():
    code = textwrap.dedent(
        """
        import sys
        import app.services.ocr.fields.semantic  # noqa: F401
        heavy = [m for m in ("onnxruntime", "tokenizers", "numpy") if m in sys.modules
                 and m != "numpy"]
        print(heavy)
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert out.stdout.strip() == "[]"
