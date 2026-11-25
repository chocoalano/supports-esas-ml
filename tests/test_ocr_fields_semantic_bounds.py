"""With the embedding model on, what one request may embed, hold and compute is bounded.

`ocr_semantic_max_texts` capped the label texts of the document and not the phrases of the
schema; every (field, label) score was kept in a dictionary - 800,000 entries, 106 MB, at the
configured maxima; and asking whether a label is "the model's clear choice" for a field walked
that whole dictionary, once per pair. None of it changed an answer, so the answers are compared
here with the old computation written out as it was.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import tracemalloc

import numpy as np
import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import _collect
from app.services.ocr.fields.lexicon import label_coverage, similarity
from app.services.ocr.fields.matcher import (
    ACCEPT,
    FLOOR,
    GENERALISED_MIN_LEXICAL,
    GENERALISED_SCORE,
    SEMANTIC_BOOST,
    SEMANTIC_FLOOR,
    SEMANTIC_MARGIN,
    SEMANTIC_ONLY_MIN,
    SEMANTIC_ONLY_SCORE,
    Matcher,
    Score,
    phrases,
)
from app.services.ocr.fields.schema import Limits, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))


class Scorer:
    """Unit vectors that depend on the text alone, and a record of what was asked for."""

    name = "stand-in"

    def __init__(self, size: int = 8, spread: float = 1.0) -> None:
        self.size, self.spread, self.asked = size, spread, []

    def embed(self, texts):
        self.asked.append(len(texts))
        rows = np.zeros((len(texts), self.size), dtype=np.float32)
        for index, text in enumerate(texts):
            seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
            rows[index] = np.random.RandomState(seed).rand(self.size) * self.spread + 1.0

        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def matcher_for(schema: dict, label_texts: list[str], scorer, **kwargs):
    spec = parse_schema(json.dumps(schema), LIMITS)
    pages = [
        page_of(form(*[(t, "x") for t in label_texts[i : i + 28]]), number=i // 28 + 1, pitch=0.03)
        for i in range(0, len(label_texts), 28)
    ]
    doc = DocumentModel.from_pages(pages)
    leaves, objects, parents, table_fields = [], [], {}, []
    _collect(spec.root, leaves, objects, parents, table_fields)
    labels = doc.labels(include_bare=True)
    kwargs.setdefault("max_texts", 4000)
    matcher = Matcher(
        leaves=leaves, extra_leaves=table_fields, objects=objects, labels=labels, scorer=scorer,
        **kwargs,
    )  # fmt: skip

    return matcher, leaves, [label.text for label in labels]


def words(rng: random.Random, count: int, length: int = 6) -> list[str]:
    return ["".join(rng.choice("bcdfghjklmpqrstvwxz") for _ in range(length)) for _ in range(count)]


# --- how much is embedded -----------------------------------------------------------------------


def test_the_text_budget_covers_the_schema_s_phrases_as_well_as_the_document_s_labels():
    rng = random.Random(1)
    schema = {
        f"k{name}": {"type": "string", "aliases": words(rng, 10), "description": "apa saja"}
        for name in words(rng, 60)
    }
    scorer = Scorer()
    matcher, _, _ = matcher_for(schema, words(rng, 300), scorer, max_texts=400)

    assert sum(scorer.asked) <= 400  # 720 phrases and 300 labels were on offer
    assert matcher.semantic_partial is True and matcher.semantic_used is True


def test_a_request_inside_the_budget_is_embedded_whole_and_is_not_partial():
    scorer = Scorer()
    matcher, _, texts = matcher_for(
        {"nama": {"type": "string", "aliases": ["Nama Lengkap"]}, "alamat": "string"},
        ["Nama", "Alamat", "Telepon"],
        scorer,
        max_texts=400,
    )

    assert scorer.asked == [len(set(texts)), 3] and matcher.semantic_partial is False


# --- how much is held ---------------------------------------------------------------------------


def test_what_the_matcher_keeps_of_the_model_s_scores_is_one_small_table():
    rng = random.Random(2)
    schema = {f"k{name}": "string" for name in words(rng, 100)}
    labels = words(rng, 1500, 7)

    tracemalloc.start()
    matcher, _, _ = matcher_for(schema, labels, Scorer(size=4))
    held, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert matcher.semantic_used
    assert held < 8_000_000, f"{held / 1e6:.1f} MB"  # 150,000 pairs as a dictionary were 20 MB


# --- and the answers are the ones they were -----------------------------------------------------


def old_score(matcher, sem_table, competitors, spec, text, allow_only):
    """`Matcher.score` as it was, over a dictionary of every (field, label) pair."""
    lex = max((similarity(p, text) for p in phrases(spec)), default=0.0)
    sem = sem_table.get((spec.path, text))
    if sem is None:
        return Score(lex, None, lex)
    if lex >= ACCEPT:
        boost = min(max((sem - SEMANTIC_FLOOR) / (1.0 - SEMANTIC_FLOOR), 0.0), 1.0)
        return Score(lex, sem, min(1.0, lex + SEMANTIC_BOOST * boost))

    def clear_top() -> bool:
        mine = {
            label: v
            for (path, label), v in sem_table.items()
            if path == spec.path and (competitors is None or label in competitors)
        }
        if text not in mine:
            return False
        ordered = sorted(mine.values(), reverse=True)
        runner_up = ordered[1] if len(ordered) > 1 else -1.0
        return mine[text] == ordered[0] and ordered[0] - runner_up >= SEMANTIC_MARGIN

    def semantic_only() -> bool:
        if sem < SEMANTIC_ONLY_MIN:
            return False
        mine = sorted(
            (v for (path, label), v in sem_table.items() if path == spec.path and label != text),
            reverse=True,
        )
        if mine and sem - mine[0] < SEMANTIC_MARGIN:
            return False
        others = [
            v for (path, label), v in sem_table.items() if label == text and path != spec.path
        ]
        if others and sem - max(others) < SEMANTIC_MARGIN:
            return False
        return not any(
            path == spec.path
            and max((similarity(p, label) for p in phrases(spec)), default=0.0) >= FLOOR
            for (path, label) in sem_table
        )

    general = any(label_coverage(p, text) >= 0.99 for p in phrases(spec))
    if lex >= GENERALISED_MIN_LEXICAL and clear_top() and general:
        return Score(lex, sem, GENERALISED_SCORE, "generalised")
    if allow_only and lex < GENERALISED_MIN_LEXICAL and semantic_only():
        return Score(lex, sem, SEMANTIC_ONLY_SCORE, "semantic")

    return Score(lex, sem, lex)


def old_table(scorer, leaves, texts):
    """Every pair's score, as the dictionary the matcher used to build."""
    queries = {}
    for spec in leaves:
        wanted = phrases(spec, bare=False)
        if spec.description:
            wanted.append(f"{wanted[0]}: {spec.description}")
        queries[spec.path] = wanted
    flat = list(dict.fromkeys(q for group in queries.values() for q in group))
    unique = list(dict.fromkeys(texts))
    matrix = scorer.embed(flat) @ scorer.embed(unique).T
    position = {q: i for i, q in enumerate(flat)}
    table = {}
    for path, group in queries.items():
        best = np.max(matrix[[position[q] for q in group]], axis=0)
        for column, text in enumerate(unique):
            table[(path, text)] = float(best[column])

    return table


@pytest.mark.parametrize("allow_only", [False, True])
@pytest.mark.parametrize("with_competitors", [False, True])
def test_every_score_is_what_the_old_computation_gave(with_competitors, allow_only):
    vocabulary = ["tanggal", "nama", "nomor", "alamat", "total", "faktur", "lahir", "kode"]
    bases: dict[str, int] = {}

    for seed in range(60):
        rng = random.Random(seed)
        unknown = words(rng, 4)
        schema = {}
        for _ in range(6):
            name = "_".join(rng.sample(vocabulary, 2))  # `tanggal_faktur`: `Tanggal` generalises it
            schema[name] = {"type": "string", "aliases": [" ".join(rng.sample(vocabulary, 2))]}
        for name in unknown[:2]:
            schema[name] = "string"  # a field no label says in words: the model alone, if allowed
        labels = [w.title() for w in rng.sample(vocabulary, 5)]
        labels += [" ".join(rng.sample(vocabulary, 2)).title() for _ in range(3)]
        labels += [w.title() for w in words(rng, 3)] + labels[:2]  # two texts printed twice
        # a wide spread of vectors, so that scores land on both sides of every threshold
        scorer = Scorer(size=3, spread=rng.choice([0.5, 4.0, 40.0]))
        competitors = set(rng.sample(labels, 6)) if with_competitors else None

        matcher, leaves, texts = matcher_for(
            schema, labels, scorer, competitors=competitors, allow_semantic_only=allow_only
        )
        table = old_table(scorer, leaves, texts)
        for spec in leaves:
            for text in [*dict.fromkeys(texts), "tidak ada di halaman"]:
                expected = old_score(matcher, table, competitors, spec, text, allow_only)
                assert matcher.score(spec, text) == expected, (seed, spec.path, text)
                bases[expected.basis] = bases.get(expected.basis, 0) + 1

    # every branch of the scoring was compared, not only the one that needs no model
    assert bases.get("lexical", 0) > 100 and bases.get("generalised", 0) >= 5, bases
    assert (bases.get("semantic", 0) >= 5) is allow_only, bases


def test_asking_for_the_model_s_clear_choice_does_not_walk_every_pair_each_time():
    rng = random.Random(4)
    # every field and every label share a word, so each pair is asked the question
    schema = {f"kode_{name}": "string" for name in words(rng, 30)}
    labels = [f"Kode {name}" for name in words(rng, 1000, 7)]
    matcher, leaves, texts = matcher_for(schema, labels, Scorer(size=4))

    started = time.perf_counter()
    for spec in leaves:
        for text in texts:
            matcher.score(spec, text)
    took = time.perf_counter() - started

    assert took < 12.0, f"{took:.1f}s"  # 30,000 walks of 30,000 entries took half a minute
