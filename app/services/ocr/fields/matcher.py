"""How well a label in the document names a requested field.

Two signals, in this order of trust:

* `lexical` - the weighted Dice score of `lexicon.similarity`: the field name and each alias
  against the label. This is what accepts a match on its own.
* `semantic` - the cosine between the local embedding model's vectors for the field (name,
  aliases, and "name: description") and for the label. The model's scores sit in a narrow
  band (unrelated labels still land near 0.85), so it is never read as an absolute: it adds
  up to `SEMANTIC_BOOST` to a label that already shares words with the field, and it only
  accepts a label on its own when asked to (`allow_semantic_only`) and only when the label is
  the field's clear best *and* the field is the label's clear best.

A label is also read in its section. `Nama` under `SUPPLIER` is the supplier's name; the same
word under `PEMBELI` is not. The section is the nearest phrase above the label, in its column,
that names one of the objects the schema asked about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.ocr.fields.document import DocumentModel, Label
from app.services.ocr.fields.lexicon import label_coverage, similarity
from app.services.ocr.fields.schema import FieldSpec
from app.services.ocr.fields.semantic import SemanticScorer

#: A label must reach this to be a candidate for a field at all.
ACCEPT = 0.75
#: Below this a label is not even listed as a weak candidate.
FLOOR = 0.45
#: Enough to put one match above another of the same field - never enough for a partial match
#: to draw level with a label that is the field's own name or alias.
SEMANTIC_BOOST = 0.05
SEMANTIC_FLOOR = 0.85
SEMANTIC_ONLY_SCORE = 0.76
#: A label that is only more *general* than the field, and that the model clearly picks.
GENERALISED_SCORE = 0.76
GENERALISED_MIN_LEXICAL = 0.5
SEMANTIC_ONLY_MIN = 0.90
SEMANTIC_MARGIN = 0.02
#: Another field this much better on the same label takes it.
RIVAL_MARGIN = 0.1


@dataclass(frozen=True)
class Score:
    lexical: float
    semantic: float | None
    combined: float
    basis: str = "lexical"


def phrases(spec: FieldSpec) -> list[str]:
    return [spec.name.replace("_", " "), *spec.aliases]


class Matcher:
    def __init__(
        self,
        *,
        leaves: list[FieldSpec],
        objects: list[FieldSpec],
        labels: list[Label],
        extra_leaves: list[FieldSpec] | None = None,
        competitors: set[str] | None = None,
        scorer: SemanticScorer | None,
        max_texts: int,
        allow_semantic_only: bool = False,
    ) -> None:
        self._leaves = leaves
        #: Fields of arrays: embedded like the rest, never rivals of a field outside the array.
        self._extra = extra_leaves or []
        self._objects = objects
        self._allow_only = allow_semantic_only
        #: Texts that really label something. A sentence is not a rival of a label.
        self._competitors = competitors
        self._sem: dict[tuple[str, str], float] = {}
        self.semantic_used = False
        self.semantic_partial = False
        self._section: dict[int, str | None] = {}

        if scorer is not None and (leaves or self._extra) and labels:
            self._embed(scorer, labels, max_texts)

    def _embed(self, scorer: SemanticScorer, labels: list[Label], max_texts: int) -> None:
        texts = list(dict.fromkeys(label.text for label in labels))
        if len(texts) > max_texts:
            texts, self.semantic_partial = texts[:max_texts], True

        queries: dict[str, list[str]] = {}
        for spec in [*self._leaves, *self._extra]:
            wanted = phrases(spec)
            if spec.description:
                wanted.append(f"{wanted[0]}: {spec.description}")
            queries[spec.path] = wanted

        flat = list(dict.fromkeys(q for group in queries.values() for q in group))
        label_vectors = scorer.embed(texts)
        query_vectors = scorer.embed(flat)
        position = {q: i for i, q in enumerate(flat)}
        matrix = query_vectors @ label_vectors.T  # (queries, labels)

        for path, group in queries.items():
            rows = matrix[[position[q] for q in group]]
            best = np.max(rows, axis=0)
            for column, text in enumerate(texts):
                self._sem[(path, text)] = float(best[column])
        self.semantic_used = True

    # -- scores --------------------------------------------------------------------------------

    def lexical(self, spec: FieldSpec, text: str) -> float:
        return max((similarity(p, text) for p in phrases(spec)), default=0.0)

    def score(self, spec: FieldSpec, text: str) -> Score:
        lex = self.lexical(spec, text)
        sem = self._sem.get((spec.path, text))
        if sem is None:
            return Score(lex, None, lex)

        if lex >= ACCEPT:
            # already a match in words: the model only helps order two matches of one field
            boost = min(max((sem - SEMANTIC_FLOOR) / (1.0 - SEMANTIC_FLOOR), 0.0), 1.0)
            return Score(lex, sem, min(1.0, lex + SEMANTIC_BOOST * boost))

        if (
            lex >= GENERALISED_MIN_LEXICAL
            and self._clear_top(spec, text)
            and self._general(spec, text)
        ):
            return Score(lex, sem, GENERALISED_SCORE, "generalised")

        if (
            self._allow_only
            and lex < GENERALISED_MIN_LEXICAL
            and self._semantic_only(spec, text, sem)
        ):
            return Score(lex, sem, SEMANTIC_ONLY_SCORE, "semantic")

        return Score(lex, sem, lex)

    def _general(self, spec: FieldSpec, text: str) -> bool:
        """The label says nothing the field name does not: `Tanggal` is more general than
        `invoice_date`; `Tanggal Jatuh Tempo` is something else."""
        return any(label_coverage(p, text) >= 0.99 for p in phrases(spec))

    def _clear_top(self, spec: FieldSpec, text: str) -> bool:
        """Among every label in the document, this one is the model's choice for this field,
        by a margin - the only way the model's numbers mean anything, as they sit in a band."""
        mine = {
            label: v
            for (path, label), v in self._sem.items()
            if path == spec.path and (self._competitors is None or label in self._competitors)
        }
        if text not in mine:
            return False

        ordered = sorted(mine.values(), reverse=True)
        runner_up = ordered[1] if len(ordered) > 1 else -1.0

        return mine[text] == ordered[0] and ordered[0] - runner_up >= SEMANTIC_MARGIN

    def _semantic_only(self, spec: FieldSpec, text: str, sem: float) -> bool:
        """Only a clear, two-way best, and only for a field no label matches in words."""
        if sem < SEMANTIC_ONLY_MIN:
            return False

        mine = sorted(
            (v for (path, label), v in self._sem.items() if path == spec.path and label != text),
            reverse=True,
        )
        if mine and sem - mine[0] < SEMANTIC_MARGIN:
            return False

        others = [
            v for (path, label), v in self._sem.items() if label == text and path != spec.path
        ]
        if others and sem - max(others) < SEMANTIC_MARGIN:
            return False

        # a field that some label already names in words does not need a guess
        return not any(
            path == spec.path and self.lexical(spec, label) >= FLOOR for (path, label) in self._sem
        )

    def rival(self, spec: FieldSpec, text: str, rank: float) -> bool:
        """Does a different field name this label clearly better than `spec` does?"""
        for other in self._leaves:
            if other.path != spec.path and self.score(other, text).combined > rank + RIVAL_MARGIN:
                return True

        return False

    def rivals_at_par(self, spec: FieldSpec, text: str, rank: float) -> list[FieldSpec]:
        return [
            other
            for other in self._leaves
            if other.path != spec.path
            and other.type == spec.type
            and abs(self.score(other, text).combined - rank) <= RIVAL_MARGIN
            and self.score(other, text).combined >= ACCEPT
        ]

    # -- sections ------------------------------------------------------------------------------

    def section(self, doc: DocumentModel, label: Label) -> str | None:
        key = id(label)
        if key not in self._section:
            found = None
            for heading in doc.headings_above(label):
                if any(
                    similarity(p, heading) >= 0.5 for obj in self._objects for p in phrases(obj)
                ):
                    found = heading
                    break
            self._section[key] = found

        return self._section[key]

    def context(self, doc: DocumentModel, label: Label, parent: FieldSpec | None) -> float:
        """How well the label's section names the object the field sits in: 0.0 to 1.0."""
        if parent is None:
            return 0.0
        heading = self.section(doc, label)
        if heading is None:
            return 0.0

        return max((similarity(p, heading) for p in phrases(parent)), default=0.0)
