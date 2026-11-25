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
from app.services.ocr.fields.lexicon import label_coverage, phrase_tokens, remainder, similarity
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
#: A label that says only part of the field's name, with a heading above it that says the rest.
QUALIFIED_SCORE = 0.80
#: Entries each of a run's memos of label texts may hold. Past it a score is worked out again
#: instead of kept: the answer is the same, and a page of a hundred thousand different labels
#: against two hundred fields cannot be turned into as many million remembered pairs.
MAX_REMEMBERED = 100_000


@dataclass(frozen=True)
class Score:
    lexical: float
    semantic: float | None
    combined: float
    basis: str = "lexical"


def phrases(spec: FieldSpec, *, bare: bool = True) -> list[str]:
    """What the field is called: its name, its aliases - and, for matching words, two shortenings.

    A date's name without the word `date`: `start_date` is titled `From`, `Start` or `Mulai`; nobody
    heads a column of dates `Start Date` more often than with what the date is the date *of*. And a
    column of an object nested in an item - `shot.batch`, flattened to `shot_batch` - by its *own*
    name, `batch`: the page prints the columns, and the object around them is the schema's.

    The shortened names are not what the embedding model is asked about: `invoice` is, to a model,
    very like `Nomor Faktur`, and `invoice_date` is not."""
    name = spec.name.replace("_", " ")
    out = [name, *spec.aliases]
    if not bare:
        return out

    # Of the field's *own* name: `lahir_tanggal` is `tanggal` of the object `lahir`.
    own = spec.path.rsplit(".", 1)[-1].split("[")[0] if "." in spec.path else spec.name
    own = (own if spec.name.endswith(own) else spec.name).replace("_", " ")
    if own != name and own not in out:
        out.append(own)
    if spec.type in ("date", "datetime"):
        short = " ".join(t.text for t in phrase_tokens(own) if "tanggal" not in t.concepts)
        if short and short != name and short not in out:
            out.append(short)

    return out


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
        # The model's score of every (field, label text): one row per field, one column per
        # text. A table and two indexes, not a dictionary of pairs - at the configured maxima
        # that was 800,000 entries and 106 MB for one request.
        self._best: np.ndarray | None = None
        self._row: dict[str, int] = {}
        self._column: dict[str, int] = {}
        self._tops: dict[str, tuple[float, float] | None] = {}
        self._row_tops: dict[str, tuple[int, float, float]] = {}
        self._worded: dict[tuple[str, str], bool] = {}
        self.semantic_used = False
        self.semantic_partial = False
        self._section: dict[int, str | None] = {}
        # What a field and a label's *text* have to do with each other is the same wherever on
        # the page the text stands, so it is worked out once per text - a page that prints one
        # label five thousand times is one label to score, not five thousand. Kept for the run.
        self._lexical: dict[tuple[str, str, str], float] = {}
        self._scores: dict[tuple[str, str, str], Score] = {}
        self._missing: dict[tuple[str, str, str], tuple[str, ...]] = {}
        self._named: dict[str, bool] = {}

        if scorer is not None and (leaves or self._extra) and labels:
            self._embed(scorer, labels, max_texts)

    def _embed(self, scorer: SemanticScorer, labels: list[Label], max_texts: int) -> None:
        """Embed what the schema calls its fields and what the document prints as labels.

        `max_texts` is one budget for both. The schema is the caller's too: its phrases take at
        most half, so a schema of many aliases cannot spend what was meant for the document, and
        what does not fit is left to the lexicon and reported (`semantic_partial`).
        """
        queries: dict[str, list[str]] = {}
        for spec in [*self._leaves, *self._extra]:
            wanted = phrases(spec, bare=False)
            if spec.description:
                wanted.append(f"{wanted[0]}: {spec.description}")
            queries[spec.path] = wanted

        flat = list(dict.fromkeys(q for group in queries.values() for q in group))
        if len(flat) > max_texts // 2:
            flat, self.semantic_partial = flat[: max_texts // 2], True
        texts = list(dict.fromkeys(label.text for label in labels))
        room = max(max_texts - len(flat), 0)
        if len(texts) > room:
            texts, self.semantic_partial = texts[:room], True
        if not flat or not texts:
            return

        label_vectors = scorer.embed(texts)
        query_vectors = scorer.embed(flat)
        position = {q: i for i, q in enumerate(flat)}
        matrix = query_vectors @ label_vectors.T  # (queries, labels)

        rows = []
        for path, group in queries.items():
            known = [position[q] for q in group if q in position]
            if known:
                self._row[path] = len(rows)
                rows.append(np.max(matrix[known], axis=0))
        self._best = np.vstack(rows)
        self._column = {text: column for column, text in enumerate(texts)}
        self.semantic_used = True

    def _semantic(self, path: str, text: str) -> float | None:
        """The model's score for this field and this label text, or None if it has none."""
        row, column = self._row.get(path), self._column.get(text)
        if self._best is None or row is None or column is None:
            return None

        return float(self._best[row, column])

    # -- scores --------------------------------------------------------------------------------

    def lexical(self, spec: FieldSpec, text: str) -> float:
        key = (spec.path, spec.name, text)
        found = self._lexical.get(key)
        if found is None:
            found = max((similarity(p, text) for p in phrases(spec)), default=0.0)
            if len(self._lexical) < MAX_REMEMBERED:
                self._lexical[key] = found

        return found

    def names_a_field(self, text: str) -> bool:
        """Is this text what one of the requested fields is called - a label, then, not a value?"""
        found = self._named.get(text)
        if found is None:
            found = any(self.lexical(leaf, text) >= ACCEPT for leaf in self._leaves)
            if len(self._named) < MAX_REMEMBERED:
                self._named[text] = found

        return found

    def score(self, spec: FieldSpec, text: str) -> Score:
        key = (spec.path, spec.name, text)
        found = self._scores.get(key)
        if found is None:
            found = self._score(spec, text)
            if len(self._scores) < MAX_REMEMBERED:
                self._scores[key] = found

        return found

    def _score(self, spec: FieldSpec, text: str) -> Score:
        lex = self.lexical(spec, text)
        sem = self._semantic(spec.path, text)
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
        mine = self._semantic(spec.path, text)
        if mine is None or (self._competitors is not None and text not in self._competitors):
            return False

        tops = self._top_two(spec.path)
        if tops is None:
            return False
        best, runner_up = tops

        return mine == best and best - runner_up >= SEMANTIC_MARGIN

    def _top_two(self, path: str) -> tuple[float, float] | None:
        """The field's best and second-best score among the labels that really label something.
        Worked out once per field: it was once worked out per pair, over every pair."""
        if path not in self._tops:
            row = self._best[self._row[path]]
            if self._competitors is not None:
                columns = [c for text, c in self._column.items() if text in self._competitors]
                row = row[columns]
            if row.size == 0:
                self._tops[path] = None
            elif row.size == 1:
                self._tops[path] = (float(row[0]), -1.0)
            else:
                second, first = np.partition(row, -2)[-2:]
                self._tops[path] = (float(first), float(second))

        return self._tops[path]

    def _semantic_only(self, spec: FieldSpec, text: str, sem: float) -> bool:
        """Only a clear, two-way best, and only for a field no label matches in words."""
        if sem < SEMANTIC_ONLY_MIN:
            return False

        row, column = self._row[spec.path], self._column[text]
        scores = self._best[row]
        if scores.size > 1:
            if spec.path not in self._row_tops:
                order = np.argsort(scores)
                self._row_tops[spec.path] = (
                    int(order[-1]),
                    float(scores[order[-1]]),
                    float(scores[order[-2]]),
                )
            at, first, second = self._row_tops[spec.path]
            if sem - (second if at == column else first) < SEMANTIC_MARGIN:
                return False  # another label is as much the model's choice for this field

        others = np.delete(self._best[:, column], row)
        if others.size and sem - float(others.max()) < SEMANTIC_MARGIN:
            return False  # another field is as much the model's choice for this label

        # a field that some label already names in words does not need a guess
        key = (spec.path, spec.name)
        if key not in self._worded:
            self._worded[key] = any(self.lexical(spec, label) >= FLOOR for label in self._column)

        return not self._worded[key]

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

    def qualified(self, doc: DocumentModel, label: Label, spec: FieldSpec) -> bool:
        """Does the label say a part of the field's name and the heading above it say the rest?

        `Name` under `FROM` is `sender_name`: the label carries nothing the field does not, the
        field carries `sender` that the label does not, and the heading says `from`. Both halves
        are needed - a bare `Name` under no heading, or under `SUPPLIER` for `customer_name`, is
        not enough - and the match is never better than `QUALIFIED_SCORE`.
        """
        missing = self._left_unsaid(spec, label.text)
        if not missing:
            return False  # the usual case, and one that needs nothing of where the label stands

        headings = doc.headings_above(label)

        return any(similarity(words, h) >= ACCEPT for words in missing for h in headings)

    def _left_unsaid(self, spec: FieldSpec, text: str) -> tuple[str, ...]:
        """For each name of the field that the label says only a part of: the part it leaves out."""
        key = (spec.path, spec.name, text)
        found = self._missing.get(key)
        if found is None:
            found = tuple(
                words
                for phrase in phrases(spec)
                if label_coverage(phrase, text) >= 0.99 and (words := remainder(phrase, text))
            )
            if len(self._missing) < MAX_REMEMBERED:
                self._missing[key] = found

        return found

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
