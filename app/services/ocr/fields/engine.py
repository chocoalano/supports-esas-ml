"""Reading a document against a schema: find, check, normalise, derive - and say when unsure.

For each requested field the engine finds the places in the document whose label names it
(`matcher.py`), reads the value next to each (right of it, under it, after the colon, wrapped
onto the next lines), checks that value against the type the caller asked for, and accepts it
only if

* exactly one reading survives (two plausible readings that differ are `ambiguous`; the same
  label giving two values is a `conflict`),
* the value can be re-derived from the very text the response will cite (`verify.py`), and
* the engine's own per-word figures do not say the characters were hard to read.

Anything else is `null` with a status and a reason code, never a best guess. A schema field
that nothing in the document names is `not_found`; it is not filled with a default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.core.errors import InvalidSchemaError
from app.services.ocr import glyphs as shapes
from app.services.ocr.fields.document import DocumentModel, Label, Ref
from app.services.ocr.fields.lexicon import coverage, phrase_tokens, remainder, similarity
from app.services.ocr.fields.matcher import (
    ACCEPT,
    QUALIFIED_SCORE,
    RIVAL_MARGIN,
    Matcher,
    Score,
    phrases,
)
from app.services.ocr.fields.normalize import (
    MINUS_SIGNS,
    Context,
    ValueRejected,
    amount_notations,
    date_order_of,
    date_spans,
    datetime_span,
    find_dates,
    normalize,
    to_json,
)
from app.services.ocr.fields.patterns import PatternTooCostly
from app.services.ocr.fields.results import (
    AMBIGUOUS,
    CONFLICT,
    DERIVED,
    EXTRACTED,
    INVALID,
    LOW_CONFIDENCE,
    NOT_FOUND,
    RESOLVED,
    CandidateInfo,
    FieldResult,
)
from app.services.ocr.fields.schema import NUMERIC, FieldSpec, Options, SchemaSpec
from app.services.ocr.fields.semantic import SemanticScorer
from app.services.ocr.fields.verify import verify

#: Candidates within this much of the best one compete with it.
BAND = 0.08
#: A value read from a sentence rather than a label is trusted a little less than a labelled one.
NARRATIVE_SCORE = 0.78
#: A value whose words average below this was hard to read.
LOW_MEAN = 0.70
#: ...and a critical one (a number, a date, an identifier) is held to its weakest word.
LOW_MIN_CRITICAL = 0.55
#: A critical value whose weakest word is below this is read again before it is trusted.
VERIFY_BELOW = 0.85
MAX_REREADS = 12
NARRATIVE_WINDOW_WORDS = 8
#: A value found only because the field's pattern fits it, with no label: ranked like a sentence.
PATTERN_SCORE = 0.78
#: A pattern whose shortest match is this long is specific enough to search the page for.
MIN_IDENTIFYING_WIDTH = 8
#: What may cling to a word without being part of it when the pattern is tried on it.
_WORD_EDGES = ".,;:()<>[]{}\"'"
_SEPARATORS = " \t,;/|:-–—"
#: A field named for one of these wants a percentage, and may be given one.
_RATE_WORDS = frozenset(
    {"rate", "persen", "percent", "percentage", "pct", "tarif", "bunga", "interest", "diskon"}
)
_NUMBER_TOKEN = re.compile(rf"(?<![\w.,])[{MINUS_SIGNS}+]?\d[\d.,]*")


def family(spec: FieldSpec) -> str:
    if spec.type in ("date", "datetime"):
        return "date"
    if spec.type in NUMERIC:
        return "number"

    return spec.type


def is_critical(spec: FieldSpec, value: Any) -> bool:
    """Dates, numbers, and identifiers: where one wrong character is a different fact."""
    if spec.type in ("date", "datetime", *NUMERIC):
        return True
    if spec.type != "string" or not isinstance(value, str):
        return False

    return bool(re.search(r"\d", value)) and (" " not in value.strip() or spec.pattern is not None)


@dataclass
class Cand:
    label: Label | None
    refs: list[Ref]
    text: str
    relation: str
    score: Score
    rank: float
    shared: bool = False
    #: Fields that name the same label but ask for another kind of value (a combined label).
    siblings: list[FieldSpec] = field(default_factory=list)

    @property
    def key(self) -> str:
        return " ".join(self.label.text.casefold().split()) if self.label else ""


@dataclass
class Read:
    cand: Cand
    value: Any = None
    reason: str | None = None
    steps: tuple[str, ...] = ()
    refs: list[Ref] = field(default_factory=list)


@dataclass
class Outcome:
    results: dict[str, FieldResult]
    data: dict[str, Any]
    semantic_used: bool = False
    semantic_partial: bool = False
    #: What reading values again did: `rereads` asked of the page, and how each check ended.
    verification: dict[str, int] = field(default_factory=dict)
    #: Table cell -> where on the page it came from (table, record, column, page, spans). Never
    #: serialised: it is how a cell is shown to belong to its row, and how a test can see it did.
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class _Run:
    doc: DocumentModel
    ctx: Context
    matcher: Matcher
    labels: list[Label]
    leaves: list[FieldSpec]
    parents: dict[str, FieldSpec]
    options: Options
    deadline: Any
    reread: Any = None
    languages: tuple[str, ...] = ("ind", "eng")
    max_rereads: int = MAX_REREADS
    verify_below: float = VERIFY_BELOW
    verify_all: bool = False
    #: `look(page, box, text) -> list[shapes.Evidence] | None`: what the shapes of a word's
    #: look-alike characters say. None when the check is off or the document has no pictures.
    look: Any = None
    glyph_mode: str = "off"
    max_verify_scale: float = 3.0
    stats: dict[str, int] = field(default_factory=dict)
    results: dict[str, FieldResult] = field(default_factory=dict)
    ranks: dict[tuple[str, int], tuple[Score, float]] = field(default_factory=dict)
    title_scores: dict[tuple[str, str], float] = field(default_factory=dict)
    #: Where each cell of a table came from: its table, record, column, page and spans. Internal.
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)

    def tick(self) -> None:
        """One small unit of work is done: is the time up, has the client left?

        Asked per label, per line and per row, not only per field: one field against a long
        document is thousands of units, and the deadline has to be able to fall between them.
        """
        if self.deadline is not None:
            self.deadline.checkpoint()


class FieldEngine:
    def __init__(
        self,
        *,
        scorer: SemanticScorer | None = None,
        max_texts: int = 4000,
        allow_semantic_only: bool = False,
        max_array_items: int = 200,
        max_rereads: int = MAX_REREADS,
        verify_below: float = VERIFY_BELOW,
        verify_scope: str = "critical",
        glyph_mode: str = "correct",
        max_verify_scale: float = 3.0,
    ) -> None:
        self._scorer = scorer
        self._max_texts = max_texts
        self._allow_only = allow_semantic_only
        self.max_array_items = max_array_items
        self._max_rereads = max_rereads
        self._verify_below = verify_below
        self._verify_scope = verify_scope
        self._glyph_mode = glyph_mode
        self._max_verify_scale = max_verify_scale

    # -- the request ---------------------------------------------------------------------------

    def run(
        self,
        doc: DocumentModel,
        schema: SchemaSpec,
        options: Options,
        *,
        deadline: Any = None,
        reread: Any = None,
        glyphs: Any = None,
        languages: tuple[str, ...] = ("ind", "eng"),
    ) -> Outcome:
        """`reread(page, box, languages, scale) -> text | None` reads a place on the page again;
        without it the first reading decides, as it always did. `glyphs(page, box, text)` says what
        the shapes of a word's look-alike characters allow them to be (`glyphs.py`)."""
        _require_reference_dates(schema.root, options)
        ctx = Context(options.date_order, options.number_style, _infer_style(doc))

        leaves: list[FieldSpec] = []
        objects: list[FieldSpec] = []
        parents: dict[str, FieldSpec] = {}
        table_fields: list[FieldSpec] = []
        _collect(schema.root, leaves, objects, parents, table_fields)

        def tick() -> None:
            if deadline is not None:
                deadline.checkpoint()

        named: dict[str, bool] = {}

        def names_a_field(text: str) -> bool:
            tick()
            if text not in named:
                named[text] = any(
                    max((similarity(p, text) for p in phrases(leaf)), default=0.0) >= ACCEPT
                    for leaf in leaves
                )
            return named[text]

        labels = doc.labels(include_bare=True)
        # `Rute - Batam - Tanjung Pinang`: a dash makes a label only of a word a field is asked for.
        labels += doc.dash_labels(names_a_field)
        competitors: set[str] = set()
        for label in labels:
            tick()
            if doc.stands_as_label(label):
                competitors.add(label.text)
        scorer = self._scorer if options.semantic != "off" else None
        matcher = Matcher(
            leaves=leaves,
            extra_leaves=table_fields,
            competitors=competitors,
            objects=objects,
            labels=labels,
            scorer=scorer,
            max_texts=self._max_texts,
            allow_semantic_only=self._allow_only,
        )
        state = _Run(doc, ctx, matcher, labels, leaves, parents, options, deadline)
        state.reread, state.languages = reread, languages
        state.max_rereads, state.verify_below = self._max_rereads, self._verify_below
        state.verify_all = self._verify_scope == "all"
        state.glyph_mode = self._glyph_mode
        state.max_verify_scale = self._max_verify_scale
        state.look = glyphs if self._glyph_mode != "off" else None
        data = self._object(schema.root, state)

        return Outcome(
            results=state.results,
            data=data,
            semantic_used=matcher.semantic_used,
            semantic_partial=matcher.semantic_partial,
            verification=dict(state.stats),
            provenance=state.provenance,
        )

    # -- structure -----------------------------------------------------------------------------

    def _object(self, spec: FieldSpec, st: _Run) -> dict[str, Any]:
        scalars: dict[str, FieldResult] = {}
        nested: dict[str, Any] = {}

        for child in spec.children:
            if st.deadline is not None:
                st.deadline.checkpoint()
            if child.is_scalar:
                result = self._scalar(child, st)
                scalars[child.name] = result
                st.results[child.path] = result
            elif child.type == "object":
                nested[child.name] = self._object(child, st)
            else:
                nested[child.name] = self._array(child, st)

        self._derive(spec, scalars, st)

        out: dict[str, Any] = {}
        for child in spec.children:
            if child.is_scalar:
                out[child.name] = to_json(child, scalars[child.name].value)
            else:
                out[child.name] = nested[child.name]

        return out

    def _array(self, spec: FieldSpec, st: _Run) -> Any:
        from app.services.ocr.fields import tables

        return tables.extract_array(self, spec, st)

    # -- one scalar field ----------------------------------------------------------------------

    def _scalar(self, spec: FieldSpec, st: _Run) -> FieldResult:
        cands = self._candidates(spec, st)
        if not cands and spec.type == "string" and spec.pattern and _identifies(spec):
            cands = self._by_pattern(spec, st)
        if not cands:
            return FieldResult(
                path=spec.path, status=NOT_FOUND, reason="no_matching_label", required=spec.required
            )

        return self.decide(spec, cands, st)

    def decide(self, spec: FieldSpec, cands: list[Cand], st: _Run) -> FieldResult:
        """One field from its candidate readings: accept one, or say why none can be."""
        cands = sorted(cands, key=lambda c: -c.rank)
        top = cands[0].rank
        band = [c for c in cands if c.rank >= top - BAND]
        reads = [self._read(spec, c, st) for c in band]
        valid = [r for r in reads if r.reason is None]

        if not valid:
            first = reads[0]
            if first.reason == "placeholder":
                # The form says "none": nothing to fill in, which is not a mistake to review.
                return self._fail(spec, st, NOT_FOUND, "placeholder", first.cand, band)
            return self._fail(spec, st, INVALID, first.reason, first.cand, band)

        distinct: dict[Any, list[Read]] = {}
        for read in valid:
            distinct.setdefault(_hashable(read.value), []).append(read)

        if len(distinct) > 1:
            same_label = len({r.cand.key for r in valid}) == 1 and valid[0].cand.label is not None
            status = CONFLICT if same_label else AMBIGUOUS
            reason = "same_label_different_values" if same_label else "several_plausible_readings"
            return self._fail(spec, st, status, reason, valid[0].cand, band)

        chosen = valid[0]
        if chosen.cand.shared:
            return self._fail(spec, st, AMBIGUOUS, "label_shared", chosen.cand, band)

        checked = verify(st.doc, spec, chosen.refs, chosen.value, st.ctx)
        if isinstance(checked, str):
            return self._fail(spec, st, INVALID, checked, chosen.cand, band)

        steps = chosen.steps
        if len(distinct[_hashable(chosen.value)]) > 1:
            steps = (*steps, "corroborated")

        seen = self._look_at_shapes(spec, st, checked, chosen)
        look_alike = _look_alike_characters(
            spec, seen.resolution.text if seen else chosen.value, seen.confirmed if seen else ()
        )
        if look_alike:
            result = self._fail(spec, st, LOW_CONFIDENCE, "ambiguous_characters", chosen.cand, band)
            result.page, result.source_text, result.refs = checked.page, checked.text, chosen.refs
            result.box, result.ocr_confidence = checked.box, checked.confidence
            result.steps = (*steps, f"look_alike:{look_alike}")

            return result

        if seen is not None and seen.resolution.doubts:
            return self._shapes_hold(
                spec, st, checked, chosen, band, steps, "ambiguous_characters", seen
            )

        hard = self._hard_to_read(spec, st, checked, chosen)
        verdict, readings = self._check_by_rereading(spec, st, checked, chosen, hard)
        if verdict == "verified":
            steps, hard = (*steps, "verified_by_reread"), False
        elif verdict == "disagree":
            result = self._fail(spec, st, LOW_CONFIDENCE, "readings_disagree", chosen.cand, band)
            result.page, result.source_text, result.refs = checked.page, checked.text, chosen.refs
            result.box, result.ocr_confidence = checked.box, checked.confidence
            result.candidates += [
                CandidateInfo(checked.page, text, 0.0, to_json(spec, value), "reread")
                for text, value in readings
            ]

            return result
        elif verdict == "inconclusive" and not hard:
            steps = (*steps, "reread_inconclusive")

        if hard:
            result = self._fail(spec, st, LOW_CONFIDENCE, "hard_to_read", chosen.cand, band)
            result.page, result.source_text, result.refs = checked.page, checked.text, chosen.refs
            result.box, result.ocr_confidence = checked.box, checked.confidence

            return result

        value = chosen.value
        if seen is not None and seen.resolution.replaced:
            value = self._corrected(spec, st, seen)
            if value is None:
                return self._shapes_hold(
                    spec, st, checked, chosen, band, steps, "glyph_disagrees", seen
                )
            steps = (
                *steps,
                *(f"glyph_corrected:{i}:{old}>{new}" for i, old, new in seen.resolution.replaced),
            )

        return FieldResult(
            path=spec.path,
            status=EXTRACTED,
            value=value,
            page=checked.page,
            source_text=checked.text,
            refs=chosen.refs,
            box=checked.box,
            ocr_confidence=checked.confidence,
            match_score=round(chosen.cand.score.combined, 4),
            basis=chosen.cand.score.basis,
            steps=steps,
            required=spec.required,
        )

    def _look_at_shapes(self, spec: FieldSpec, st: _Run, evidence, chosen: Read):  # noqa: ANN001, ANN202
        """What the shapes of this value's look-alike characters say, or None when not asked.

        Only a critical string that is exactly one word of an OCR'd page: a text layer has no
        shapes to misread, and a value of several words cannot be matched mark for mark.
        """
        if st.look is None or spec.type != "string" or not isinstance(chosen.value, str):
            return None
        if len(chosen.refs) != 1 or not is_critical(spec, chosen.value):
            return None

        ref = chosen.refs[0]
        if st.doc.method(ref.page) == "native":
            return None
        line = st.doc.line(ref.page, ref.line)
        words = [w for w in line.words if w.start < ref.end and w.end > ref.start] if line else []
        if len(words) != 1 or words[0].box is None or words[0].text != chosen.value:
            return None
        if words[0].confidence is None:
            return None  # a text layer has no shapes to misread (a hybrid page mixes both)

        found = st.look(ref.page, words[0].box, words[0].text)
        if not found:
            return None
        st.stats["glyph_checked"] = st.stats.get("glyph_checked", 0) + 1

        return _Shapes(shapes.resolve(chosen.value, found), _confirmed(found), found)

    def _corrected(self, spec: FieldSpec, st: _Run, seen: _Shapes) -> Any:
        """The value the shapes correct it to - or None: not asked to apply it, or the schema,
        which the caller wrote and the shapes did not, will not have it."""
        if st.glyph_mode != "correct":
            return None
        try:
            return normalize(spec, seen.resolution.text, st.ctx).value
        except ValueRejected:
            return None

    def _shapes_hold(
        self,
        spec: FieldSpec,
        st: _Run,
        evidence,  # noqa: ANN001
        chosen: Read,
        band: list[Cand],
        steps: tuple[str, ...],
        reason: str,
        seen: _Shapes,
    ) -> FieldResult:
        """The value is held: the shapes contradict what was read, and either cannot say what
        it is (`ambiguous_characters`) or were not allowed to decide (`glyph_disagrees`)."""
        result = self._fail(spec, st, LOW_CONFIDENCE, reason, chosen.cand, band)
        result.page, result.source_text, result.refs = evidence.page, evidence.text, chosen.refs
        result.box, result.ocr_confidence = evidence.box, evidence.confidence
        result.steps = (
            *steps,
            *(f"glyph_doubt:{d.index}:{d.char}" for d in seen.resolution.doubts),
        )

        offered = _alternatives(chosen.value, seen.resolution)
        for text in offered:
            try:
                value = normalize(spec, text, st.ctx).value
            except ValueRejected:
                continue
            result.candidates.append(
                CandidateInfo(evidence.page, text, 0.0, to_json(spec, value), "glyph")
            )

        return result

    def _check_by_rereading(
        self,
        spec: FieldSpec,
        st: _Run,
        evidence,
        chosen: Read,
        hard: bool,  # noqa: ANN001
    ) -> tuple[str, list[tuple[str, Any]]]:
        """Read the place again, once per language model (or at two scales), and compare.

        Only a value that was not read with high confidence is worth it, and only if it is
        critical or was already held back; a text layer has nothing to read again. Returns
        `verified` (every reading that could be read agrees), `disagree` (one of them does
        not), `inconclusive` (none could be read) or `skipped`.
        """
        if (
            st.reread is None
            or evidence.box is None
            or evidence.confidence is None
            or st.doc.method(evidence.page) == "native"
        ):
            return "skipped", []

        floor = min(
            (c for ref in chosen.refs if (c := st.doc.min_confidence_of(ref)) is not None),
            default=None,
        )
        suspicious = (
            is_critical(spec, chosen.value) and floor is not None and floor < st.verify_below
        )
        if not (hard or suspicious or st.verify_all):
            return "skipped", []

        # The enlargement is capped (low resource: the second look is allowed 300 dpi at most), and
        # two readings at the same scale of the same place would be one reading twice.
        first, second = min(2.0, st.max_verify_scale), min(3.0, st.max_verify_scale)
        if len(st.languages) > 1:
            plan = [((language,), first) for language in st.languages]
        else:
            plan = [(st.languages, first)] + ([(st.languages, second)] if second > first else [])

        readings: list[tuple[str, Any]] = []
        asked = 0
        for languages, scale in plan:
            if st.stats.get("rereads", 0) >= st.max_rereads:
                break
            if st.deadline is not None:
                st.deadline.checkpoint()
            st.stats["rereads"] = st.stats.get("rereads", 0) + 1
            asked += 1
            text = st.reread(evidence.page, evidence.box, languages, scale)
            if not text:
                continue
            try:
                readings.append((text, normalize(spec, text, st.ctx).value))
            except ValueRejected:
                continue

        if not asked:
            return "skipped", []  # the budget is spent: the first reading decides
        if not readings:
            st.stats["inconclusive"] = st.stats.get("inconclusive", 0) + 1
            return "inconclusive", []
        if all(value == chosen.value for _, value in readings):
            st.stats["verified"] = st.stats.get("verified", 0) + 1
            return "verified", readings

        st.stats["disagreed"] = st.stats.get("disagreed", 0) + 1

        return "disagree", readings

    def _hard_to_read(self, spec: FieldSpec, st: _Run, evidence, chosen: Read) -> bool:  # noqa: ANN001
        if evidence.confidence is None:
            return False  # a text layer has no recognition figures to be poor
        if evidence.confidence < LOW_MEAN:
            return True
        if not is_critical(spec, chosen.value):
            return False

        # `is not None`, not truthiness: a word read with a confidence of exactly 0.0 has a
        # figure, and it is the lowest one there is.
        floor = min(
            (c for ref in chosen.refs if (c := st.doc.min_confidence_of(ref)) is not None),
            default=None,
        )

        return floor is not None and floor < LOW_MIN_CRITICAL

    def _fail(
        self,
        spec: FieldSpec,
        st: _Run,
        status: str,
        reason: str | None,
        cand: Cand,
        band: list[Cand],
    ) -> FieldResult:
        result = FieldResult(
            path=spec.path,
            status=status,
            reason=reason,
            match_score=round(cand.score.combined, 4),
            required=spec.required,
        )
        for each in band:
            text = " ".join(st.doc.text_of(r) or "" for r in each.refs).strip()
            result.candidates.append(
                CandidateInfo(
                    page=each.refs[0].page, source_text=text, match_score=round(each.rank, 4)
                )
            )
        if status in (AMBIGUOUS, CONFLICT, INVALID) and cand.refs:
            result.page = cand.refs[0].page
            result.source_text = " ".join(st.doc.text_of(r) or "" for r in cand.refs).strip()
            result.refs = list(cand.refs)

        return result

    # -- reading a candidate -------------------------------------------------------------------

    def _read(self, spec: FieldSpec, cand: Cand, st: _Run) -> Read:
        refs, text, steps = list(cand.refs), cand.text, []

        if (
            spec.type == "string"
            and len(refs) == 1
            and (cand.siblings or _label_adds_a_date(spec, cand.label))
        ):
            carved = _carve(spec, st, refs[0], text, cand.siblings)
            if isinstance(carved, str):
                return Read(cand, reason=carved, refs=refs)
            refs, text = [carved], st.doc.text_of(carved) or ""
            steps.append("split_combined_value")

        try:
            normalized = normalize(spec, text, st.ctx)
        except ValueRejected as exc:
            return Read(cand, reason=exc.reason, refs=refs)

        if family(spec) == "date" and len(refs) == 1:
            # The evidence is the value and nothing around it - found the way the value was read
            # (the field's own date order), and for a datetime with its time: evidence that has
            # lost the time is evidence of a date, and re-deriving the value from it fails.
            if spec.type == "datetime":
                span = datetime_span(spec, text, st.ctx)
            else:
                hits = find_dates(text, date_order_of(spec, st.ctx))
                span = (hits[0].start, hits[0].end) if hits else None
            if span is not None:
                base = refs[0]
                refs = [Ref(base.page, base.line, base.start + span[0], base.start + span[1])]

        return Read(cand, normalized.value, None, (*normalized.steps, *steps), refs)

    # -- candidates ----------------------------------------------------------------------------

    def _rank(self, st: _Run, spec: FieldSpec, label: Label) -> tuple[Score, float]:
        key = (spec.path, id(label))
        if key not in st.ranks:
            score = st.matcher.score(spec, label.text)
            if score.combined < ACCEPT and st.matcher.qualified(st.doc, label, spec):
                score = Score(score.lexical, score.semantic, QUALIFIED_SCORE, "section")
            parent = st.parents.get(spec.path)
            ctx = (
                st.matcher.context(st.doc, label, parent)
                if parent is not None and parent.path
                else 0.0
            )
            st.ranks[key] = (score, score.combined + 0.5 * ctx)

        return st.ranks[key]

    def _is_a_label(self, st: _Run, ref: Ref) -> bool:
        """Is what stands here a label rather than a value? Never a value for another label."""
        segment = st.doc.segment_at(ref)
        if segment is not None and st.doc.labels_in(segment) is not None:
            return True

        return self._is_label_like(st, st.doc.text_of(ref) or "")

    def _is_label_like(self, st: _Run, text: str) -> bool:
        return st.matcher.names_a_field(text)

    def _candidates(self, spec: FieldSpec, st: _Run) -> list[Cand]:
        out: list[Cand] = []

        for label in st.labels:
            st.tick()
            score, rank = self._rank(st, spec, label)
            if score.combined < ACCEPT:
                continue

            others = [
                (other, *self._rank(st, other, label))
                for other in st.leaves
                if other.path != spec.path
            ]
            viable = [(o, s, r) for o, s, r in others if s.combined >= ACCEPT]
            if any(r > rank + RIVAL_MARGIN for _, _, r in viable):
                continue  # another field names this label clearly better

            at_par = [o for o, _, r in viable if abs(r - rank) <= RIVAL_MARGIN]
            same = [o for o in at_par if family(o) == family(spec)]
            different = [o for o in at_par if family(o) != family(spec)]

            for refs, relation in self._values_for(spec, label, st):
                text = " ".join(st.doc.text_of(r) or "" for r in refs).strip()
                if not text:
                    continue
                out.append(
                    Cand(
                        label,
                        refs,
                        text,
                        relation,
                        score,
                        rank,
                        shared=bool(same),
                        siblings=different,
                    )
                )

        if family(spec) in ("date", "number"):
            out.extend(self._narrative(spec, st, out))

        return out

    def _values_for(self, spec: FieldSpec, label: Label, st: _Run):
        if label.kind == "colon":
            first, relation = [label.inline], "inline"
        else:
            right = [ref for ref in st.doc.values_right(label)[:1] if not self._is_a_label(st, ref)]
            if right:
                first, relation = right, "right"
            else:
                first = [
                    ref for ref in st.doc.values_below(label)[:1] if not self._is_a_label(st, ref)
                ]
                relation = "below"

        if not first:
            return []
        if spec.type == "string" and spec.pattern is None:
            first = [
                *first,
                *st.doc.continuation_after(first[0], lambda text: self._is_label_like(st, text)),
            ]

        return [(first, relation)]

    def _by_pattern(self, spec: FieldSpec, st: _Run) -> list[Cand]:
        """Every word of the document that the field's own pattern fits, when no label named it.

        Only for a pattern specific enough to identify something (see `_identifies`). One distinct
        match is the value; several different ones are several readings, and `decide` reports
        them as ambiguous rather than choosing.
        """
        score = Score(1.0, None, PATTERN_SCORE, "pattern")
        found: list[Cand] = []
        for line in st.doc.lines:
            st.tick()
            position = 0
            for word in line.text.split(" "):
                start = position
                position += len(word) + 1
                bare = word.strip(_WORD_EDGES)
                if not bare or not _fits(spec, bare):
                    continue
                begin = start + word.index(bare)
                ref = Ref(line.page, line.index, begin, begin + len(bare))
                found.append(Cand(None, [ref], bare, "pattern", score, PATTERN_SCORE))

        return found

    def _narrative(self, spec: FieldSpec, st: _Run, existing: list[Cand]) -> list[Cand]:
        """A date or a number written inside a sentence, with the field's words just before it."""
        found: list[Cand] = []
        taken = [(r.page, r.line, r.start, r.end) for c in existing for r in c.refs]
        asks_for_a_rate = any(
            token.text in _RATE_WORDS or "persen" in token.concepts
            for phrase in phrases(spec)
            for token in phrase_tokens(phrase)
        )

        for line in st.doc.lines:
            st.tick()
            if family(spec) == "date":
                order = date_order_of(spec, st.ctx)
                spans = [(h.start, h.end) for h in find_dates(line.text, order)]
            else:
                spans = [(m.start(), m.end()) for m in _NUMBER_TOKEN.finditer(line.text)]

            for start, end in spans:
                if any(
                    p == line.page and ln == line.index and start < e and end > s
                    for p, ln, s, e in taken
                ):
                    continue
                if (
                    family(spec) == "number"
                    and line.text[end : end + 1] == "%"
                    and not asks_for_a_rate
                ):
                    continue  # `Government Tax 11%`: 11 is what the tax is computed at, not the tax

                window = " ".join(line.text[:start].split()[-NARRATIVE_WINDOW_WORDS:])
                if not any(coverage(phrase, window) >= 0.99 for phrase in phrases(spec)):
                    continue

                score = Score(1.0, None, NARRATIVE_SCORE, "narrative")
                found.append(
                    Cand(None, [Ref(line.page, line.index, start, end)], line.text[start:end],
                         "narrative", score, NARRATIVE_SCORE)
                )  # fmt: skip

        return found

    # -- derivation ----------------------------------------------------------------------------

    def _derive(self, parent: FieldSpec, scalars: dict[str, FieldResult], st: _Run) -> None:
        from app.services.ocr.fields.derive import compute

        pending = [c for c in parent.children if c.is_scalar and c.derive is not None]
        done: set[str] = set()

        def settle(spec: FieldSpec) -> None:
            if spec.name in done:
                return
            done.add(spec.name)
            derive = spec.derive
            for source in derive.sources:
                dependency = next((c for c in pending if c.name == source), None)
                if dependency is not None:
                    settle(dependency)

            documented = scalars[spec.name]
            sources = [scalars[name] for name in derive.sources]
            if not all(r.status in RESOLVED for r in sources):
                if documented.status == NOT_FOUND:
                    documented.reason = "dependency_unresolved"
                return

            values = {name: scalars[name].value for name in derive.sources}
            try:
                derived = compute(derive, spec, values, st.options.reference_date)
            except ValueRejected as exc:
                if documented.status == NOT_FOUND:
                    scalars[spec.name] = st.results[spec.path] = FieldResult(
                        path=spec.path, status=INVALID, reason=exc.reason, required=spec.required
                    )
                return

            if documented.status == EXTRACTED:
                if documented.value == derived.value:
                    documented.steps = (*documented.steps, "agrees_with_derivation")
                    return
                scalars[spec.name] = st.results[spec.path] = FieldResult(
                    path=spec.path,
                    status=CONFLICT,
                    reason="document_value_differs_from_derivation",
                    page=documented.page,
                    source_text=documented.source_text,
                    refs=documented.refs,
                    source_fields=derive.sources,
                    reference_date=derived.reference_date,
                    required=spec.required,
                    candidates=[
                        CandidateInfo(
                            documented.page or 0,
                            documented.source_text or "",
                            documented.match_score or 0.0,
                            to_json(spec, documented.value),
                            "written_in_document",
                        ),
                        CandidateInfo(0, "", 0.0, to_json(spec, derived.value), "derived"),
                    ],
                )
                return

            if documented.status == NOT_FOUND:
                scalars[spec.name] = st.results[spec.path] = FieldResult(
                    path=spec.path,
                    status=DERIVED,
                    value=derived.value,
                    steps=derived.steps,
                    source_fields=tuple(_paths(parent, derive.sources)),
                    reference_date=derived.reference_date,
                    required=spec.required,
                )

        for spec in pending:
            settle(spec)


# --- helpers ---------------------------------------------------------------------------------


def _paths(parent: FieldSpec, names: tuple[str, ...]) -> list[str]:
    return [f"{parent.path}.{n}" if parent.path else n for n in names]


#: Letters and the digit they are mistaken for. A Roman numeral is made of the first row.
_LOOK_ALIKES = (
    ("IVXLCDM", "1"),  # a Roman month read as digits, or the other way round: XI / X1
    ("Il", "1"),
    ("O", "0"),
    ("S", "5"),
    ("B", "8"),
    ("Z", "2"),
    ("G", "6"),
)
_NEXT_TO_EACH_OTHER = [
    re.compile(f"[{letters}]{digit}|{digit}[{letters}]") for letters, digit in _LOOK_ALIKES
]


@dataclass
class _Shapes:
    resolution: shapes.Resolution
    #: Positions the shapes settle: what the picture shows is what was (or now is) written there.
    confirmed: frozenset[int]
    evidence: list[shapes.Evidence]


def _confirmed(evidence: list[shapes.Evidence]) -> frozenset[int]:
    """Positions whose character the picture pins to one kind: a zero, a letter O, a one, or a
    letter's stroke. A set that spans a digit and a letter settles nothing."""
    done = set()
    for item in evidence:
        if not item.allows:
            continue
        kinds = {ch.isdigit() for ch in item.allows}
        if len(kinds) == 1 and (len(item.allows) == 1 or item.char in item.allows):
            done.add(item.index)

    return frozenset(done)


def _alternatives(read: str, resolution: shapes.Resolution, limit: int = 4) -> list[str]:
    """What the value would be under each character the picture allows where it doubts."""
    texts: list[str] = []
    for doubt in resolution.doubts:
        for char in sorted(doubt.allows):
            chars = list(read)
            chars[doubt.index] = char
            text = "".join(chars)
            if text != read and text not in texts:
                texts.append(text)
    if resolution.replaced and resolution.text != read:
        texts.insert(0, resolution.text)

    return texts[:limit]


_TOKEN = re.compile(r"[^\s/\\\-_.,:;()\[\]]+")


def _look_alike_characters(spec: FieldSpec, value: Any, confirmed=()) -> str | None:  # noqa: ANN001
    """A critical identifier with a letter *beside* the digit it resembles.

    `KTR/211/X1/2026` may be a Roman month (`XI`) read with a one, or may truly say X1; the
    page's text has nothing that settles it and the engine's own figure cannot, so it is not
    settled here either - the value is held for a person with what was read. Nothing is replaced.
    Side by side is where a look-alike is a doubt: `B92800` has a B and an 8 and no doubt at all.

    What can settle it is the picture: a pair whose look-alike character the shapes pin to one
    kind (`confirmed`, positions in `value`) is no longer a doubt.
    """
    if spec.type != "string" or not is_critical(spec, value):
        return None

    for token in _TOKEN.finditer(value):
        text = token.group()
        for (letters, digit), pattern in zip(_LOOK_ALIKES, _NEXT_TO_EACH_OTHER, strict=True):
            for i in range(len(text) - 1):
                if not pattern.fullmatch(text[i : i + 2]):
                    continue
                positions = (token.start() + i, token.start() + i + 1)
                open_ = [p for p in positions if value[p] in shapes.CONFUSABLE]
                if open_ and all(p in confirmed for p in open_):
                    continue  # the picture shows which it is
                return f"{letters[0]}{digit}"

    return None


def _identifies(spec: FieldSpec) -> bool:
    """Is the pattern specific enough that a match is evidence of what the field is?

    `[\\w.]+@[\\w.]+` is (an address has an @); `\\d{16}` is (sixteen digits is rare); `\\d{4}` is
    not - a year, a quantity, a postcode all fit it, and searching a page for one would find
    whichever came first.
    """
    return "@" in spec.pattern or spec.matcher.min_width >= MIN_IDENTIFYING_WIDTH


def _fits(spec: FieldSpec, word: str) -> bool:
    """Does the field's pattern fit this word? A word too long to be asked about does not."""
    try:
        return spec.matcher.fullmatch(word)
    except PatternTooCostly:
        return False


def _hashable(value: Any) -> Any:
    return (type(value).__name__, value)


def _collect(
    spec: FieldSpec,
    leaves: list[FieldSpec],
    objects: list[FieldSpec],
    parents: dict[str, FieldSpec],
    table_fields: list[FieldSpec],
) -> None:
    for child in spec.children:
        parents[child.path] = spec
        if child.is_scalar:
            leaves.append(child)
        elif child.type == "object":
            objects.append(child)
            _collect(child, leaves, objects, parents, table_fields)
        elif child.item is not None:
            table_fields.append(child)
            table_fields.extend(c for c in child.item.children if c.is_scalar)


def _require_reference_dates(spec: FieldSpec, options: Options) -> None:
    """A derivation that counts to a date nobody gave is refused, never read off a clock."""
    nodes = [*spec.children]
    for node in nodes:
        if node.type == "object":
            nodes.extend(node.children)
        elif node.type == "array" and node.item is not None and node.item.type == "object":
            nodes.extend(node.item.children)
        derive = node.derive
        if derive is None:
            continue
        needs_date = derive.operation == "age_in_years" or (
            derive.operation.startswith("duration_") and len(derive.sources) == 1
        )
        if needs_date and derive.as_of is None and options.reference_date is None:
            raise InvalidSchemaError(
                "A derivation counts to a reference date; give as_of in the schema or "
                "reference_date in the options.",
                details={"reason": "reference_date_required", "path": node.path},
            )


def _infer_style(doc: DocumentModel) -> str | None:
    """The notation the document's own amounts can only be in - when it agrees with itself.

    Only amounts (`normalize.amount_notations`): an identifier with dots in it is not evidence
    of how the page writes a quantity, and it is the weakest hint there is in any case.
    """
    styles: set[str] = set()
    for line in doc.lines:
        styles |= amount_notations(line.text)

    return styles.pop() if len(styles) == 1 else None


@dataclass(frozen=True)
class _Span:
    start: int
    end: int


def _label_adds_a_date(spec: FieldSpec, label: Label | None) -> bool:
    """Does the label ask for a date besides what the field is: `Tempat/Tgl Lahir` for a place?"""
    if label is None or family(spec) == "date":
        return False

    return any(
        "tanggal" in token.concepts
        for phrase in phrases(spec)
        for token in phrase_tokens(remainder(label.text, phrase))
    )


def _carve(
    spec: FieldSpec,
    st: _Run,
    ref: Ref,
    text: str,
    siblings: list[FieldSpec],
) -> Ref | str:
    """`Bandung, 14 Mei 1990` for a place field: what is left once the date is taken out.

    The date is cut out by where it stands, whether or not it can be read: `02-11-1990` is a date
    to leave out of a place even where nothing says which is the month. Whether the schema also
    asks for it as a field of its own is not the question - the label asked for both.
    """
    dates = [s for s in siblings if family(s) == "date"]
    order = date_order_of(dates[0], st.ctx) if dates else st.ctx.date_order
    spans = date_spans(text, order)
    if len(spans) != 1:
        return ref

    hit = _Span(*spans[0])
    before, after = text[: hit.start], text[hit.end :]
    lead = len(before) - len(before.lstrip(_SEPARATORS))
    keep_before = before.strip(_SEPARATORS)
    keep_after = after.strip(_SEPARATORS)
    if keep_before and keep_after:
        return "split_ambiguous"
    if not keep_before and not keep_after:
        return "empty_after_split"

    if keep_before:
        start = ref.start + lead

        return Ref(ref.page, ref.line, start, start + len(keep_before))

    offset = hit.end + (len(after) - len(after.lstrip(_SEPARATORS)))

    return Ref(ref.page, ref.line, ref.start + offset, ref.start + offset + len(keep_after))


__all__ = ["Cand", "FieldEngine", "Outcome", "family", "is_critical"]
