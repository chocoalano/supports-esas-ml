"""Arrays: the rows of a table, repeated records, and lists of plain values.

A table is found by its header: a row in which at least two of the item's fields each find a
column title. The titles' positions are the columns; every cell below is assigned to a column
by *where it sits* (its left edge if it is left-aligned, its right edge if it is aligned to the
right, its centre otherwise) - never by counting cells, so a blank cell leaves a blank field
and does not pull the next column over. Titles the schema did not ask for are columns too,
and what sits under them is dropped.

A row belongs to the table until something that is not a row appears: a label with a colon, a
label that names a field outside the array (`Grand Total`), or a gap far larger than the rows'
own spacing. A header repeated on the next page is skipped; rows that carry on without one are
followed when their cells still line up with the columns.

Without a table, records are read from a *headed* run of labels (`Riwayat Pendidikan` then
`Institusi : ...`, `Tahun : ...`): a record ends where one of its fields comes round again.
Without a heading there is no way to tell these labels from the document's own fields, so
nothing is made up.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, replace
from typing import Any

from app.services.ocr.fields.document import DocWord, Label, Ref, Row, Segment
from app.services.ocr.fields.engine import Cand
from app.services.ocr.fields.lexicon import coverage, covered_by, phrase_tokens
from app.services.ocr.fields.matcher import ACCEPT, Score, phrases
from app.services.ocr.fields.results import (
    AMBIGUOUS,
    EXTRACTED,
    INVALID,
    NOT_FOUND,
    FieldResult,
)
from app.services.ocr.fields.schema import FieldSpec
from app.services.ocr.types import Box

COLUMN_TOLERANCE = 0.02
#: A gap this many times the rows' own spacing ends the table.
TABLE_GAP_PITCHES = 3.0
#: ...and a line this close to the one above, starting in lower case, wraps the cell above it.
WRAP_GAP_PITCHES = 1.8
MAX_CENTRE_DISTANCE = 0.15
#: A cell may stand this many text heights beyond the lines its record was read from.
SPAN_SLACK = 0.5
#: A title is at most this many words; a header row has no more words than this in all.
MAX_TITLE_WORDS = 4
MAX_HEADER_WORDS = 24
MISREAD_MIN_LENGTH = 3
#: How far down a following page the table's header, or its columns again, are looked for.
CONTINUATION_SEARCH_ROWS = 8
#: Two headers are one table if the fields they share overlap by this much...
SAME_COLUMN_OVERLAP = 0.3
#: ...and no field of one overlaps a different field of the other by this much.
CLASH_OVERLAP = 0.5
#: Two scores this close are a tie.
ROUND_TIE = 0.02
#: A title that is only part of what the field is called - or the field only part of what the title
#: says - counts, in a row that already has a plain title, down to this score.
PARTIAL_TITLE = 0.5
#: Two titles in one header cell are at most this many words apart: a sentence is not a header.
MAX_WORDS_BETWEEN_TITLES = 1
#: A segment that covers this much of two titles is two cells, not one.
FULL_TITLE_COVER = 0.9
#: `(IDR)`, `(Rp)`, `(%)`, `[kg]`: a unit or a note in brackets, which is not a title of its own.
_UNIT = re.compile(r"[(\[][^()\[\]\s]{1,12}[)\]]")
_BULLET = re.compile(r"^\s*(?:[-•*·–]|\d+[.)])\s+")
#: `[x] Goods`, `[ ] Services`, `☑`, `☐`: a box, and whether it is ticked.
_BOX = re.compile(r"^\s*(?:\[\s*([^\]\s]?)\s*\]|([☐☑☒✓✔]))\s*")
_PIECE = re.compile(r"[^,;]+")
TABLE_SCORE = Score(1.0, None, 1.0, "table")


@dataclass(frozen=True)
class Option:
    """A run of header words that could title a field's column."""

    score: float
    length: int
    first: int
    last: int
    #: Written exactly as the field's name or one of its aliases.
    exact: bool


@dataclass
class Column:
    spec: FieldSpec | None
    x0: float
    x1: float
    #: A header word no field asked about that shares its header cell with exactly one title. It
    #: is part of that title's column unless the rows below show cells of its own under it
    #: (`_settle_columns`); until then it is a column, as every unasked-for word always was.
    joins: Column | None = None
    #: The header words, as written: what `_counter_column` reads to tell `No` from a quantity.
    title: str = ""


@dataclass
class Table:
    page: int
    row: int
    columns: list[Column]

    @property
    def fields(self) -> set[str]:
        return {c.spec.name for c in self.columns if c.spec is not None}


def extract_array(engine: Any, spec: FieldSpec, st: Any) -> Any:
    item = spec.item
    if item is None:
        return None
    if item.type == "object":
        return _object_array(engine, spec, st)
    if item.is_scalar:
        return _primitive_array(engine, spec, st)

    return _unavailable(spec, st, "unsupported_item_structure")


def _unavailable(spec: FieldSpec, st: Any, reason: str, status: str = NOT_FOUND) -> None:
    st.results[spec.path] = FieldResult(
        path=spec.path, status=status, reason=reason, required=spec.required
    )

    return None


# --- tables ---------------------------------------------------------------------------------


def _row_words(row: Row) -> list[tuple[Segment, DocWord]]:
    """The row's words in reading order, each with the segment that holds it."""
    pairs = [(seg, w) for seg in row.segments for w in seg.words if w.box is not None]

    return sorted(pairs, key=lambda pair: pair[1].box.x)


def _title_score(spec: FieldSpec, text: str, st: Any) -> float:
    key = (spec.path, text.casefold())
    if key not in st.title_scores:
        st.title_scores[key] = st.matcher.score(spec, text).combined

    return st.title_scores[key]


def _within_one(a: str, b: str) -> bool:
    """At most one letter changed, inserted or dropped."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) <= 1

    short, long = sorted((a, b), key=len)

    return any(long[:i] + long[i + 1 :] == short for i in range(len(long)))


def _could_be_misread(spec: FieldSpec, text: str) -> bool:
    """A word one letter away from a word the field's *name* goes by: `Oty` for `Qty`.

    Only the name: an alias is what the caller says the document calls it, and the dictionary
    group behind an alias (`Jumlah` also means `qty`) must not let a misread title be taken
    for a field that merely answers to a word of that group.
    """
    word = text.casefold()
    if len(word) < MISREAD_MIN_LENGTH:
        return False

    def words_of(name: str) -> set[str]:
        return {w for token in phrase_tokens(name.replace("_", " ")) for w in token.words}

    names = words_of(spec.name)
    # `lahir_umur` is `umur` of the object `lahir`, flattened into a column name. A page title
    # that is only the parent's word (`Lahir` of `Tempat Lahir`) is not a title of `umur`.
    own = words_of(spec.path.rsplit(".", 1)[-1])
    if word in names - own:
        return False

    return any(len(w) >= MISREAD_MIN_LENGTH and _within_one(w, word) for w in names)


def _span(option: Option) -> set[int]:
    return set(range(option.first, option.last + 1))


def _beaten(name: str, option: Option, best: dict[str, Option]) -> bool:
    """Is there another field whose best title overlaps this one and is at least as good?"""
    return any(
        other != name
        and _span(option) & _span(p)
        and (p.exact, round(p.score, 2)) >= (option.exact, round(option.score - ROUND_TIE, 2))
        for other, p in best.items()
    )


def _written(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _assign_header(
    fields: list[FieldSpec], words: list[tuple[Segment, DocWord]], st: Any
) -> dict[str, tuple[int, int]]:
    """field name -> the run of words (first, last index) that titles its column.

    A title is a run of up to four words, so two titles an ordinary space apart are told
    apart by which of them names a field. One run, one field, and:

    * a title written exactly as the field's name or alias beats one that is only a synonym
      (`Jumlah` is subtotal's alias and, in the dictionary, a word for quantity);
    * a title two fields want equally is given to neither - a swapped column makes every row
      wrong, an unassigned one makes a field `column_not_found`;
    * only in a row that already has two titles - plainly a header - a field left without one
      takes a single word that is one letter off a word its name goes by, if exactly one word
      and one field fit.
    """
    n = len(words)
    written = {spec.name: {_written(p) for p in phrases(spec)} for spec in fields}
    options: dict[str, list[Option]] = {}
    for spec in fields:
        found = []
        for i in range(n):
            for j in range(i, min(n, i + MAX_TITLE_WORDS)):
                if words[i][0] is not words[j][0]:
                    break  # a title never runs across a column gap
                text = " ".join(w.text for _, w in words[i : j + 1])
                score = _title_score(spec, text, st)
                if score >= ACCEPT:
                    found.append(Option(score, j - i, i, j, _written(text) in written[spec.name]))
        options[spec.name] = found

    used: set[int] = set()
    contested: set[int] = set()
    assigned: dict[str, tuple[int, int]] = {}
    remaining = [f.name for f in fields]

    while remaining:
        best: dict[str, Option] = {}
        for name in remaining:
            free = [o for o in options[name] if not (_span(o) & (used | contested))]
            if free:
                best[name] = max(free, key=lambda o: (o.exact, o.score, o.length, -o.first))
        if not best:
            break

        ready = [name for name, o in best.items() if not _beaten(name, o, best)]
        if ready:
            for name in sorted(ready, key=lambda n_: (-best[n_].exact, -best[n_].score)):
                if _span(best[name]) & used:
                    continue
                assigned[name] = (best[name].first, best[name].last)
                used |= _span(best[name])
                remaining.remove(name)
        else:
            for o in best.values():
                contested |= _span(o)

    if assigned:
        _assign_partial(fields, words, assigned, used | contested, st)

    if len(assigned) >= 2:
        left = [f for f in fields if f.name not in assigned]
        free_words = [i for i in range(n) if i not in used and i not in contested]
        near = {
            f.name: [i for i in free_words if _could_be_misread(f, words[i][1].text)] for f in left
        }
        for spec in left:
            candidates = near[spec.name]
            rivals = [o for o in left if o is not spec and set(candidates) & set(near[o.name])]
            if len(candidates) == 1 and not rivals:
                assigned[spec.name] = (candidates[0], candidates[0])
                used.add(candidates[0])

    return assigned


def _own_name(spec: FieldSpec) -> str:
    """The field's own name: `dose` of `vaccine_dose`, which is `dose` of the object `vaccine`."""
    return (
        spec.path.rsplit(".", 1)[-1].split("[")[0].replace("_", " ")
        if "." in spec.path
        else (spec.name.replace("_", " "))
    )


def _assign_partial(
    fields: list[FieldSpec],
    words: list[tuple[Segment, DocWord]],
    assigned: dict[str, tuple[int, int]],
    taken: set[int],
    st: Any,
) -> None:
    """Titles that say a little more or a little less than a field's name - `Batch No.` for `batch`,
    `Date Given` for `date`, `Dose` for `vaccine.dose` - in a row that already has a plain title.

    The title is a whole header cell (a word out of `Tempat Lahir` is not a title of `umur`), it is
    part of what the field is called or the field's own name is part of it, and it scores at least
    `PARTIAL_TITLE`. A field takes the title that holds its *own* name over one that only holds its
    object's (`Dose` over `Vaccine` for `vaccine.dose`), and a title two fields want equally is
    given to neither. The plain title in the row is what says this is a header at all; a row of
    nothing but partial titles is left alone.
    """
    cells: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(words) + 1):
        if index == len(words) or words[index][0] is not words[start][0]:
            cells.append((start, index - 1))
            start = index

    #: field -> [(covers its own name, score, cell)]
    wants: dict[str, list[tuple[int, float, tuple[int, int]]]] = {}
    for spec in fields:
        if spec.name in assigned:
            continue
        own, whole = _own_name(spec), spec.name.replace("_", " ")
        for first, last in cells:
            if any(k in taken for k in range(first, last + 1)):
                continue
            text = " ".join(w.text for _, w in words[first : last + 1])
            score = _title_score(spec, text, st)
            if score < PARTIAL_TITLE:
                continue
            holds_own = covered_by(own, text)
            if holds_own or covered_by(text, whole):
                wants.setdefault(spec.name, []).append((int(holds_own), score, (first, last)))

    best: dict[str, tuple[int, float, tuple[int, int]]] = {}
    for name, options in wants.items():
        ranked = sorted(options, key=lambda o: (-o[0], -o[1]))
        if len(ranked) > 1 and ranked[0][:2] == ranked[1][:2]:
            continue  # two cells equally its own: neither
        best[name] = ranked[0]

    for name, (holds_own, score, cell) in best.items():
        rivals = [
            o
            for other, o in best.items()
            if other != name and o[2] == cell and o[:2] >= (holds_own, score)
        ]
        if not rivals:
            assigned[name] = cell


#: A figure with a decimal part or digit groups (`284.79`, `43.600.000,00`, `-15.000,00`, `12%`),
#: or a date: what a cell of data is. A bare number (`2024`) is a year, and may head a column.
_AMOUNT = re.compile(
    r"[-+]?\(?\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?\)?|[-+]?\d+[.,]\d+%?|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
)


def _is_an_amount(text: str) -> bool:
    return _AMOUNT.fullmatch(text.strip()) is not None


def _sentence_between_titles(
    words: list[tuple[Segment, DocWord]], assigned: dict[str, tuple[int, int]]
) -> bool:
    """Do two titles in one header cell have a phrase between them? Then it is a sentence that has
    the words, not a row of titles: `Bulan pertama tanpa cicilan` is not `Bulan` and `Cicilan`."""
    runs = sorted(assigned.values())
    for (_, last), (first, _) in zip(runs, runs[1:], strict=False):
        if words[last][0] is words[first][0] and first - last - 1 > MAX_WORDS_BETWEEN_TITLES:
            return True

    return False


def _header_of(
    row: Row, fields: list[FieldSpec], st: Any, *, sentences: bool = False
) -> Table | None:
    """The row as the header of a table of `fields`, or None.

    With `sentences`, a run of words that only *has* two titles in it - `Bulan pertama tanpa
    cicilan` - still reads as one: inside a table it is skipped like a repeated header, which is
    what such a line is worth there. It never starts a table."""
    words = _row_words(row)
    if len(words) < 2 or len(words) > MAX_HEADER_WORDS:
        return None

    if any(_is_an_amount(seg.text) for seg in row.segments):
        return None  # `Total Liters  284.79`: a label and its figure. Titles do not have amounts

    assigned = _assign_header(fields, words, st)
    if len(assigned) < min(2, len(fields)):
        return None
    if not sentences and _sentence_between_titles(words, assigned):
        return None

    by_first = {
        i: (next(f for f in fields if f.name == name), j) for name, (i, j) in assigned.items()
    }
    columns: list[Column] = []
    #: The index of the last word of each column, so that a word can tell what ends just before it.
    ends: list[int] = []
    index = 0
    #: A column of words that precede a title in its header cell, waiting to be tied to it.
    leading: Column | None = None
    while index < len(words):
        if index in by_first:
            spec, last = by_first[index]
            # `Amount (IDR)`: a unit in brackets straight after a title is part of the title. Left
            # as a column of its own, it would take the cells of a short number right-aligned
            # under it - which cover it entirely and the title only in part - and lose them.
            while (
                last + 1 < len(words)
                and last + 1 not in by_first
                and words[last + 1][0] is words[last][0]
                and _UNIT.fullmatch(words[last + 1][1].text)
            ):
                last += 1
            boxes = [w.box for _, w in words[index : last + 1]]
            title = Column(
                spec,
                min(b.x for b in boxes),
                max(b.x + b.width for b in boxes),
                title=" ".join(w.text for _, w in words[index : last + 1]),
            )
            if leading is not None:
                leading.joins, leading = title, None
            columns.append(title)
            ends.append(last)
            index = last + 1
            continue
        run = [index]
        while (
            run[-1] + 1 < len(words)
            and run[-1] + 1 not in by_first
            and words[run[-1] + 1][0] is words[index][0]
        ):
            run.append(run[-1] + 1)
        index = run[-1] + 1

        # `Nama Barang`, `Book Title`: the field is named by one word of a header cell and the page
        # spells the rest. Words that share the cell with exactly one title may be part of its
        # column; whether they are is for the rows to say. Between two titles of one cell
        # (`Qty  Unit  Harga` set close) there is no telling whose they are: a column of their own.
        in_cell = words[run[0]][0]
        after = (
            columns[-1]
            if columns
            and columns[-1].spec is not None
            and ends[-1] == run[0] - 1
            and words[run[0] - 1][0] is in_cell
            else None
        )
        before = index < len(words) and index in by_first and words[index][0] is in_cell
        boxes = [words[k][1].box for k in run]
        extra = Column(
            None,
            min(b.x for b in boxes),
            max(b.x + b.width for b in boxes),
            title=" ".join(words[k][1].text for k in run),
        )
        if after is not None and not before:
            extra.joins = after
        elif before and after is None:
            leading = extra
        columns.append(extra)
        ends.append(run[-1])

    return Table(row.page, row.index, columns)


#: How many rows below a header the columns of one header cell are told apart by.
SETTLE_ROWS = 12


def _settle_columns(table: Table, st: Any) -> None:
    """Decide, from the rows under the header, which header words are columns of their own.

    `Nama Barang` is one column: a description runs under both words as one piece of text.
    `Item Description` set a space apart is two: the rows have `1` under one and `Stapler Besar`
    under the other, with a gap between them. A gap *in the rows* is the proof - the header's
    own spacing cannot be, since titles are set as close as words. Where no row shows the two
    apart, the extra word belongs to the title it shares a cell with, and so do its cells.
    """
    extras = [c for c in table.columns if c.joins is not None]
    if not extras:
        return

    rows = st.doc.rows(table.page)[table.row + 1 : table.row + 1 + SETTLE_ROWS]
    for extra in extras:
        owner = extra.joins
        if owner is None or _split_proved(extra, owner, rows):
            continue
        owner.x0, owner.x1 = min(owner.x0, extra.x0), max(owner.x1, extra.x1)
        table.columns.remove(extra)


def _split_proved(a: Column, b: Column, rows: list[Row]) -> bool:
    """Is there a row with one separate cell under `a` and another under `b`?"""
    low = min(a.x0, b.x0) - COLUMN_TOLERANCE
    high = max(a.x1, b.x1) + COLUMN_TOLERANCE
    for row in rows:
        under = {
            id(_column_for(seg.box, [a, b]))
            for seg in row.segments
            if seg.box is not None and seg.box.x + seg.box.width >= low and seg.box.x <= high
        }
        if len(under) == 2:
            return True

    return False


def _coverage(box: Box, column: Column) -> float:
    """How much of the column's title the box covers, 0.0 to 1.0 (with a little slack)."""
    width = max(column.x1 - column.x0, 1e-6)
    left = max(box.x, column.x0 - COLUMN_TOLERANCE)
    right = min(box.x + box.width, column.x1 + COLUMN_TOLERANCE)

    return max(0.0, right - left) / width


def _column_for(box: Box, columns: list[Column]) -> Column | None:
    """The column a cell sits in: the one its title is most covered by, then the closest edge.

    A long text starts under its title and runs past it; a wide number ends under its title
    and starts far to the left of it, perhaps over a neighbour's title. In both the title that
    the cell covers entirely is the column, and where two are covered equally the cell is
    aligned to one of their edges more closely than to the other's.
    """
    s0, s1 = box.x, box.x + box.width
    touching = [c for c in columns if _coverage(box, c) > 0]
    if touching:
        return max(
            touching,
            key=lambda c: (
                round(min(_coverage(box, c), 1.0), 3),
                -min(abs(s0 - c.x0), abs(s1 - c.x1)),
            ),
        )

    centre = (s0 + s1) / 2
    nearest = min(columns, key=lambda c: abs(centre - (c.x0 + c.x1) / 2))
    if abs(centre - (nearest.x0 + nearest.x1) / 2) > MAX_CENTRE_DISTANCE:
        return None

    return nearest


def _is_outside_label(seg: Segment, st: Any) -> bool:
    return st.matcher.names_a_field(seg.text) or st.doc.labels_in(seg) is not None


def _overlap(a: Column, b: Column) -> float:
    """How much of the narrower of two column titles lies over the other, 0.0 to 1.0."""
    shared = min(a.x1, b.x1) - max(a.x0, b.x0)

    return max(0.0, shared) / max(min(a.x1 - a.x0, b.x1 - b.x0), 1e-6)


def _same_table(a: Table, b: Table) -> bool:
    """Do two headers describe one table: the fields they share sit in the same columns, and no
    field of one sits where the other puts a different field? A header that lost a title to the
    engine on one page is still the table of the page that kept it."""
    left = {c.spec.name: c for c in a.columns if c.spec is not None}
    right = {c.spec.name: c for c in b.columns if c.spec is not None}
    common = set(left) & set(right)
    if not common or any(_overlap(left[n], right[n]) < SAME_COLUMN_OVERLAP for n in common):
        return False

    return not any(
        name != other and _overlap(left[name], right[other]) >= CLASH_OVERLAP
        for name in left
        for other in right
    )


def _find_table(engine: Any, spec: FieldSpec, st: Any) -> Table | str | None:
    """The table (its first header, the fullest header's columns), `several_tables`, or None."""
    fields = _leaves(spec.item)
    found: list[Table] = []
    for page in st.doc.page_numbers():
        last_header = -2
        for row in st.doc.rows(page):
            st.tick()
            table = _header_of(row, fields, st)
            if table is None:
                continue
            if row.index == last_header + 1:
                last_header = (
                    row.index
                )  # the second line of a header of two: not a table of its own
                continue
            last_header = row.index
            found.append(table)

    if not found:
        return None

    first = found[0]
    same = [t for t in found if t is first or _same_table(first, t)]
    kept = {id(t) for t in same}
    if any(id(t) not in kept and len(t.fields) >= 2 for t in found):
        return "several_tables"

    fullest = max(same, key=lambda t: len(t.fields))

    return Table(first.page, first.row, fullest.columns)


#: `I. PEKERJAAN PERSIAPAN`, `B) Peralatan`: a numeral or a letter, a stop, and the group's name.
_SECTION = re.compile(r"(?:[IVXLC]{1,5}|[A-Z])[.)]\s+(?P<name>\S.*)")


def _is_a_section(row: Row) -> bool:
    """Is this row the heading of a group of rows - `I. PEKERJAAN PERSIAPAN` - and not a row?

    One cell of text, begun by a Roman numeral (or a letter) and a stop, the name in capitals:
    nothing a record is made of, and nothing that ends the table either - the group's rows follow.
    A description in capitals that wraps has no numeral in front of it."""
    if len(row.segments) != 1:
        return False
    match = _SECTION.fullmatch(row.segments[0].text.strip())
    name = match["name"] if match else ""

    return bool(match) and name == name.upper() and sum(c.isalpha() for c in name) >= 3


def _is_a_note(row: Row, table: Table) -> bool:
    """Is this row one run of words wider than a cell, with no figure in it and nothing beside it?

    `Fines are charged per day after the due date.` under a table, `bersambung ke halaman
    berikutnya` at the foot of a page. Cut at the titles it passes under, it would hand a book
    title, a due date and a fine their words. A row is cells in columns; this is a line of prose.
    A line with a digit in it is not decided here: that is a sentence the layout cannot judge.
    """
    if len(row.segments) != 1 or row.segments[0].box is None:
        return False

    segment = row.segments[0]
    spanned = [c for c in table.columns if _coverage(segment.box, c) >= FULL_TITLE_COVER]

    return len(spanned) >= 2 and not any(ch.isdigit() for ch in segment.text)


def _assign(row: Row, table: Table) -> list[tuple[int, Ref]]:
    """The row's text, cell by cell, each with the position of its column in the table.

    A segment across two titles is cut at the word where the text passes from one column to the
    next: the engine saw one run, the page has two cells. Columns nothing asked about are here
    too - `_counter_column` reads them - and `_cells_of` leaves them out.
    """
    out: list[tuple[int, Ref]] = []
    position = {id(column): index for index, column in enumerate(table.columns)}

    def put(column: Column | None, ref: Ref) -> None:
        if column is not None:
            out.append((position[id(column)], ref))

    for seg in row.segments:
        if seg.box is None:
            continue
        spanned = [c for c in table.columns if _coverage(seg.box, c) >= FULL_TITLE_COVER]
        if len(spanned) < 2:
            put(_column_for(seg.box, table.columns), seg.ref)
            continue

        runs: list[tuple[Column | None, list[DocWord]]] = []
        for word in seg.words:
            column = _column_for(word.box, table.columns) if word.box else None
            if _continues_the_cell(word, runs, table):
                column = runs[-1][0]
            if runs and runs[-1][0] is column:
                runs[-1][1].append(word)
            else:
                runs.append((column, [word]))
        for column, members in runs:
            put(column, Ref(seg.page, seg.line, members[0].start, members[-1].end))

    return out


def _cells_of(row: Row, table: Table) -> dict[str, list[Ref]]:
    """The row's cells of the columns the schema asked for, by field name."""
    cells: dict[str, list[Ref]] = {}
    for position, ref in _assign(row, table):
        column = table.columns[position]
        if column.spec is not None:
            cells.setdefault(column.spec.name, []).append(ref)

    return cells


#: The widest gap between two words of one cell, in page widths. A column gap is wider.
WORD_GAP = 0.02


def _continues_the_cell(
    word: DocWord, runs: list[tuple[Column | None, list[DocWord]]], table: Table
) -> bool:
    """A word that no column title lies over, one ordinary space after the last word of a cell,
    is more of that cell - however close it is to the next column's title.

    The end of a long description is nearer to the title of the column on its right than to its
    own, because the title is short and the text is not. Nearest-title would hand the last words
    to the neighbour; the gap says they belong where the words before them do.
    """
    if not runs or word.box is None or any(_coverage(word.box, c) > 0 for c in table.columns):
        return False
    last = runs[-1][1][-1]

    return last.box is not None and word.box.x - (last.box.x + last.box.width) <= WORD_GAP


@dataclass
class _Line:
    """One line of the table as read: what it holds and how it stands to the line above."""

    cells: dict[str, list[Ref]]
    #: Every column's cell on this line, the unasked-for ones too, by the column's position.
    by_column: dict[int, list[Ref]]
    #: Close enough under the line before it to be its wrapped end.
    near: bool
    only_text: bool
    #: Where the line stands: its page, and its top and bottom as if the page were straight.
    page: int = 0
    top: float = 0.0
    bottom: float = 0.0

    @property
    def center(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class _Record:
    """One row of the table: its cells, and the lines of the page it was made from.

    The lines are what a cell is proved against - a cell that is not on one of them, or not under
    its column, was assigned by a mistake and is not shown as a value (`_unproven`).
    """

    cells: dict[str, list[Ref]]
    lines: list[tuple[int, float, float]]


@dataclass(frozen=True)
class _Proof:
    """What an array item is checked against before any of its cells is accepted."""

    table: str
    record: int
    lines: tuple[tuple[int, float, float], ...]
    columns: dict[str, Column]


def _table_rows(spec: FieldSpec, table: Table, st: Any) -> list[_Record]:
    fields = _leaves(spec.item)
    string_fields = {f.name for f in fields if f.type == "string"}
    # A record "carries" a date or a number only if the page has a column for it. A schema that asks
    # for dates the header never titled has no dated records for a line to be the end of.
    typed = any(f.type != "string" and f.name in table.fields for f in fields)
    lines: list[_Line] = []
    last_center: dict[int, float] = {}
    closed = False
    title_words = frozenset(
        w for c in table.columns for w in re.findall(r"[a-z]+", c.title.casefold())
    )

    for page in [p for p in st.doc.page_numbers() if p >= table.page]:
        rows = st.doc.rows(page)
        pitch = st.doc.pitch(page)
        start = table.row + 1 if page == table.page else 0

        if page != table.page:
            # a page that carries the table on has a title or a note before it: find where
            # the header is repeated or the columns begin again, and read from there
            first = next(
                (
                    (index, repeated)
                    for index, row in enumerate(rows[:CONTINUATION_SEARCH_ROWS])
                    if (repeated := _header_of(row, fields, st, sentences=True)) is not None
                    or _reads_as_the_table(row, table, fields, lines, st)
                ),
                None,
            )
            if first is None:
                break  # nothing like the columns near the top: the table is over
            start = first[0] + (1 if first[1] is not None else 0)

        for row in rows[start:]:
            st.tick()
            if _header_of(row, fields, st, sentences=True) is not None:
                continue

            seen = last_center.get(page)
            if seen is not None and row.center - seen > TABLE_GAP_PITCHES * pitch:
                closed = True
            if (
                closed
                or _is_a_total(row, title_words)
                or any(_is_outside_label(seg, st) for seg in row.segments)
            ):
                closed = True
                break

            if _is_a_note(row, table) or _is_a_section(row):
                continue  # words across the table, not a row of it: skipped, and the table goes on

            assigned = _assign(row, table)
            cells = _cells_of(row, table)
            if not cells and not assigned:
                continue
            if not cells:
                # only columns nothing asked about: the count, a stamp. Not a record of the array,
                # but a line the counter has to see - it may be the number of the next record.
                by_column = _by_column(assigned)
                lines.append(_Line({}, by_column, False, True, page, row.top, row.bottom))
                last_center[page] = row.center
                continue

            near = seen is not None and row.center - seen <= WRAP_GAP_PITCHES * pitch
            lines.append(
                _Line(
                    cells,
                    _by_column(assigned),
                    near,
                    set(cells) <= string_fields,
                    page,
                    row.top,
                    row.bottom,
                )
            )
            last_center[page] = row.center

        if closed:
            break

    header_at = st.doc.rows(table.page)[table.row].center
    lines = _without_the_header_tail(lines, table, header_at, st)

    return _records(lines, table, typed, st)


def _gaps(lines: list[_Line], header_at: float | None = None, header_page: int = 0) -> list[float]:
    """How far each line stands below the one before it (the header, for the first)."""
    gaps: list[float] = []
    for index, line in enumerate(lines):
        if index == 0:
            gaps.append(
                line.center - header_at
                if header_at is not None and line.page == header_page
                else float("inf")
            )
        elif lines[index - 1].page == line.page:
            gaps.append(line.center - lines[index - 1].center)
        else:
            gaps.append(float("inf"))  # a new page: no distance to speak of

    return gaps


def _tight_limit(lines: list[_Line], gaps: list[float]) -> float | None:
    """How close a wrapped line stands, in a table that wraps tighter than it separates rows.

    A record is a line of three cells or more; the usual distance between such a line and the one
    above it is what a record costs. If some line with fewer cells stands visibly closer than that,
    the table's own spacing tells wrapped lines from records, and the distance below which a line is
    close is returned. If none does - every line a pitch apart - spacing says nothing: None.
    """
    records = [
        gap for line, gap in zip(lines, gaps, strict=True) if len(line.cells) >= RECORD_MIN_CELLS
    ]
    records = [g for g in records if g != float("inf")]
    if len(records) < TIGHT_MIN_RECORDS:
        return None

    limit = TIGHT_SHARE * statistics.median(records)
    closer = [
        gap
        for line, gap in zip(lines, gaps, strict=True)
        if len(line.cells) < RECORD_MIN_CELLS and gap < limit
    ]

    return limit if closer else None


def _without_the_header_tail(
    lines: list[_Line], table: Table, header_at: float, st: Any
) -> list[_Line]:
    """A header of two lines (`Old Price` over `(IDR)`): the lines directly under it, as close as a
    wrapped line is - closer than a record stands to the line above it - with nothing in them but
    words, are header still.

    What a record costs is measured on the table's own records (lines of three cells or more, the
    first lines left out: they are what is being asked about). A table whose rows are all a pitch
    apart has no line that stands closer, and keeps every one."""
    gaps = _gaps(lines, header_at, table.page)
    records = [
        g
        for line, g in zip(lines[1:], gaps[1:], strict=True)
        if len(line.cells) >= RECORD_MIN_CELLS and g != float("inf")
    ]
    if len(records) < TIGHT_MIN_RECORDS:
        return lines

    limit = TIGHT_SHARE * statistics.median(records)
    kept = 0
    while kept < len(lines) and lines[kept].page == table.page and gaps[kept] < limit:
        texts = [
            st.doc.text_of(ref) or "" for refs in lines[kept].by_column.values() for ref in refs
        ]
        if any(ch.isdigit() for text in texts for ch in text.replace("(", "")):
            break
        kept += 1

    return lines[kept:]


def _by_column(assigned: list[tuple[int, Ref]]) -> dict[int, list[Ref]]:
    out: dict[int, list[Ref]] = {}
    for position, ref in assigned:
        out.setdefault(position, []).append(ref)

    return out


#: What a column that counts the records is headed with. A quantity is not.
_COUNTER_TITLE = re.compile(r"(?:no|nomor|nr|num|number|urut|ke|item|seq|sl|sr|s/n|#|[.\s])+", re.I)
_COUNTER_CELL = re.compile(r"\d{1,3}[.)]?")
COUNTER_MIN_ROWS = 3


@dataclass(frozen=True)
class _Counter:
    position: int
    #: The leftmost field that every numbered record has a cell in - a name - which a wrapped line,
    #: being the end of some other cell, does not have. None if no field is filled in all of them.
    lead: str | None


def _counter_column(lines: list[_Line], table: Table, st: Any) -> _Counter | None:
    """The column that numbers the records 1, 2, 3 ... - if the page has one and it counts.

    Headed `No`, `Nomor`, `No. Urut` (a column of numbers under any other title is a quantity or
    a code and says nothing about records), at least three numbers, whole, each larger than the
    one before. Not each one more: the engine misses a lone digit now and then, and a count with a
    hole in it still counts. What it does not do is go back down.
    """
    for position, column in enumerate(table.columns):
        if not column.title or not _COUNTER_TITLE.fullmatch(column.title.strip()):
            continue

        numbers: list[int] = []
        numbered: list[_Line] = []
        for line in lines:
            refs = line.by_column.get(position)
            if not refs:
                continue
            text = " ".join(st.doc.text_of(r) or "" for r in refs).strip()
            if not _COUNTER_CELL.fullmatch(text):
                numbers = []
                break
            numbers.append(int(text.rstrip(".)")))
            numbered.append(line)

        rising = all(b > a for a, b in zip(numbers, numbers[1:], strict=False))
        if len(numbers) >= COUNTER_MIN_ROWS and rising:
            filled = frozenset.intersection(*(frozenset(line.cells) for line in numbered))
            lead = next(
                (c.spec.name for c in table.columns if c.spec and c.spec.name in filled), None
            )

            return _Counter(position, lead)

    return None


def _records(lines: list[_Line], table: Table, typed: bool, st: Any) -> list[_Record]:
    """The lines as records: a numbered line starts one, an unnumbered text line ends the one above.

    Unless it has what every numbered record has - the engine may have missed its number. Without
    a counter, a line is the wrapped end of the record above by `_continues`.
    """
    counter = _counter_column(lines, table, st)
    gaps = _gaps(lines)
    tight = _tight_limit(lines, gaps)
    records: list[_Record] = []

    for line, gap in zip(lines, gaps, strict=True):
        if not line.cells:
            continue

        if counter is not None:
            numbered = bool(line.by_column.get(counter.position))
            # A numbered record has its key; so does the line a description wraps onto, when it is
            # the description that wraps. A line that only has the key (`(merk bebas)`) is that
            # wrapped line; a record whose number was lost has something besides it.
            has_the_key = counter.lead in line.cells and len(line.cells) >= 2
            continues = bool(records) and line.only_text and not numbered and not has_the_key
        else:
            # In a table that wraps tight, closeness is the evidence: at the distance of a record, a
            # line is a record. Otherwise it is only "near enough", as it always was.
            near = line.near if tight is None else gap <= tight
            continues = (
                bool(records)
                and near
                and line.only_text
                and _continues(line.cells, records[-1].cells, typed, st)
            )

        stand = (line.page, line.top, line.bottom)
        if continues:
            for name, refs in line.cells.items():
                records[-1].cells.setdefault(name, []).extend(refs)
            records[-1].lines.append(stand)
        else:
            records.append(_Record(dict(line.cells), [stand]))

    return records


def _carries_non_text(spec: FieldSpec | None) -> bool:
    """Does a record of this item hold anything but text - a date, a number - anywhere in it?

    Counted through nested objects: a family card whose records are `nama`, `pendidikan` and a
    `lahir` object holding the date has a date in every record all the same.
    """
    if spec is None:
        return False
    if spec.type == "object":
        return any(_carries_non_text(child) for child in spec.children)
    if spec.type == "array":
        return _carries_non_text(spec.item)

    return spec.type != "string"


#: A line with this many cells is a record, whatever stands above it.
RECORD_MIN_CELLS = 3
#: Lines closer than this share of a record's spacing are tight: where some are, closeness counts.
TIGHT_SHARE = 0.8
#: ...and the table needs this many clear records (lines of RECORD_MIN_CELLS) to say what that is.
TIGHT_MIN_RECORDS = 2
#: A wrapped line begins where the text it continues begins, give or take this much of the page.
WRAP_ALIGNMENT = 0.02


def _continues(
    cells: dict[str, list[Ref]], record: dict[str, list[Ref]], typed: bool, st: Any
) -> bool:
    """Is this line of text the wrapped end of the record above it?

    It is when it only has text in columns the record above also has text in, and stands under
    the start of that text. Nothing about the *letters*: a statement is printed in capitals, and a
    sentence in English begins with one. A one-cell line starting in lowercase has always been
    taken for a wrap - there the page itself says the sentence goes on.

    The structural rule needs a table whose records carry something that is not text (a date, a
    number): there, a line of nothing but text is not a record. In a table of text alone every row
    is text alone, and standing under the row above proves nothing.
    """
    if len(cells) >= RECORD_MIN_CELLS:
        return False  # a wrapped line is the end of a cell; it does not bring a code and a unit
    if len(cells) == 1:
        first = next(iter(cells.values()))[0]
        if (st.doc.text_of(first) or " ")[:1].islower():
            return True
    if not typed or not set(cells) < set(record):
        # A wrapped line fills *fewer* columns than the record it ends. A line that fills the
        # same ones is a record of its own, however much like the one above it it looks.
        return False

    for name, refs in cells.items():
        above = record.get(name)
        if not above:
            return False
        here, there = st.doc.box_of(refs[0]), st.doc.box_of(above[0])
        if here is None or there is None or abs(here.x - there.x) > WRAP_ALIGNMENT:
            return False

    return True


#: The words a total row is written with: it begins with one of the first, and says nothing but
#: these. `Total Station Survey` is a job; `Total Tagihan` is a sum.
_TOTAL_FIRST = frozenset({"total", "subtotal", "jumlah", "grand"})
_TOTAL_TAIL = frozenset(
    {"total", "bayar", "tagihan", "akhir", "harga", "amount", "due", "payment", "biaya", "sewa",
     "nilai", "keseluruhan", "semua", "all", "items", "item", "barang", "gross", "net", "neto",
     "bruto", "sum", "balance", "saldo", "sub", "idr", "rp", "usd", "liter", "liters", "litre",
     "litres", "qty", "quantity", "kg", "pcs", "unit", "units", "hours", "jam", "days", "hari",
     "orang", "pax", "km", "meter", "ton"}
)  # fmt: skip


def _is_a_total(row: Row, titles: frozenset[str] = frozenset()) -> bool:
    """Is the row's label a way of writing a sum - `Total`, `Sub Total`, `Grand Total`, `Jumlah`?

    A total ends the table whether or not the schema has a field for it. The caller asked for the
    lines, and the sum under them is not one more. What it says must be nothing but that: a
    description that merely begins with the word is a line - unless what follows the word is the
    title of a column (`Total Tunai`, `Total Liters`): that is the sum of the column.
    """
    for segment in row.segments[:2]:
        written = re.sub(r"sub[\s\-]+total", "subtotal", segment.text.casefold())
        words = re.findall(r"[a-z]+", written)
        if not words or words[0] not in _TOTAL_FIRST:
            continue
        if segment.text.strip().endswith(":") or all(
            w in _TOTAL_TAIL or w in titles for w in words[1:]
        ):
            return True

    return False


#: A figure continues a column if one of its edges is where an edge of a figure of that column was.
ALIGNMENT = 0.025


def _reads_as_the_table(
    row: Row, table: Table, fields: list[FieldSpec], lines: list[_Line], st: Any
) -> bool:
    """Does this row, on a page that has no header of this table, read as a row of it?

    It lines up with the columns; what stands in the columns of numbers and dates *is* a number
    or a date - the header of another table can line up, titles being short words set in columns,
    but `Nilai Perolehan (Rp)` is not an amount; and it stands where that column's figures stood,
    by their left edge or their right (a number aligned to the right keeps its right edge).
    """
    from app.services.ocr.fields.normalize import ValueRejected, is_placeholder, normalize

    if not _lines_up(row, table):
        return False

    by_name = {f.name: f for f in fields}
    for position, ref in _assign(row, table):
        field = by_name.get(
            table.columns[position].spec.name if table.columns[position].spec else ""
        )
        if field is None or field.type == "string":
            continue
        text = st.doc.text_of(ref) or ""
        if is_placeholder(text):
            continue
        try:
            normalize(field, text, st.ctx)
        except ValueRejected:
            return False
        if not _stands_where_it_stood(ref, position, lines, st):
            return False

    return True


def _stands_where_it_stood(ref: Ref, position: int, lines: list[_Line], st: Any) -> bool:
    box = st.doc.box_of(ref)
    seen = [
        b
        for line in lines
        for other in line.by_column.get(position, ())
        if (b := st.doc.box_of(other)) is not None
    ]
    if box is None or not seen:
        return True  # nothing to compare with: the column has had no figure yet

    return any(
        abs(box.x - b.x) <= ALIGNMENT or abs(box.x + box.width - (b.x + b.width)) <= ALIGNMENT
        for b in seen
    )


def _lines_up(row: Row, table: Table) -> bool:
    hits = sum(
        1
        for seg in row.segments
        if seg.box is not None and _column_for(seg.box, table.columns) is not None
    )

    return hits >= 2


def _leaves(item: FieldSpec) -> list[FieldSpec]:
    """The scalar fields of an item - those of its nested objects too, flattened.

    `lahir.tanggal` becomes a field named `lahir_tanggal`: a name no sibling has, so its cell is
    keyed uniquely, and one the title on the page (`Tanggal Lahir`) can be matched to like any
    other. If a flattened name would collide with a field of the item, the nested object is left
    out - as an array inside an item always was.
    """

    def walk(parent: FieldSpec, prefix: str) -> list[FieldSpec]:
        found: list[FieldSpec] = []
        for child in parent.children:
            if child.is_scalar:
                found.append(replace(child, name=prefix + child.name) if prefix else child)
            elif child.type == "object":
                found.extend(walk(child, f"{prefix}{child.name}_"))

        return found

    leaves = walk(item, "")
    names = [leaf.name for leaf in leaves]

    return leaves if len(names) == len(set(names)) else [c for c in item.children if c.is_scalar]


def _repath(spec: FieldSpec, path: str) -> FieldSpec:
    return replace(
        spec,
        path=path,
        children=tuple(_repath(c, f"{path}.{c.name}") for c in spec.children),
    )


def _row_spec(spec: FieldSpec, index: int) -> FieldSpec:
    return _repath(spec.item, f"{spec.path}[{index}]")


def _fill_row(
    engine: Any,
    spec: FieldSpec,
    index: int,
    cells: dict[str, list[Ref]],
    st: Any,
    titled: set[str] | None = None,
    proof: _Proof | None = None,
    absent: str = "empty_cell",
) -> dict[str, Any]:
    """One record: every field of the item resolved from its cell (or its absence).

    `absent` is why a field with no cell has none: a blank cell of a table, or a label a record
    under a heading does not have. It is an argument and not a key among the cells - the cells
    are keyed by field names, and a caller may name a field anything."""
    st.tick()
    return _fill_fields(engine, _row_spec(spec, index), "", cells, st, titled, proof, absent)


def _fill_fields(
    engine: Any,
    parent: FieldSpec,
    prefix: str,
    cells: dict[str, list[Ref]],
    st: Any,
    titled: set[str] | None,
    proof: _Proof | None = None,
    absent: str = "empty_cell",
) -> dict[str, Any]:
    """The fields of one object of a record. A nested object is filled from the same cells, its
    fields keyed under its name (`lahir_tanggal`) as `_leaves` named their columns."""
    from app.services.ocr.fields.normalize import is_placeholder, to_json

    scalars: dict[str, FieldResult] = {}
    nested: dict[str, Any] = {}
    flattened = {name for name in (titled or ())} | set(cells)

    for child in parent.children:
        key = prefix + child.name
        if child.type == "object" and any(
            name.startswith(f"{key}_") for name in (flattened | _wanted(child, key))
        ):
            nested[child.name] = _fill_fields(
                engine, child, f"{key}_", cells, st, titled, proof, absent
            )
            continue
        if not child.is_scalar:
            st.results[child.path] = FieldResult(
                path=child.path, status=NOT_FOUND, reason="unsupported_item_structure"
            )
            nested[child.name] = None
            continue
        if key not in cells:
            reason = absent
            if titled is not None and key not in titled:
                reason = "column_not_found"  # no title for this field: not that its cell is blank
            result = FieldResult(
                path=child.path,
                status=NOT_FOUND,
                reason=reason,
                required=child.required,
            )
        else:
            refs = cells[key]
            text = " ".join(st.doc.text_of(r) or "" for r in refs).strip()
            if is_placeholder(text):
                # A dash in a cell is the form saying "none": not found, and not an error.
                result = FieldResult(
                    path=child.path,
                    status=NOT_FOUND,
                    reason="placeholder",
                    required=child.required,
                )
            elif problem := _unproven(refs, proof.columns.get(key) if proof else None, proof, st):
                # The value is on the page, but not shown to be this record's, in this column's:
                # a person is asked, and a wrong neighbour is not filled in.
                result = FieldResult(
                    path=child.path,
                    status=AMBIGUOUS,
                    reason=problem,
                    page=refs[0].page,
                    source_text=text,
                    refs=list(refs),
                    required=child.required,
                )
            else:
                if proof is not None:
                    st.provenance[child.path] = {
                        "table": proof.table,
                        "record": proof.record,
                        "column": key,
                        "page": refs[0].page,
                        "refs": tuple(refs),
                    }
                cand = Cand(None, refs, text, "cell", TABLE_SCORE, 1.0)
                result = engine.decide(child, [cand], st)
        scalars[child.name] = result
        st.results[child.path] = result

    engine._derive(parent, scalars, st)

    return {
        c.name: nested[c.name]
        if c.name in nested
        else to_json(c, scalars[c.name].value)
        if c.name in scalars
        else None
        for c in parent.children
    }


def _unproven(refs: list[Ref], column: Column | None, proof: _Proof | None, st: Any) -> str | None:
    """Why this cell cannot be shown to belong to its record and its column - or None if it can.

    Every span of the cell has to exist, to stand on one of the lines the record was made from
    (its height straightened as the rows were), and - with a column to go by - to stand where that
    column's title does or within reach of it. A cell that passes was assigned for a reason the page
    still shows; one that does not was assigned by a mistake, and a wrong value is worse than a
    blank one.
    """
    if proof is None:
        return None

    slack = SPAN_SLACK * st.doc.text_height(refs[0].page)
    for ref in refs:
        box = st.doc.box_of(ref)
        if box is None:
            return "cell_evidence_missing"

        level = st.doc.level_of(ref.page, box)
        if not any(
            page == ref.page and top - slack <= level <= bottom + slack
            for page, top, bottom in proof.lines
        ):
            return "cell_outside_its_record"

        if column is not None and _coverage(box, column) <= 0:
            reach = abs((box.x + box.width / 2) - (column.x0 + column.x1) / 2)
            if reach > MAX_CENTRE_DISTANCE:
                return "cell_outside_its_column"

    return None


def _wanted(spec: FieldSpec, prefix: str) -> set[str]:
    """The column names a nested object's fields would have, whether or not the page has them."""
    return {f"{prefix}_{leaf.name}" for leaf in _leaves(spec)}


def _finish(spec: FieldSpec, st: Any, records: list[dict[str, Any]], reason: str | None) -> Any:
    st.results[spec.path] = FieldResult(
        path=spec.path, status=EXTRACTED, reason=reason, required=spec.required, basis="table"
    )

    return records


def _object_array(engine: Any, spec: FieldSpec, st: Any) -> Any:
    if not _leaves(spec.item):
        # Nothing a column could be titled for and nothing a label could name: with no field to
        # find, every row "has all the titles asked for" and any page would be an empty table.
        return _unavailable(spec, st, "unsupported_item_structure")

    found = _find_table(engine, spec, st)
    if found == "several_tables":
        return _unavailable(spec, st, "several_tables", "ambiguous")

    if isinstance(found, Table):
        _settle_columns(found, st)
        rows = _table_rows(spec, found, st)
        if len(rows) > engine.max_array_items:
            return _unavailable(spec, st, "too_many_rows", INVALID)

        titled = found.fields
        columns = {c.spec.name: c for c in found.columns if c.spec is not None}
        table_id = f"{found.page}:{found.row}"
        records = [
            _fill_row(
                engine,
                spec,
                i,
                row.cells,
                st,
                titled,
                _Proof(table_id, i, tuple(row.lines), columns),
            )
            for i, row in enumerate(rows)
        ]

        return _finish(spec, st, records, None if records else "no_rows")

    blocks = _blocks(spec, st)
    if blocks is None:
        return _unavailable(spec, st, "no_table_found")
    if len(blocks) > engine.max_array_items:
        return _unavailable(spec, st, "too_many_rows", INVALID)

    records = [
        _fill_row(engine, spec, i, block, st, absent="not_in_record")
        for i, block in enumerate(blocks)
    ]

    return _finish(spec, st, records, None if records else "no_rows")


# --- records under a heading ------------------------------------------------------------------


def _order(label: Label) -> tuple[int, int, float]:
    seg = label.segment

    return (seg.page, seg.row, seg.box.x if seg.box else 0.0)


def _blocks(spec: FieldSpec, st: Any) -> list[dict[str, list[Ref]]] | None:
    labels = sorted(
        (lb for lb in st.doc.labels(include_bare=True) if lb.segment.box is not None), key=_order
    )
    anchors = [
        lb
        for lb in labels
        if lb.kind != "colon" and any(coverage(p, lb.text) >= 0.99 for p in phrases(spec))
    ]
    if not anchors:
        return None

    fields = [c for c in spec.item.children if c.is_scalar]
    if not fields:
        return None  # records under a heading are made of labels, and no label names an object
    position = labels.index(anchors[0])
    records: list[dict[str, list[Ref]]] = []
    current: dict[str, list[Ref]] = {}
    engine_like = st.matcher

    for label in labels[position + 1 :]:
        st.tick()
        scores = [(engine_like.score(f, label.text).combined, f) for f in fields]
        best, field_spec = max(scores, key=lambda s: s[0])
        if best < ACCEPT:
            if engine_like.names_a_field(label.text):
                break  # one of the document's own fields: the records are over
            continue

        refs = _value_refs(label, st)
        if not refs:
            continue
        if field_spec.name in current:
            records.append(current)
            current = {}
        current[field_spec.name] = refs

    if current:
        records.append(current)

    return records


def _value_refs(label: Label, st: Any) -> list[Ref]:
    if label.kind == "colon":
        return [label.inline]
    right = st.doc.values_right(label)[:1]

    return right or st.doc.values_below(label)[:1]


# --- lists of plain values --------------------------------------------------------------------


def _primitive_array(engine: Any, spec: FieldSpec, st: Any) -> Any:
    cands = engine._candidates(spec, st)
    if not cands:
        return _unavailable(spec, st, "no_matching_label")

    cands.sort(key=lambda c: -c.rank)
    band = [c for c in cands if c.rank >= cands[0].rank - 0.08]
    texts = {" ".join(st.doc.text_of(r) or "" for r in c.refs) for c in band}
    if len(texts) > 1:
        return _unavailable(spec, st, "several_plausible_readings", "ambiguous")

    cand = band[0]
    refs = list(cand.refs)
    first = st.doc.text_of(refs[0]) or ""
    if _BULLET.match(first) or _BOX.match(first) or cand.relation == "below":
        refs += st.doc.continuation_after(
            refs[0], lambda text: engine._is_label_like(st, text), max_lines=engine.max_array_items
        )

    pieces: list[Ref] = []
    for ref in refs:
        text = st.doc.text_of(ref) or ""
        lead = 0
        box = _BOX.match(text)
        if box:
            # A list of boxes is the list of what is ticked; the others are not in it.
            ticked = bool(box.group(1)) or box.group(2) in ("☑", "☒", "✓", "✔")
            if not ticked:
                continue
            lead = box.end()
        bullet = _BULLET.match(text[lead:])
        base = ref.start + lead + (bullet.end() if bullet else 0)
        body = text[lead + (bullet.end() if bullet else 0) :]
        for match in _PIECE.finditer(body):
            piece = match.group()
            lead = len(piece) - len(piece.lstrip())
            stripped = piece.strip()
            if stripped:
                start = base + match.start() + lead
                pieces.append(Ref(ref.page, ref.line, start, start + len(stripped)))

    if len(pieces) > engine.max_array_items:
        return _unavailable(spec, st, "too_many_rows", INVALID)
    if not pieces:
        return _unavailable(spec, st, "no_matching_label")

    from app.services.ocr.fields.normalize import to_json

    values: list[Any] = []
    for index, ref in enumerate(pieces):
        st.tick()
        item = replace(spec.item, path=f"{spec.path}[{index}]")
        text = st.doc.text_of(ref) or ""
        result = engine.decide(item, [Cand(None, [ref], text, "cell", TABLE_SCORE, 1.0)], st)
        st.results[item.path] = result
        if result.status != EXTRACTED:
            return _unavailable(spec, st, f"item_{result.status}", INVALID)
        values.append(to_json(item, result.value))

    return _finish(spec, st, values, None)


__all__ = ["extract_array"]
