"""What a page looks like to the matcher: segments, visual rows, labels - and where evidence is.

The OCR layer gives lines of words with boxes. That is enough to rebuild what a person sees:
a line is cut into *segments* where there is a column gap (not at an ordinary space), segments
that sit at the same height are one visual *row* even when the engine reported them as
separate lines, and a *label* is a short phrase ending in a colon (or followed by a value in
its own column) with the value to its right or under it.

Evidence is a `Ref`: page, line, and a character range of that line's text. It is the only
way a value is allowed to point at the document, and `DocumentModel.text_of` is the one place
that turns it back into text, so a reference to something that is not there reads as `None`.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from app.services.ocr.types import Box, Page

#: A gap wider than this many character widths is a column break, not a space.
COLUMN_GAP_CHARS = 2.5
MAX_LABEL_WORDS = 6
MAX_LABEL_CHARS = 60
#: A bare phrase longer than this is a sentence, not a label other labels must beat.
MAX_BARE_RIVAL_WORDS = 4
#: A line shows the page's tilt if it has this many words across this much of the width;
#: this many such lines are needed; less than SLOPE_NOISE is a straight page; SLOPE_MAX is the
#: steepest believed (a tilt past it is not a page scanned crooked).
SLOPE_MIN_WORDS = 3
SLOPE_MIN_SPAN = 0.25
SLOPE_MIN_LINES = 2
SLOPE_NOISE = 0.004
SLOPE_MAX = 0.1
#: Without lines long enough to show the tilt, it is looked for in where the cells stand: every
#: slope on this grid is tried, and one is believed only if the rows it makes are this much
#: shorter, in all, than the rows of a straight page.
SLOPE_STEP = 0.002
SLOPE_MIN_CELLS = 8
#: ...and not at all on a page with more cells than this: the search is a hundred groupings.
SLOPE_MAX_CELLS = 1500
SLOPE_MIN_SAVING_SHARE = 0.08
_MARKS = "[:：=]"
_SEPARATORS = ":：="
_ROW_OVERLAP = 0.5
#: A value under a label may be this many row pitches away, no more.
BELOW_PITCHES = 2.5
#: A block a bare label heads has at least this many labelled lines under it.
BLOCK_MIN_LINES = 2
#: A grid of labels has at least this many columns, each caption at most this many words.
GRID_MIN_COLUMNS = 3
MAX_CAPTION_WORDS = 4
#: A wrapped line is within this many row pitches, and this many heights of a line of the page's
#: text, of the line it continues.
WRAP_PITCHES = 1.8
WRAP_HEIGHTS = 2.4
_HAS_LETTER = re.compile(r"[^\W\d_]")
#: A dash with a space on each side, the first in a run of text: `Telepon - +62 842-2265-8565`.
_DASH_LABEL = re.compile(r"(?P<left>.+?)\s+[-\u2013\u2014]{1,2}\s+(?P<right>\S.*)", re.S)


@dataclass(frozen=True)
class Ref:
    page: int
    line: int
    start: int
    end: int


@dataclass
class DocWord:
    text: str
    box: Box | None
    confidence: float | None
    start: int
    end: int


@dataclass
class Segment:
    page: int
    line: int
    index: int
    words: list[DocWord]
    start: int
    end: int
    text: str
    box: Box | None
    row: int = -1

    @property
    def ref(self) -> Ref:
        return Ref(self.page, self.line, self.start, self.end)


@dataclass
class DocLine:
    page: int
    index: int
    text: str
    box: Box | None
    words: list[DocWord]
    segments: list[Segment] = field(default_factory=list)
    confidence: float | None = None


@dataclass
class Row:
    page: int
    index: int
    segments: list[Segment]
    top: float
    bottom: float

    @property
    def center(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class Label:
    text: str
    segment: Segment
    #: The value written after the mark in the same segment, or None when there is none.
    inline: Ref | None
    kind: str  # "colon" | "colon_only" | "bare"


class DocumentModel:
    def __init__(self, lines: list[DocLine], methods: dict[int, str]) -> None:
        self.lines = lines
        self._methods = methods
        self._by_page: dict[int, list[DocLine]] = {}
        for line in lines:
            self._by_page.setdefault(line.page, []).append(line)
        self._rows: dict[int, list[Row]] = {}
        self._pitch: dict[int, float] = {}
        self._slopes: dict[int, float] = {}

    # -- construction --------------------------------------------------------------------------

    @staticmethod
    def from_pages(pages: list[Page]) -> DocumentModel:
        lines: list[DocLine] = []
        for page in pages:
            for line in page.lines:
                words, cursor = [], 0
                for word in line.words:
                    words.append(
                        DocWord(
                            word.text, word.box, word.confidence, cursor, cursor + len(word.text)
                        )
                    )
                    cursor += len(word.text) + 1
                doc_line = DocLine(
                    page=page.page,
                    index=line.index,
                    text=" ".join(w.text for w in words) if words else line.text,
                    box=line.box,
                    words=words,
                    confidence=line.confidence,
                )
                doc_line.segments = _segments(doc_line)
                lines.append(doc_line)

        return DocumentModel(lines, {page.page: page.method for page in pages})

    @staticmethod
    def from_extraction(extraction) -> DocumentModel:  # noqa: ANN001
        return DocumentModel.from_pages(extraction.pages)

    # -- the page ------------------------------------------------------------------------------

    def character_count(self) -> int:
        return sum(len(line.text) for line in self.lines)

    def page_numbers(self) -> list[int]:
        return sorted(self._by_page)

    def method(self, page: int) -> str:
        return self._methods.get(page, "ocr")

    def line(self, page: int, index: int) -> DocLine | None:
        for candidate in self._by_page.get(page, ()):
            if candidate.index == index:
                return candidate

        return None

    def rows(self, page: int) -> list[Row]:
        if page not in self._rows:
            self._rows[page] = self._build_rows(page)

        return self._rows[page]

    def pitch(self, page: int) -> float:
        self.rows(page)

        return self._pitch.get(page, 0.03)

    def level_of(self, page: int, box: Box) -> float:
        """Where the middle of `box` stands, the page taken as straight: what rows are made of."""
        return box.y + box.height / 2 - self.slope(page) * (box.x + box.width / 2 - 0.5)

    def text_height(self, page: int) -> float:
        """The height of a line of this page's text: the median over its rows. One row's own height
        is no measure - a line of lower-case words with no ascender in it is a third shorter than
        the line above it, and the same size."""
        rows = self.rows(page)
        heights = [r.bottom - r.top for r in rows]

        return statistics.median(heights) if heights else 0.02

    def slope(self, page: int) -> float:
        """How far the page's text rises or falls per unit of page width, from its lines.

        A scan fed in crooked puts the right end of every line lower than the left. The median
        over the lines that run far enough to show it is the page's tilt; one odd line (a stamp,
        a skewed insert) does not decide it, and a page that is straight, within what fonts
        and boxes account for, is exactly zero - so a straight page is not touched at all.
        """
        if page not in self._slopes:
            found: list[float] = []
            for line in self._by_page.get(page, ()):
                points = [
                    (w.box.x + w.box.width / 2, w.box.y + w.box.height / 2)
                    for w in line.words
                    if w.box is not None
                ]
                if len(points) < SLOPE_MIN_WORDS:
                    continue
                xs, ys = [p[0] for p in points], [p[1] for p in points]
                span = max(xs) - min(xs)
                if span < SLOPE_MIN_SPAN:
                    continue
                mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
                variance = sum((x - mean_x) ** 2 for x in xs)
                covariance = sum((x - mean_x) * (y - mean_y) for x, y in points)
                found.append(covariance / variance)

            if len(found) >= SLOPE_MIN_LINES:
                median = statistics.median(found)
                self._slopes[page] = (
                    0.0 if abs(median) < SLOPE_NOISE else max(-SLOPE_MAX, min(SLOPE_MAX, median))
                )
            else:
                # A table's cells are reported one line each: no line is long enough to show the
                # tilt. The cells themselves still say it, by how few rows they fall into.
                self._slopes[page] = _fit_slope(
                    [s for line in self._by_page.get(page, ()) for s in line.segments if s.box]
                )

        return self._slopes[page]

    def _build_rows(self, page: int) -> list[Row]:
        segments = [
            s for line in self._by_page.get(page, ()) for s in line.segments if s.box is not None
        ]
        rows = _group_rows(segments, self.slope(page), page)

        for row in rows:
            row.segments.sort(key=lambda s: s.box.x)
            for segment in row.segments:
                segment.row = row.index

        gaps = [b.center - a.center for a, b in zip(rows, rows[1:], strict=False)]
        if gaps:
            self._pitch[page] = statistics.median(gaps)

        return rows

    # -- evidence ------------------------------------------------------------------------------

    def text_of(self, ref: Ref) -> str | None:
        line = self.line(ref.page, ref.line)
        if line is None or not 0 <= ref.start < ref.end <= len(line.text):
            return None

        return line.text[ref.start : ref.end]

    def box_of(self, ref: Ref) -> Box | None:
        line = self.line(ref.page, ref.line)
        if line is None or self.text_of(ref) is None:
            return None

        merged: Box | None = None
        for word in line.words:
            if word.box is not None and word.start < ref.end and word.end > ref.start:
                merged = word.box if merged is None else merged.union(word.box)

        return merged

    def confidence_of(self, ref: Ref) -> float | None:
        """The engine's mean word figure over the words the span touches; None for native text."""
        line = self.line(ref.page, ref.line)
        if line is None:
            return None
        figures = [
            w.confidence
            for w in line.words
            if w.confidence is not None and w.start < ref.end and w.end > ref.start
        ]

        return round(sum(figures) / len(figures), 4) if figures else None

    # -- labels --------------------------------------------------------------------------------

    def labels(self, *, include_bare: bool = False) -> list[Label]:
        found: list[Label] = []
        for line in self.lines:
            for segment in line.segments:
                label = _label_of(segment)
                if label is not None:
                    found.append(label)
                elif include_bare and _plausible_label(_clean_label(segment.text)):
                    found.append(Label(_clean_label(segment.text), segment, None, "bare"))

        return found

    def dash_labels(self, names_a_field) -> list[Label]:  # noqa: ANN001
        """`Rute - Batam - Tanjung Pinang`: a label and its value in one run of text, set apart by a
        dash that has a space on each side - at the first such dash, and only if what stands before
        it names a field that was asked for (`names_a_field(text)`).

        A dash does not make a label of anything: `Batam - Tanjung Pinang` is a route, and it stays
        a value. These labels exist only for a word the schema is looking for, and the value is
        whatever follows the dash, dashes of its own included."""
        found: list[Label] = []
        for line in self.lines:
            for segment in line.segments:
                match = _DASH_LABEL.match(segment.text)
                if match is None:
                    continue
                left = _clean_label(match["left"])
                if (
                    not _plausible_label(left)
                    or any(ch.isdigit() for ch in left)
                    or not names_a_field(left)
                ):
                    continue
                start = segment.start + match.start("right")
                inline = Ref(segment.page, segment.line, start, segment.end)
                found.append(Label(left, segment, inline, "colon"))

        return found

    def stands_as_label(self, label: Label) -> bool:
        """Does this label really label something - a thing that a sentence or a value is not?

        An explicit `Label:` does. A bare phrase does if it is short, has no digits, starts its
        row (a value has its label to its left) and has a value beside it or under it.
        """
        if label.kind != "bare":
            return True

        segment = label.segment
        if len(label.text.split()) > MAX_BARE_RIVAL_WORDS or any(c.isdigit() for c in label.text):
            return False
        rows = self.rows(segment.page)
        if segment.row < 0 or rows[segment.row].segments[0] is not segment:
            return False

        return bool(self.values_right(label) or self.values_below(label))

    def labels_in(self, segment: Segment) -> Label | None:
        """The colon label this segment is, if it is one."""
        return _label_of(segment)

    def segment_at(self, ref: Ref) -> Segment | None:
        line = self.line(ref.page, ref.line)
        if line is None:
            return None
        for segment in line.segments:
            if segment.start <= ref.start < segment.end:
                return segment

        return None

    def min_confidence_of(self, ref: Ref) -> float | None:
        line = self.line(ref.page, ref.line)
        if line is None:
            return None
        figures = [
            w.confidence
            for w in line.words
            if w.confidence is not None and w.start < ref.end and w.end > ref.start
        ]

        return min(figures) if figures else None

    def continuation_after(self, ref: Ref, is_label, max_lines: int = 3) -> list[Ref]:  # noqa: ANN001
        """Lines that wrap a value: directly below it, starting in its column, with nothing to
        their left (a row with a label at the left is the next field, not a wrapped line)."""
        segment, box = self.segment_at(ref), self.box_of(ref)
        if segment is None or segment.row < 0 or box is None:
            return []

        rows, pitch = self.rows(segment.page), self.pitch(segment.page)
        out: list[Ref] = []
        current, last = segment.row, rows[segment.row].center
        for _ in range(max_lines):
            if current + 1 >= len(rows):
                break
            row = rows[current + 1]
            first = row.segments[0]
            # Close enough to be the same text: by the page's own spacing, and by the height of
            # the line it would wrap from - a block set a paragraph further down is not a wrap
            # on a page whose spacing between blocks is what the median says a line is.
            reach = min(WRAP_PITCHES * pitch, WRAP_HEIGHTS * self.text_height(segment.page))
            if row.center - last > reach or abs(first.box.x - box.x) > 0.03:
                break
            if _label_of(first) is not None or is_label(first.text):
                break
            out.append(first.ref)
            current, last = current + 1, row.center

        return out

    def headings_above(self, label: Label, max_rows: int = 15) -> list[str]:
        """Short phrases above the label, in its column, nearest first - candidate section titles.

        Nothing here decides that one *is* a heading: the caller keeps only those that name a
        section the schema asked about, which is what separates `SUPPLIER` from a stray word.
        """
        segment = label.segment
        rows = self.rows(segment.page)
        if segment.row < 0 or segment.box is None:
            return []

        x0, x1 = segment.box.x, segment.box.x + segment.box.width
        found: list[str] = []
        for index in range(segment.row - 1, max(-1, segment.row - 1 - max_rows), -1):
            for other in rows[index].segments:
                o0, o1 = other.box.x, other.box.x + other.box.width
                in_column = min(x1, o1) - max(x0, o0) > 0 or abs(o0 - x0) <= 0.06
                if in_column and _plausible_label(other.text):
                    found.append(other.text.strip(" :：="))

        return found

    def values_right(self, label: Label) -> list[Ref]:
        """The segments to the right of the label in its row, up to the next label.

        None for a label that captions a grid or heads a block: what is to its right is another
        caption, and the value is under it, if there is one."""
        segment = label.segment
        if segment.row < 0:
            self.rows(segment.page)
        row = self.rows(segment.page)[segment.row] if segment.row >= 0 else None
        if row is None:
            return []
        if label.kind == "bare" and (self._captions_a_grid(row) or self._heads_a_block(label)):
            return []

        out: list[Ref] = []
        for other in row.segments:
            if other.box.x <= segment.box.x or other is segment:
                continue
            if _label_of(other) is not None:
                break  # the next label starts its own value
            if (value := _value_ref(other)) is not None:  # a lone `:` is not one
                out.append(value)

        return out

    def _under(self, segment: Segment) -> list[Segment]:
        """The segments of the next row that stand under this one (and are near enough to be)."""
        rows = self.rows(segment.page)
        if segment.row < 0 or segment.row + 1 >= len(rows):
            return []

        here, below = rows[segment.row], rows[segment.row + 1]
        if below.center - here.center > BELOW_PITCHES * self.pitch(segment.page):
            return []

        x0, x1 = segment.box.x, segment.box.x + segment.box.width

        return [
            other
            for other in below.segments
            if min(x1, other.box.x + other.box.width) - max(x0, other.box.x)
            >= 0.3 * min(x1 - x0, other.box.width)
            or abs(other.box.x - x0) <= 0.03
        ]

    def _captions_a_grid(self, row: Row) -> bool:
        """A row of capitals - three or more short phrases without a digit - with a segment of the
        next row under each: `SEAT  BOARDING TIME  SEQ` over `6E  09:50  005`. Between two of its
        words is a column, and what is right of one is the next caption and not its value."""
        if len(row.segments) < GRID_MIN_COLUMNS:
            return False
        if not all(_is_caption(s.text) for s in row.segments):
            return False

        under = [self._under(s) for s in row.segments]

        return all(under) and len({id(o) for group in under for o in group}) >= len(row.segments)

    def _heads_a_block(self, label: Label) -> bool:
        """A bare label with a block of labelled lines under it (`Signature:`, `Name:`, `Title:`)
        is the title of that block, and the word beside it belongs to another block.

        Two things must hold, or this is only a label with a form under it: whatever stands beside
        the label does not begin with a separator (`: Gedung Utama` is its value), and at least two
        labelled lines follow it one after the other in its column."""
        segment = label.segment
        rows = self.rows(segment.page)
        if segment.row < 0:
            return False
        if any(
            other is not segment
            and other.box.x > segment.box.x
            and other.text.lstrip()[:1] in _SEPARATORS
            for other in rows[segment.row].segments
        ):
            return False

        count, current = 0, segment
        while any(_label_of(other) is not None for other in self._under(current)):
            count += 1
            below = rows[current.row + 1]
            current = next(o for o in self._under(current) if _label_of(o) is not None)
            if current.row != below.index:
                break

        return count >= BLOCK_MIN_LINES

    def values_below(self, label: Label) -> list[Ref]:
        """Segments in the next row that sit under the label."""
        segment = label.segment
        rows = self.rows(segment.page)
        if segment.row < 0 or segment.row + 1 >= len(rows):
            return []

        here, below = rows[segment.row], rows[segment.row + 1]
        if below.center - here.center > BELOW_PITCHES * self.pitch(segment.page):
            return []

        x0, x1 = segment.box.x, segment.box.x + segment.box.width
        out: list[Ref] = []
        for other in below.segments:
            o0, o1 = other.box.x, other.box.x + other.box.width
            overlap = min(x1, o1) - max(x0, o0)
            narrower = min(x1 - x0, o1 - o0)
            if (overlap >= 0.3 * narrower or abs(o0 - x0) <= 0.03) and (
                value := _value_ref(other)
            ) is not None:
                out.append(value)

        return out


# --- rows ------------------------------------------------------------------------------------


def _group_rows(segments: list[Segment], tilt: float, page: int) -> list[Row]:
    """Segments at one height are one row, the page taken as if it were straight."""

    def level(segment: Segment) -> tuple[float, float]:
        lift = tilt * (segment.box.x + segment.box.width / 2 - 0.5)

        return segment.box.y - lift, segment.box.y + segment.box.height - lift

    ordered = sorted(segments, key=lambda s: (sum(level(s)) / 2, s.box.x))
    rows: list[Row] = []
    for segment in ordered:
        top, bottom = level(segment)
        if rows:
            row = rows[-1]
            overlap = min(bottom, row.bottom) - max(top, row.top)
            if overlap >= _ROW_OVERLAP * min(bottom - top, row.bottom - row.top):
                row.segments.append(segment)
                row.top, row.bottom = min(row.top, top), max(row.bottom, bottom)
                continue
        rows.append(Row(page, len(rows), [segment], top, bottom))

    return rows


def _fit_slope(segments: list[Segment]) -> float:
    """The tilt under which the cells of a page stand tightest in their rows; 0.0 if none is proved.

    On the right slope the cells of one printed row line up, so the rows are as short as a line of
    text is. Any other slope either splits a row (more rows, each as tall as a line) or leaves its
    cells staggered (a taller row): the *total height of the rows* is least at the tilt the page
    was scanned with, and - unlike the count of rows, which is the same over a whole range of
    slopes - it has one least value. A tilt is only believed for what it saves: a page with few
    cells, or a straight one, saves next to nothing and is left exactly as it is.
    """
    if not SLOPE_MIN_CELLS <= len(segments) <= SLOPE_MAX_CELLS:
        return 0.0

    steps = round(SLOPE_MAX / SLOPE_STEP)

    def height(step: int) -> float:
        rows = _group_rows(segments, step * SLOPE_STEP, 0)

        return round(sum(r.bottom - r.top for r in rows), 6)

    straight = height(0)
    best, least = 0, straight
    for step in sorted(range(-steps, steps + 1), key=abs):
        total = height(step)
        if total < least:
            best, least = step, total

    if straight - least < SLOPE_MIN_SAVING_SHARE * straight:
        return 0.0

    return best * SLOPE_STEP


# --- building blocks -------------------------------------------------------------------------


def _segments(line: DocLine) -> list[Segment]:
    words = line.words
    if not words:
        return []

    boxed = [w for w in words if w.box is not None and w.text]
    if len(boxed) != len(words):
        return [_segment(line, 0, words)]

    widths = [w.box.width / len(w.text) for w in words if len(w.text) > 0]
    char_width = statistics.median(widths) if widths else 0.01
    limit = COLUMN_GAP_CHARS * char_width

    groups: list[list[DocWord]] = [[words[0]]]
    for previous, current in zip(words, words[1:], strict=False):
        gap = current.box.x - (previous.box.x + previous.box.width)
        if gap > limit:
            groups.append([current])
        else:
            groups[-1].append(current)

    return [_segment(line, position, group) for position, group in enumerate(groups)]


def _segment(line: DocLine, position: int, words: list[DocWord]) -> Segment:
    box: Box | None = None
    for word in words:
        if word.box is not None:
            box = word.box if box is None else box.union(word.box)

    return Segment(
        page=line.page,
        line=line.index,
        index=position,
        words=words,
        start=words[0].start,
        end=words[-1].end,
        text=line.text[words[0].start : words[-1].end],
        box=box,
    )


#: What stands between a label and its value, at the start of the value's text: dot leaders, then
#: marks (`:` `：` `=`, any number, then perhaps a dash - `:-`), or a dash set apart by a space.
#: A dash glued to what follows is the value's own (`-5`), and so is anything else: `+62`, `(021)`,
#: `#A-12`, and a `:` inside the value (`08:30`) - only the *leading* run is the separator.
_LEADING_SEPARATOR = re.compile(
    r"""\s*
        (?:[.\u00b7\u2026]{3,}\s*)?
        (?:[:\uff1a=]+(?:\s*[-\u2013\u2014]+(?=\s|$))?
          |[-\u2013\u2014]{1,2}(?=\s))?
        \s*""",
    re.VERBOSE,
)
#: Dot leaders after a label: `Nama ..........`. Three or more, so `No.` and `Jl.` keep their stop.
_TRAILING_LEADERS = re.compile(r"\s*[.\u00b7\u2026]{3,}\s*$")


def _value_offset(text: str) -> int:
    """Where the value starts in `text`: after the separator that came with it, if one did."""
    return _LEADING_SEPARATOR.match(text).end()


def _clean_label(text: str) -> str:
    return _TRAILING_LEADERS.sub("", text.strip()).strip()


def _value_ref(segment: Segment) -> Ref | None:
    """The segment as a value: from after its leading separator. None if nothing is left."""
    offset = _value_offset(segment.text)
    if not segment.text[offset:].strip():
        return None

    return Ref(segment.page, segment.line, segment.start + offset, segment.end)


def _is_caption(text: str) -> bool:
    """Capitals, a few words, no digit: the caption of a column in a grid of labels."""
    words = text.split()

    return (
        0 < len(words) <= MAX_CAPTION_WORDS
        and text == text.upper()
        and bool(_HAS_LETTER.search(text))
        and not any(c.isdigit() for c in text)
    )


def _plausible_label(text: str) -> bool:
    text = text.strip()
    words = text.split()

    return (
        0 < len(words) <= MAX_LABEL_WORDS
        and len(text) <= MAX_LABEL_CHARS
        and bool(_HAS_LETTER.search(text))
    )


def _label_of(segment: Segment) -> Label | None:
    """`Label: value`, `Label :` - or None. A colon between two digits is a time, not a mark."""
    text = segment.text
    for found in re.finditer(_MARKS, text):
        at = found.start()
        if 0 < at < len(text) - 1 and text[at - 1].isdigit() and text[at + 1].isdigit():
            continue

        left = _clean_label(text[:at])
        if not _plausible_label(left):
            return None

        rest = text[at + 1 :]
        skip = _value_offset(rest)  # `Nama :- Wahyu`, `Nama := Wahyu`: more of the separator
        value = rest[skip:].strip()
        if not value:
            return Label(left, segment, None, "colon_only")

        offset = at + 1 + skip
        inline = Ref(
            segment.page,
            segment.line,
            segment.start + offset,
            segment.start + at + 1 + len(rest.rstrip()),
        )

        return Label(left, segment, inline, "colon")

    return None
