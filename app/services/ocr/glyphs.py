"""What the picture of a character says about which character it is.

The engine reads `O` for a zero and `l` for a capital `I` because, in a code with no word around it,
nothing but the shapes can tell them apart - and a language model has only the word. No rule about
shapes holds in every font, though: a zero is as narrow as the digits beside it in Arial and as wide
as a letter in Hoefler Text; a one has a flag in Arial and none in Gill Sans. Measured over twenty
fonts, every fixed threshold was wrong in some of them.

The document itself is the one place certain to use the font of the code. The same page holds plain
examples of each look-alike - a zero inside `2026`, a letter O inside `NOMOR`, a one in
`1.250.000`, a capital I in `INVOICE`, an `l` in `total` - and a mark is told apart by which of
those it resembles. Where the examples of two characters are drawn alike (an Arial `I` and `l`), the
picture cannot tell them apart and says so: the answer is then a set of two, never a guess.

Only this is claimed, and each part is measured (`scripts/verify_glyphs.py`):

- a zero with a slash or a dot inside it is a zero in any font (no letter has one);
- otherwise, whether the mark resembles the page's zeros or its letters O, its ones or its letters'
  strokes, when its shape is much nearer one kind than the other and the examples themselves are
  far enough apart. An `I` and an `l` are one kind: they are not told apart.

The measuring needs a picture of one word and the characters the engine read from it, and it
declines (returns `None`) unless every character is a single mark whose count and size fit.
OpenCV is imported inside the functions, like the other heavy libraries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONFUSABLE = frozenset("0Oo" + "Il1|")
#: Characters that print as exactly one connected mark. `i` and `j` (a dot), `:` `;` `!` `?` `=`
#: and accented letters print as two or more, so a word holding one is not measured.
ONE_MARK = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghklmnopqrstuvwxyz0123456789-/_#.,+()|")

#: Look-alikes are compared as classes. A capital `I` and a lowercase `l` are one class, a bare
#: stroke: they differ by a pixel or two in some fonts and not at all in Arial, and blur erases
#: it, so telling them apart is not claimed - only that the mark is a letter's stroke, not a one.
_MEMBERS = {"0": "0", "O": "O", "1": "1", "L": "Il"}

#: Ink inside a round mark is a zero's slash or dot only if it is that big; a speck on a scan is
#: not, and must not turn a letter O into a zero.
INNER_INK_MIN_HEIGHT = 0.12
INNER_INK_MIN_AREA = 0.03

#: Marks that are not the shape of the character they are paired with: a capital or a digit
#: shorter than this share of its neighbours, or wider than this share of its own height, is a
#: fragment or two glyphs fused. Equal counts can be a coincidence of one split and one fusion.
PLAUSIBLE_HEIGHT_AT_LEAST = 0.7
PLAUSIBLE_WIDTH_AT_MOST = 1.4
#: Below this many pixels of height a mark is too small to measure; the picture is enlarged.
MIN_MARK_HEIGHT = 24

#: Examples of a kind that must be on the page before it is compared with: one is an accident.
MIN_EXAMPLES = 3
#: Examples are only compared if they are about as tall as the mark (a heading is another size).
SAME_SIZE = 0.2
#: Two kinds whose typical shapes are closer than this (in the units of `_shape`) are drawn alike.
MIN_SEPARATION = 0.08
#: A mark is taken for a kind only within this share of the distance to the other kind ...
NEAR_SHARE = 0.35
#: ... and the examples of one kind must not spread over more than this share of that distance.
MAX_SPREAD_SHARE = 0.5


@dataclass(frozen=True)
class Evidence:
    """What the picture allows for one character the engine read."""

    index: int
    char: str
    #: The characters the shape is consistent with; None when the shape settles nothing.
    allows: frozenset[str] | None
    why: str


@dataclass(frozen=True)
class Doubt:
    index: int
    char: str
    allows: frozenset[str]


@dataclass(frozen=True)
class Resolution:
    text: str
    #: (index, read, corrected-to) for every character the picture contradicted.
    replaced: tuple[tuple[int, str, str], ...]
    #: Look-alikes the picture could not settle.
    doubts: tuple[Doubt, ...]


@dataclass
class _Mark:
    x: int
    y: int
    w: int
    h: int
    area: int = 0
    holes: int = 0
    inner_ink: bool = False
    #: How far the top of a stroke reaches to one side more than the other, over its height.
    asymmetry: float = 0.0

    @property
    def round(self) -> bool:
        return self.holes >= 1 and self.w / self.h >= 0.4

    @property
    def stroke(self) -> bool:
        return self.holes == 0 and self.w / self.h <= 0.6


class Calibration:
    """The look-alikes of one page, as that page prints them.

    Fed with words whose reading can be trusted - digits only, capitals only, lowercase only, at
    high confidence - it keeps the shape of each zero, one, letter O, capital I and `l` it finds,
    with its height. `identify` then compares a mark with those.
    """

    def __init__(self) -> None:
        self._examples: dict[str, list[tuple[int, np.ndarray]]] = {}

    def add(self, gray: np.ndarray, text: str) -> int:
        """Keep the look-alikes of `text` as printed in `gray`; returns how many were kept."""
        kinds = _trusted_kinds(text)
        if kinds is None:
            return 0

        measured = _marks(gray)
        if measured is None or len(measured[0]) != len(text) or not _plausible(text, measured[0]):
            return 0

        marks, ink = measured
        kept = 0
        for ch, mark in zip(text, marks, strict=True):
            if ch in kinds and ((ch in "0O" and mark.round) or (ch in "1Il" and mark.stroke)):
                if mark.inner_ink or mark.holes >= 2:
                    continue  # a marked zero is recognised by its mark, not compared
                self._examples.setdefault(ch, []).append((mark.h, _shape(mark, ink)))
                kept += 1

        return kept

    def identify(self, mark: _Mark, ink: np.ndarray, classes: str) -> frozenset[str] | None:
        """Which of the two `classes` the mark is drawn like, or None when the page cannot say.

        A class is the characters it stands for - `L` is a capital I and a small l - and every one
        of them must be on the page: a class whose member is missing might be drawn anywhere that
        member is drawn, and a mark of that shape would be taken for the other class.
        """
        centres: dict[str, list[np.ndarray]] = {}
        spreads: list[float] = []
        for kind in classes:
            centres[kind] = []
            for member in _MEMBERS[kind]:
                near = np.array(
                    [
                        s
                        for h, s in self._examples.get(member, [])
                        if abs(h - mark.h) <= SAME_SIZE * mark.h
                    ]
                )
                if len(near) < MIN_EXAMPLES:
                    return None
                centre = np.median(near, axis=0)
                centres[kind].append(centre)
                spreads.append(float(np.max(np.linalg.norm(near - centre, axis=1))))

        first, second = classes
        apart = min(float(np.linalg.norm(a - b)) for a in centres[first] for b in centres[second])
        if apart < MIN_SEPARATION or max(spreads) > MAX_SPREAD_SHARE * apart:
            return None  # drawn alike, or one kind's examples reach the other's: nothing is shown

        shape = _shape(mark, ink)
        near_enough = [
            kind
            for kind in classes
            if min(float(np.linalg.norm(shape - c)) for c in centres[kind]) <= NEAR_SHARE * apart
        ]

        return frozenset("".join(_MEMBERS[kind] for kind in near_enough)) or None


def inspect(
    gray: np.ndarray, text: str, *, calibration: Calibration | None = None
) -> list[Evidence] | None:
    """One `Evidence` per look-alike character of `text`, or None when the picture cannot say.

    `gray` holds the one word, dark on light or light on dark. None means: nothing to ask (no
    look-alike), a character that is not one mark, or marks that do not match the characters one
    to one - in all of which the alignment of shapes to letters is unknown, and a guess at it is
    worse than no answer.
    """
    if not any(ch in CONFUSABLE for ch in text) or not all(ch in ONE_MARK for ch in text):
        return None

    measured = _marks(gray)
    if measured is None or len(measured[0]) != len(text):
        return None

    marks, ink = measured
    if not _plausible(text, marks):
        return None

    found = []
    for index, (ch, mark) in enumerate(zip(text, marks, strict=True)):
        if ch not in CONFUSABLE:
            continue
        if mark.round:
            allows, why = _round(mark, ink, calibration)
        elif mark.stroke:
            allows, why = _stroke(mark, ink, calibration)
        else:
            allows, why = None, "neither_round_nor_a_stroke"
        found.append(Evidence(index, ch, allows, why))

    return found


def resolve(text: str, evidence: list[Evidence] | None) -> Resolution:
    """Apply the evidence: correct what the picture contradicts, and name what it leaves open.

    A reading the picture contradicts is replaced only when the picture allows exactly one
    character. Two or more - a bare stroke is `I` or `l` - and the reading stays as it was, as a
    doubt for a person, with the choices. A reading the picture merely does not contradict is
    left alone: that is "not ruled out", and no more is claimed.
    """
    chars = list(text)
    replaced: list[tuple[int, str, str]] = []
    doubts: list[Doubt] = []

    for item in evidence or []:
        if item.allows is None:
            continue
        if len(item.allows) == 1:
            (only,) = item.allows
            if only != item.char:
                chars[item.index] = only
                replaced.append((item.index, item.char, only))
        elif item.char not in item.allows:
            doubts.append(Doubt(item.index, item.char, item.allows))

    return Resolution("".join(chars), tuple(replaced), tuple(doubts))


def _trusted_kinds(text: str) -> str | None:
    """The look-alikes a word can vouch for, judged by what the rest of it is.

    A number - digits with the separators numbers carry - has no letters in it to be mistaken for
    its zeros and ones. An ordinary word of letters has no digits to be mistaken for its capital O
    and I or its `l`. A word that mixes the two is exactly where the mistakes are, and a very short
    one cannot vouch for itself.
    """
    digits = sum(ch.isdigit() for ch in text)
    if (
        digits >= 4
        and text[0].isdigit()
        and text[-1].isdigit()
        and all(ch.isdigit() or ch in ".,/:-" for ch in text)
    ):
        return "01"
    if text.isalpha() and (len(text) >= 4 or (len(text) >= 3 and text.isupper())):
        return "OIl"

    return None


def _round(
    mark: _Mark, ink: np.ndarray, calibration: Calibration | None
) -> tuple[frozenset[str] | None, str]:
    if mark.inner_ink or mark.holes >= 2:
        return frozenset("0"), "marked_zero"  # a slash or a dot inside: no letter has one
    found = calibration.identify(mark, ink, "0O") if calibration else None

    return (found, "like_the_page_examples") if found else (None, "not_shown_by_the_page")


def _stroke(
    mark: _Mark, ink: np.ndarray, calibration: Calibration | None
) -> tuple[frozenset[str] | None, str]:
    # No fixed rule about a flag: it is on a one in Arial and on an italic capital I in Arial, and
    # not on the one in Gill Sans. Only the page's own ones and letters can say.
    found = calibration.identify(mark, ink, "1L") if calibration else None

    return (found, "like_the_page_examples") if found else (None, "not_shown_by_the_page")


def _shape(mark: _Mark, ink: np.ndarray) -> np.ndarray:
    """The mark's proportions, in units of its own height: what is comparable across sizes."""
    if mark.round:
        return np.array([mark.w / mark.h])
    _measure_stroke(ink, mark)

    return np.array([mark.asymmetry, mark.w / mark.h])


def _measure_stroke(ink: np.ndarray, mark: _Mark) -> None:
    glyph = ink[mark.y : mark.y + mark.h, mark.x : mark.x + mark.w] > 0
    middle = glyph[mark.h // 3 : 2 * mark.h // 3]
    columns = np.where(middle.any(axis=0))[0]
    centre = (columns.min() + columns.max()) / 2 if len(columns) else mark.w / 2
    top = np.where(glyph[: max(2, mark.h // 8)].any(axis=0))[0]
    mark.asymmetry = abs((centre - top.min()) - (top.max() - centre)) / mark.h if len(top) else 0.0


def _plausible(text: str, marks: list[_Mark]) -> bool:
    """Does each mark look like the capital or digit it is paired with, in size?"""
    tall = [m for ch, m in zip(text, marks, strict=True) if ch.isupper() or ch.isdigit()]
    typical = _median([m.h for m in tall])
    if not typical:
        return True

    return all(
        m.h >= PLAUSIBLE_HEIGHT_AT_LEAST * typical and m.w <= PLAUSIBLE_WIDTH_AT_MOST * m.h
        for m in tall
    )


def _marks(gray: np.ndarray) -> tuple[list[_Mark], np.ndarray] | None:
    import cv2

    if gray.ndim != 2 or gray.size == 0:
        return None

    ink = _ink(gray)
    first = _components(ink)
    if first:
        tallest = max(h for _, _, _, h, _ in first)
        if 0 < tallest < MIN_MARK_HEIGHT:
            scale = MIN_MARK_HEIGHT * 1.5 / tallest
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            ink = _ink(gray)

    pieces = _components(ink)
    if not pieces:
        return None

    marks = [_Mark(x, y, w, h, area) for x, y, w, h, area in pieces]
    marks = _merge_contained(marks)
    marks.sort(key=lambda m: m.x)
    for mark in marks:
        mark.holes = _holes(ink, mark)

    return marks, ink


def _ink(gray: np.ndarray) -> np.ndarray:
    import cv2

    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ink.mean() > 127:  # light text on a dark ground: the ink is the minority
        ink = 255 - ink

    return ink


def _components(ink: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    import cv2

    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    return [tuple(int(v) for v in stats[i][:5]) for i in range(1, count) if stats[i][4] >= 6]


def _merge_contained(marks: list[_Mark]) -> list[_Mark]:
    """A mark inside another's frame is its slash or dot - if it is big enough to be one.

    A smaller one is a speck on the paper, and is dropped: it must not turn a letter O into a zero.
    """
    kept: list[_Mark] = []
    for mark in marks:
        parent = next(
            (
                other
                for other in marks
                if other is not mark
                and other.x <= mark.x
                and other.y <= mark.y
                and other.x + other.w >= mark.x + mark.w
                and other.y + other.h >= mark.y + mark.h
                and other.w * other.h > mark.w * mark.h
            ),
            None,
        )
        if parent is None:
            kept.append(mark)
        elif (
            mark.h >= INNER_INK_MIN_HEIGHT * parent.h
            and mark.area >= INNER_INK_MIN_AREA * parent.area
        ):
            parent.inner_ink = True

    return kept


def _holes(ink: np.ndarray, mark: _Mark) -> int:
    import cv2

    piece = np.ascontiguousarray(ink[mark.y : mark.y + mark.h, mark.x : mark.x + mark.w])
    piece = cv2.copyMakeBorder(piece, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    _, hierarchy = cv2.findContours(piece, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0

    return int(sum(1 for row in hierarchy[0] if row[3] != -1))


def _median(values: list[int] | list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2

    return float(
        ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    )
