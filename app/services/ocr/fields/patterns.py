"""A caller's `pattern`, matched in time that is bounded whatever the pattern and the text are.

The pattern is untrusted, and Python's `re` is a backtracking matcher that cannot be interrupted
and holds the interpreter lock while it runs. A static check of the pattern's shape is not a
defence: `a?a?a?...aaa` is a sequence of single optional items, nothing nested, and takes time
exponential in the length of the value - and every other request of the process waits with it.

So `re` never runs a caller's pattern here. The pattern is parsed by `re`'s own parser (which is
linear and only builds a tree), a small subset of it is accepted, and that subset is turned into
a state machine that is run over the text one character at a time, every alternative at once
(Thompson's construction). The cost of a match is at most *states x characters*, both of which
are capped, and it is plain Python: the interpreter lock is released every few milliseconds like
for any other code.

Only the question the service asks is answered - does the whole text match (`fullmatch`) - which
for a pattern without back-references and look-arounds is the same answer `re.fullmatch` gives.
One character against one item of the pattern (a class, a literal under `(?i)`) is still decided
by `re`, on that one character, so the meaning of `\\w`, of a range and of case-insensitivity is
exactly `re`'s; one character cannot backtrack.

Accepted: literals, classes, `.`, anchors and `\\b`, alternation, groups, flags, and repeats of
a single item or of a group that holds no repeat and no alternation. Refused: back-references,
look-arounds, conditionals, atomic groups and possessive repeats (they are not the same answer
under this construction), a repeat inside a repeat, an alternation inside a repeat, more than
`MAX_UNBOUNDED_REPEATS` open-ended repeats, and a pattern whose machine has more than
`MAX_STATES` states (`x{5000}`).
"""

from __future__ import annotations

import re
from typing import Any

try:  # 3.11+
    from re import _constants as _sre_constants
    from re import _parser as _sre_parse
except ImportError:  # pragma: no cover - python 3.10
    import sre_constants as _sre_constants  # type: ignore[no-redef]
    import sre_parse as _sre_parse  # type: ignore[no-redef]

MAX_PATTERN_LENGTH = 200
MAX_UNBOUNDED_REPEATS = 3
# Many independent optional/bounded repeats can still create a very wide state machine and are
# commonly the shape of a backtracking denial-of-service payload (`a?` repeated before literals).
MAX_REPEAT_OPERATORS = 16
#: A repeat whose upper bound is this large counts as an open-ended one.
BIG_REPEAT = 100
#: States of the machine a pattern may need. `\d{16}` needs 17; `[A-Z0-9 ]{1,99}` about 200.
MAX_STATES = 2000
#: Characters of text a pattern is tried on. Longer text is not matched at all: the caller is
#: told (`too_long_for_pattern`), never given a match that was not checked.
MAX_TEXT = 512
#: A backstop on the work of one match, in state visits. `MAX_STATES * MAX_TEXT` stays under it;
#: it exists so that a mistake in the construction is a refusal and not a long wait.
MAX_STEPS = 4_000_000

_CHAR, _SPLIT, _ASSERT, _MATCH = 0, 1, 2, 3


class PatternRefused(Exception):
    """The pattern is not one this service runs. `reason` is `invalid_pattern` or
    `unsafe_pattern`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class PatternTooCostly(Exception):
    """This text cannot be matched inside the bound. `reason` is a stable code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Char:
    """One item of the pattern that consumes one character, decided by `re` on that character."""

    __slots__ = ("_match", "_seen")

    def __init__(self, source: str, flags: int) -> None:
        self._match = re.compile(source, flags).fullmatch
        self._seen: dict[str, bool] = {}

    def __call__(self, char: str) -> bool:
        hit = self._seen.get(char)
        if hit is None:
            hit = self._seen[char] = self._match(char) is not None

        return hit


class _Literal:
    """A literal character where case does not come into it: no `re` needed."""

    __slots__ = ("_char",)

    def __init__(self, char: str) -> None:
        self._char = char

    def __call__(self, char: str) -> bool:
        return char == self._char


def _escape(code: int) -> str:
    return f"\\U{code:08x}"


class CompiledPattern:
    """`fullmatch(text)` for one accepted pattern. Built once per field, used for every value."""

    __slots__ = ("_a", "_b", "_data", "_kind", "_start", "min_width", "source")

    def __init__(self, source: str) -> None:
        self.source = source
        if len(source) > MAX_PATTERN_LENGTH:
            raise PatternRefused("unsafe_pattern")

        try:
            tree = _sre_parse.parse(source)
            re.compile(source)  # everything `re` itself would refuse, said the way it always was
            self.min_width = int(tree.getwidth()[0])
        except (re.error, RecursionError, OverflowError, ValueError):
            raise PatternRefused("invalid_pattern") from None

        unbounded, repeats = _check_shape(tree, False)
        if unbounded > MAX_UNBOUNDED_REPEATS or repeats > MAX_REPEAT_OPERATORS:
            raise PatternRefused("unsafe_pattern")

        self._kind: list[int] = []
        self._a: list[int] = []
        self._b: list[int] = []
        self._data: list[Any] = []
        accept = self._node(_MATCH)
        self._start = self._sequence(tree, int(tree.state.flags), accept)

    # -- construction --------------------------------------------------------------------------

    def _node(self, kind: int, a: int = -1, b: int = -1, data: Any = None) -> int:
        if len(self._kind) >= MAX_STATES:
            raise PatternRefused("unsafe_pattern")
        self._kind.append(kind)
        self._a.append(a)
        self._b.append(b)
        self._data.append(data)

        return len(self._kind) - 1

    def _sequence(self, items: Any, flags: int, then: int) -> int:
        """The state that begins `items`, given the state that follows them."""
        for op, arg in reversed(list(items)):
            then = self._item(op, arg, flags, then)

        return then

    def _item(self, op: Any, arg: Any, flags: int, then: int) -> int:
        constants = _sre_constants

        if op is constants.LITERAL:
            if flags & re.IGNORECASE:
                return self._char(_escape(arg), flags, then)
            return self._node(_CHAR, then, data=_Literal(chr(arg)))
        if op is constants.NOT_LITERAL:
            return self._char(f"[^{_escape(arg)}]", flags, then)
        if op is constants.ANY:
            return self._char(".", flags, then)
        if op is constants.IN:
            return self._char(_class_source(arg), flags, then)
        if op is constants.AT:
            return self._node(_ASSERT, then, data=(arg, flags))
        if op is constants.SUBPATTERN:
            _, add, remove, inner = arg
            return self._sequence(inner, (flags | add) & ~remove, then)
        if op is constants.BRANCH:
            starts = [self._sequence(branch, flags, then) for branch in arg[1]]
            first = starts[-1]
            for start in reversed(starts[:-1]):
                first = self._node(_SPLIT, start, first)
            return first
        if op in (constants.MAX_REPEAT, constants.MIN_REPEAT):
            low, high, inner = arg
            if high == constants.MAXREPEAT:
                loop = self._node(_SPLIT, -1, then)
                self._a[loop] = self._sequence(inner, flags, loop)
                current = loop
            else:
                current = then
                for _ in range(high - low):
                    current = self._node(_SPLIT, self._sequence(inner, flags, current), then)
            for _ in range(low):
                current = self._sequence(inner, flags, current)
            return current

        raise PatternRefused("unsafe_pattern")

    def _char(self, source: str, flags: int, then: int) -> int:
        kept = flags & (re.IGNORECASE | re.DOTALL | re.ASCII)
        try:
            return self._node(_CHAR, then, data=_Char(source, kept))
        except re.error:  # pragma: no cover - the parser accepted it, so the class is well formed
            raise PatternRefused("invalid_pattern") from None

    # -- matching ------------------------------------------------------------------------------

    def fullmatch(self, text: str) -> bool:
        """Does the whole of `text` match? Never longer than states x characters to answer."""
        if len(text) > MAX_TEXT:
            raise PatternTooCostly("too_long_for_pattern")

        kind, a, data = self._kind, self._a, self._data
        steps = 0
        current, cost = self._closure([self._start], text, 0)
        steps += cost
        for position, char in enumerate(text):
            following = [a[s] for s in current if kind[s] == _CHAR and data[s](char)]
            steps += len(current)
            if not following:
                return False
            current, cost = self._closure(following, text, position + 1)
            steps += cost
            if steps > MAX_STEPS:
                raise PatternTooCostly("pattern_too_costly")

        return any(kind[s] == _MATCH for s in current)

    def _closure(self, states: list[int], text: str, position: int) -> tuple[list[int], int]:
        """Every state reachable without consuming a character: the ones that wait for one, and
        the accepting state. An anchor is passed only where it holds."""
        kind, a, b, data = self._kind, self._a, self._b, self._data
        seen: set[int] = set()
        out: list[int] = []
        stack = list(states)
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            what = kind[state]
            if what == _SPLIT:
                stack.append(a[state])
                stack.append(b[state])
            elif what == _ASSERT:
                if _holds(data[state], text, position):
                    stack.append(a[state])
            else:
                out.append(state)

        return out, len(seen)


def compile_pattern(source: str) -> CompiledPattern:
    """The pattern as something that can be matched safely - or `PatternRefused`."""
    return CompiledPattern(source)


def _check_shape(tree: Any, inside_repeat: bool) -> tuple[int, int]:
    """Refuse unsafe structure; return open-ended and total repeat counts."""
    constants = _sre_constants
    plain = {
        constants.LITERAL,
        constants.NOT_LITERAL,
        constants.ANY,
        constants.IN,
        constants.AT,
    }

    unbounded = 0
    repeats = 0
    for op, arg in tree:
        if op in plain:
            continue
        if op in (constants.MAX_REPEAT, constants.MIN_REPEAT):
            _, high, inner = arg
            if inside_repeat:
                raise PatternRefused("unsafe_pattern")
            repeats += 1
            if high == constants.MAXREPEAT or high >= BIG_REPEAT:
                unbounded += 1
            nested_unbounded, nested_repeats = _check_shape(inner, True)
            unbounded += nested_unbounded
            repeats += nested_repeats
        elif op is constants.BRANCH:
            if inside_repeat:
                raise PatternRefused("unsafe_pattern")
            for branch in arg[1]:
                branch_unbounded, branch_repeats = _check_shape(branch, inside_repeat)
                unbounded += branch_unbounded
                repeats += branch_repeats
        elif op is constants.SUBPATTERN:
            nested_unbounded, nested_repeats = _check_shape(arg[-1], inside_repeat)
            unbounded += nested_unbounded
            repeats += nested_repeats
        else:
            # A back-reference, a look-around, a conditional, an atomic group, a possessive
            # repeat - and anything a later Python adds: named here by not being named above.
            raise PatternRefused("unsafe_pattern")

    return unbounded, repeats


_CATEGORIES = {
    "CATEGORY_DIGIT": r"\d",
    "CATEGORY_NOT_DIGIT": r"\D",
    "CATEGORY_SPACE": r"\s",
    "CATEGORY_NOT_SPACE": r"\S",
    "CATEGORY_WORD": r"\w",
    "CATEGORY_NOT_WORD": r"\W",
}


def _class_source(items: Any) -> str:
    """A character class of the parsed tree, written out again for `re` to decide one character."""
    constants = _sre_constants
    parts: list[str] = []
    negate = False
    for op, arg in items:
        if op is constants.NEGATE:
            negate = True
        elif op is constants.LITERAL:
            parts.append(_escape(arg))
        elif op is constants.RANGE:
            parts.append(f"{_escape(arg[0])}-{_escape(arg[1])}")
        elif op is constants.CATEGORY and str(arg) in _CATEGORIES:
            parts.append(_CATEGORIES[str(arg)])
        else:
            raise PatternRefused("unsafe_pattern")

    return f"[{'^' if negate else ''}{''.join(parts)}]"


def _is_word(char: str, flags: int) -> bool:
    if flags & re.ASCII:
        return char.isascii() and (char.isalnum() or char == "_")

    return char.isalnum() or char == "_"


def _holds(assertion: tuple[Any, int], text: str, position: int) -> bool:
    constants = _sre_constants
    at, flags = assertion
    size = len(text)

    if at is constants.AT_BEGINNING:
        return position == 0 or bool(flags & re.MULTILINE and text[position - 1] == "\n")
    if at is constants.AT_BEGINNING_STRING:
        return position == 0
    if at is constants.AT_END:
        if position == size or (position == size - 1 and text[position] == "\n"):
            return True
        return bool(flags & re.MULTILINE and text[position] == "\n")
    if at is constants.AT_END_STRING:
        return position == size
    if at in (constants.AT_BOUNDARY, constants.AT_NON_BOUNDARY):
        before = position > 0 and _is_word(text[position - 1], flags)
        after = position < size and _is_word(text[position], flags)
        return (before != after) == (at is constants.AT_BOUNDARY)

    return False  # pragma: no cover - the parser has no other anchor for text patterns
