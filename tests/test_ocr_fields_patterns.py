"""A caller's `pattern` is matched in bounded time, and means what `re.fullmatch` means.

Two things are held here. The bound: the shapes that take a backtracking matcher exponential or
cubic time - which the static check of the pattern's shape lets through, because nothing in
them is nested - are answered in milliseconds, through the schema, the normaliser and the
engine. And the meaning: for every pattern the suite and the evaluation corpora use, and for
patterns and texts made at random, the answer is the one `re.fullmatch` gives.
"""

from __future__ import annotations

import json
import random
import re
import time

import pytest

from app.core.config import Settings
from app.core.errors import InvalidSchemaError
from app.services.ocr.fields import patterns
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.normalize import Context, ValueRejected, normalize
from app.services.ocr.fields.patterns import (
    PatternRefused,
    PatternTooCostly,
    compile_pattern,
)
from app.services.ocr.fields.schema import FieldSpec, Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

try:  # 3.11+
    from re import _constants as sre_constants
    from re import _parser as sre_parse
except ImportError:  # pragma: no cover - python 3.10
    import sre_constants  # type: ignore[no-redef]
    import sre_parse  # type: ignore[no-redef]

LIMITS = Limits.from_settings(Settings(_env_file=None))

#: Every pattern in the suite, the README and the evaluation corpora (`scripts/field_corpus*.py`)
#: when this was written. A snapshot: the corpora are frozen, and what they ask must keep meaning
#: what it meant.
IN_USE = [
    r"^[0-9]{16}$", r"^[0-9]{10}$", r"\d{16}", r"[\w.]+@[\w.]+", r"^[A-Z0-9]{6}$",
    r"^[A-Z]{4} [0-9]{7}$", r"^[A-Z0-9]{4}-[A-Z0-9]{4}$", r"^[0-9]{13}$", r"^[0-9]{12}$",
    r"^[0-9.]{12}-[0-9.]{7}$", r"^[0-9.-]{20}$", r"^[A-Z0-9 \-]+$", r"\d{4}", r"\d{15}",
    r"^[IVX]+-[A-C]$", r"^[A-Za-z0-9]{4}-[A-Za-z0-9]{4}$", r"^[A-Z]{3}-[A-Z0-9]{4}-[0-9]$",
    r"^[A-Z]{3}-[A-Z0-9]{4}$", r"^[A-Z]{3}-[0-9]{4}$", r"^[A-Z]{2}-[0-9]{4}$",
    r"^[A-Z]{1,2} [0-9]{4} [A-Z]{1,3}$", r"^[A-Z] [0-9]{4} [A-Z]{3}$", r"^[A-Z0-9]{4}/DU/2026$",
    r"^[A-Z0-9]{3}-[A-Z0-9]{4}$", r"^[A-Z0-9]{10}$", r"^[A-HJ-NPR-Z0-9]{17}$",
    r"^[0-9]{8}[A-Z0-9]{6}$", r"^[0-9]{8}$", r"^[0-9]{3}[A-Z]$", r"^[0-9]{3}/NK/[IVX]+/2026$",
    r"^[0-9]{2}:[0-9]{2}$", r"^[0-9]{2}-[0-9]{3}-[0-9]{2}$", r"^[0-9]{11}$", r"^VR-[A-Z0-9]{6}$",
    r"^TS/[0-9]{3}/[IVX]+/2026$", r"^TRX-[A-Z0-9]{4}-[A-Z0-9]{4}$",
    r"^SN-[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{2}$", r"^RC-[A-Z]{4}-[0-9]{3}$",
    r"^RC-[A-Z0-9]{4}-[0-9]{3}$", r"^QT/III/2026/[A-Z0-9]{3}$", r"^PTW-[A-Za-z0-9]{4}$",
    r"^PT-[A-Z0-9]{6}$", r"^PR-2026-[A-Z0-9]{4}$", r"^POD-[A-Z0-9]{6}$",
    r"^PL-[IVX]+/2026/[A-Z0-9]{4}$", r"^NSX-[A-Z0-9]{10}$", r"^NS [0-9]{3}$",
    r"^LIB-[A-Za-z0-9]{6}$", r"^KB[A-Z0-9]{6}$", r"^HF-[A-Za-z0-9]{6}$", r"^GYM-[A-Z0-9]{5}$",
    r"^GRN-[A-Z0-9]{5}$", r"^GP-[IVX]+-[0-9]{4}$", r"^EC-[IVX]+-2026-[A-Z0-9]{3}$",
    r"^E-[A-Z0-9]{5}$", r"^CLM-[A-Z0-9]{5}$", r"^CK-[A-Z0-9]{5}$", r"^CD/2026/[IVX]+/[0-9]{3}$",
    r"^CC-[0-9]{4}-[A-Z0-9]{2}$", r"^AL-[A-Z0-9]{4}-2026$", r"^045/SK/[IVX]+/2026$",
    r"^#T-[A-Z0-9]{5}$", r"^#P-[A-Z0-9]{5}$", r"[A-Z ]+", r"[A-Z]{2}-\d{4}", r"\d+\.\d{2}",
    r"(abc|def)\d+", r"(a|b)*c", "", r"[A-Z]{3}-\d{3}", r"[A-Z]{2} \d{4} [A-Z]{2} \d{4}",
    r"[A-Z]\d", r"\d{8,}", r"[A-Z]-\d+",
]  # fmt: skip
#: The rest of the accepted subset, so that every construct is compared at least once.
CONSTRUCTS = [
    r"(?i)inv-\d+", r"(?i:ab)C", r"[^a-c]x", r"[^a]b", r".a.", r"(?s).+", r"\Aab\Z", r"(?m)^a$",
    r"\bab\b", r"a\Bb", r"a{2,4}b", r"a{2,}", r"a??b", r"a+?b", r"(?:ab){2,3}c", r"(ab|cd|e)f",
    r"(?:x|yz)(?:1|23)", r"\w+\s\W", r"\D\S\d", r"(?a)\w+", r"(?x) a b \d ", r"[\d.,]+",
    r"(?i)[a-c]+é", r"é{2}", r"(?i)straße", r"[Ā-ſ]+", r"a|", r"(?:)a", r"a$",
    r"a?a?a?aaa", r"x*y*z*", r"(a)(b)?", r"(?P<n>ab)+", r"[-+]?\d{1,3}",
]  # fmt: skip
ALPHABET = "aAbcCdefxyzXIV019 .-/#:@_éÉßıİ\n\tKk"


def generated(pattern: str, rng: random.Random) -> str:
    """A text written from the pattern's own tree: usually one it matches."""
    constants = sre_constants

    def one_of(items) -> str:
        pool = [
            ch
            for ch in ALPHABET + "BDGHJNPRSTZ23456789"
            if re.fullmatch(patterns._class_source(items), ch)
        ]
        return rng.choice(pool) if pool else "?"

    def write(tree) -> str:
        out = []
        for op, arg in tree:
            if op is constants.LITERAL:
                out.append(chr(arg))
            elif op is constants.NOT_LITERAL:
                out.append("q" if arg != ord("q") else "r")
            elif op is constants.ANY:
                out.append(rng.choice("a9 -"))
            elif op is constants.IN:
                out.append(one_of(arg))
            elif op is constants.SUBPATTERN:
                out.append(write(arg[-1]))
            elif op is constants.BRANCH:
                out.append(write(rng.choice(arg[1])))
            elif op in (constants.MAX_REPEAT, constants.MIN_REPEAT):
                low, high, inner = arg
                top = min(high, low + 3)
                out.extend(write(inner) for _ in range(rng.randint(low, top)))
        return "".join(out)

    return write(sre_parse.parse(pattern))


def mutated(text: str, rng: random.Random) -> str:
    if not text:
        return rng.choice(["", "a", " "])
    at = rng.randrange(len(text))
    how = rng.randrange(5)
    if how == 0:
        return text[:at] + text[at + 1 :]
    if how == 1:
        return text[:at] + rng.choice(ALPHABET) + text[at:]
    if how == 2:
        return text[:at] + rng.choice(ALPHABET) + text[at + 1 :]
    if how == 3:
        return text.swapcase()

    return text + rng.choice(ALPHABET)


def texts_for(pattern: str, rng: random.Random, count: int = 60) -> list[str]:
    out = ["", "a", "0012345678901234", "AB-1234", "andi@example.com", "ABC 123"]
    for _ in range(count):
        text = generated(pattern, rng)
        out += [text, mutated(text, rng), mutated(mutated(text, rng), rng)]

    return out


# --- the meaning: what `re.fullmatch` says ----------------------------------------------------


@pytest.mark.parametrize("pattern", IN_USE + CONSTRUCTS)
def test_a_pattern_means_what_re_fullmatch_means(pattern):
    rng = random.Random(pattern)
    matcher = compile_pattern(pattern)
    hits = 0

    for text in texts_for(pattern, rng):
        expected = re.fullmatch(pattern, text) is not None
        hits += expected
        assert matcher.fullmatch(text) is expected, (pattern, text)

    assert hits, "the comparison never saw a match: it proved nothing"


def test_random_patterns_of_the_subset_agree_with_re():
    rng = random.Random(20261125)
    atoms = ["a", "b", "[ab]", "[^a]", r"\d", r"\w", ".", "x", "-", r"\.", "[A-C]", "é"]
    repeats = ["", "", "", "?", "*", "+", "{2}", "{1,3}", "{0,2}", "{2,}", "??", "*?"]
    compared = matched = 0

    for _ in range(600):
        pieces = []
        for _ in range(rng.randint(1, 6)):
            atom = rng.choice(atoms)
            if rng.random() < 0.15:
                atom = "(?:" + atom + rng.choice(atoms) + ")"
            pieces.append(atom + rng.choice(repeats))
        if rng.random() < 0.25:
            pieces = ["(" + "".join(pieces[:2]) + "|" + rng.choice(atoms) + ")", *pieces[2:]]
        pattern = rng.choice(["", "", "^", "(?i)"]) + "".join(pieces) + rng.choice(["", "", "$"])

        try:
            matcher = compile_pattern(pattern)
        except PatternRefused:
            continue  # more than three open-ended repeats, or an alternation in a repeat
        for text in texts_for(pattern, rng, count=8):
            expected = re.fullmatch(pattern, text) is not None
            compared += 1
            matched += expected
            assert matcher.fullmatch(text) is expected, (pattern, text)

    assert compared > 5000 and matched > 500


# --- the bound --------------------------------------------------------------------------------


def within(seconds: float, action):
    started = time.perf_counter()
    result = action()
    took = time.perf_counter() - started
    assert took < seconds, f"took {took:.2f}s"

    return result


@pytest.mark.parametrize("n", [32, 60])
def test_optional_items_in_a_row_do_not_take_exponential_time(n):
    # `re.fullmatch` needs about 2**n steps for this: n=32 is minutes, n=60 is never.
    matcher = compile_pattern("a?" * n + "a" * n)

    assert within(1.0, lambda: matcher.fullmatch("a" * n)) is True
    assert within(1.0, lambda: matcher.fullmatch("a" * (n - 1))) is False


def test_a_short_value_against_ninety_optional_items_is_answered_at_once():
    matcher = compile_pattern("a?" * 90 + "b")

    assert within(1.0, lambda: matcher.fullmatch("aaaaaac")) is False
    assert within(1.0, lambda: matcher.fullmatch("aaaaaab")) is True


def test_bounded_repeats_in_a_row_are_not_polynomial_of_high_degree():
    matcher = compile_pattern("a{0,99}" * 6 + "b")

    assert within(1.0, lambda: matcher.fullmatch("a" * 250 + "c")) is False


def test_three_open_ended_repeats_are_not_cubic():
    matcher = compile_pattern(r"\w*\w*\w*!")

    assert within(1.0, lambda: matcher.fullmatch("a" * patterns.MAX_TEXT)) is False
    assert within(1.0, lambda: matcher.fullmatch("a" * (patterns.MAX_TEXT - 1) + "!")) is True


def test_text_longer_than_the_cap_is_not_matched_at_all():
    matcher = compile_pattern(".*")

    assert matcher.fullmatch("x" * patterns.MAX_TEXT) is True
    with pytest.raises(PatternTooCostly) as refused:
        matcher.fullmatch("x" * (patterns.MAX_TEXT + 1))
    assert refused.value.reason == "too_long_for_pattern"


@pytest.mark.parametrize(
    "pattern",
    [
        "x{2001}",  # more states than a pattern may have
        "(?:abcdefghij){0,99}" * 2,
        "(?>a+)b",  # atomic: not the same answer when every path is followed at once
        "a++b",
        "a*+b",
        "(?P<x>a)(?(x)b|c)",
        "(?!)",
    ],
)
def test_what_the_matcher_cannot_answer_the_way_re_does_is_refused(pattern):
    with pytest.raises(PatternRefused) as refused:
        compile_pattern(pattern)
    assert refused.value.reason == "unsafe_pattern"

    with pytest.raises(InvalidSchemaError) as error:
        parse_schema(json.dumps({"a": {"type": "string", "pattern": pattern}}), LIMITS)
    assert error.value.details == {"reason": "unsafe_pattern", "path": "a"}


def test_the_worst_accepted_pattern_on_the_longest_text_stays_inside_the_bound():
    # as many states as allowed, every one of them alive at every character
    matcher = compile_pattern("a{0,99}" * 10)

    assert len(matcher._kind) > 0.95 * patterns.MAX_STATES
    assert within(3.0, lambda: matcher.fullmatch("a" * patterns.MAX_TEXT)) is True
    assert within(3.0, lambda: matcher.fullmatch("a" * (patterns.MAX_TEXT - 1) + "b")) is False


# --- through the schema, the normaliser and the engine ----------------------------------------


def test_the_schema_hands_every_string_field_its_matcher():
    spec = parse_schema(
        json.dumps({"nik": {"type": "string", "pattern": r"\d{16}"}, "nama": "string"}), LIMITS
    )
    nik, nama = spec.root.children

    assert nik.matcher.fullmatch("0012345678901234") and not nik.matcher.fullmatch("12")
    assert nik.matcher.min_width == 16 and nama.matcher is None


def test_a_value_is_normalised_against_an_exponential_pattern_in_bounded_time():
    n = 32
    spec = FieldSpec(name="kode", path="kode", type="string", pattern="a?" * n + "a" * n)

    assert within(1.0, lambda: normalize(spec, "a" * n, Context())).value == "a" * n
    with pytest.raises(ValueRejected) as rejected:
        within(1.0, lambda: normalize(spec, "a" * (n - 1) + " b", Context()))
    assert rejected.value.reason == "pattern_mismatch"


def test_a_value_too_long_to_be_matched_is_null_with_a_reason_not_a_guess():
    spec = FieldSpec(name="kode", path="kode", type="string", pattern=r"[\w ]+")

    with pytest.raises(ValueRejected) as rejected:
        normalize(spec, "kata " * 120, Context())
    assert rejected.value.reason == "too_long_for_pattern"


def test_the_engine_reads_a_field_with_an_exponential_pattern_in_bounded_time():
    n = 32
    schema = parse_schema(
        json.dumps({"kode": {"type": "string", "pattern": "a?" * n + "a" * n}}), LIMITS
    )
    doc = DocumentModel.from_pages([page_of(form(("Kode", "a" * n)))])

    outcome = within(2.0, lambda: FieldEngine().run(doc, schema, Options()))

    assert outcome.data == {"kode": "a" * n}


def test_the_page_wide_search_runs_the_same_bounded_matcher():
    # no label names the field, so every word of the page is tried against the pattern
    n = 32
    schema = parse_schema(
        json.dumps({"kode": {"type": "string", "pattern": "a?" * n + "a" * n}}), LIMITS
    )
    rows = [[(0.08, "catatan"), (0.34, "a" * n)], [(0.08, "lain"), (0.34, "a" * (n - 1))]]
    doc = DocumentModel.from_pages([page_of(rows)])

    outcome = within(2.0, lambda: FieldEngine().run(doc, schema, Options()))

    assert outcome.data == {"kode": "a" * n}
    assert outcome.results["kode"].basis == "pattern"
