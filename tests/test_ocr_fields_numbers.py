"""A number is read with its sign and its size, or it is not read.

The check that re-derives a value from its evidence runs the same reading again, so it cannot
catch a reading that is wrong the same way twice: a minus the reader does not know, digits cut
out of a word, a `juta` left off. Each of these used to come back `extracted`. Expected values
are what the page says, worked out by hand.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.normalize import Context, ValueRejected, normalize, to_json
from app.services.ocr.fields.schema import FieldSpec, Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
MINUS, EN_DASH, EM_DASH = "−", "–", "—"


def value_of(kind: str, text: str, ctx: Context | None = None, **extra):
    field = FieldSpec(name="f", path="f", type=kind, **extra)

    return to_json(field, normalize(field, text, ctx or Context()).value)


def rejected(kind: str, text: str, ctx: Context | None = None, **extra) -> str:
    with pytest.raises(ValueRejected) as caught:
        normalize(FieldSpec(name="f", path="f", type=kind, **extra), text, ctx or Context())

    return caught.value.reason


def read(schema: dict, *pages, options: Options | None = None):
    spec = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages(list(pages))

    return FieldEngine().run(doc, spec, options or Options())


# --- the sign ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "text", "expected"),
    [
        ("integer", f"{MINUS}5", -5),  # the minus a text layer prints
        ("integer", f"{EN_DASH}250", -250),
        ("decimal", f"{MINUS}1.500.000,00", "-1500000.00"),
        ("decimal", f"Rp {MINUS}1.500.000,00", "-1500000.00"),
        ("decimal", "2.750.000,00-", "-2750000.00"),  # the minus an accounting system prints
        ("decimal", f"1,250.50{MINUS}", "-1250.50"),
        ("integer", "5-", -5),
        ("integer", "-5", -5),
        ("integer", "+5", 5),
        ("decimal", "(1.500,25)", "-1500.25"),
        ("decimal", "Rp 5.000.000,-", "5000000.00"),  # `,-` is "no cents", not a minus
        ("integer", "Rp 1.000,--", 1000),
    ],
)
def test_a_minus_is_a_minus_however_it_is_printed(kind, text, expected):
    assert value_of(kind, text) == expected


@pytest.mark.parametrize(
    ("kind", "text", "reason"),
    [
        ("integer", "- 5", "ambiguous_sign"),  # a minus, a bullet or a separator: not on the page
        ("integer", f"{EN_DASH} 5", "ambiguous_sign"),
        ("integer", f"{EM_DASH}5", "ambiguous_sign"),
        ("integer", "-5-", "ambiguous_sign"),
        # brackets round a bare whole number: a negative amount, or just brackets
        ("integer", "(2024)", "ambiguous_parentheses"),
        ("integer", "(3)", "ambiguous_parentheses"),
    ],
)
def test_a_sign_that_cannot_be_told_is_not_dropped_and_not_assumed(kind, text, reason):
    assert rejected(kind, text) == reason


def test_brackets_are_a_negative_where_the_figure_is_plainly_an_amount():
    assert value_of("integer", "(1.500.000)") == -1500000
    assert value_of("integer", "Rp (2.000)") == -2000
    assert value_of("decimal", "(250)") == "-250.00"


# --- digits that are part of something else ---------------------------------------------------


@pytest.mark.parametrize(
    "text", ["1e5", "0x1F", "12abc", "1..2", "3rd", "5-pack", "2024-sekarang", "12A", "7b", "5m"]
)
def test_digits_glued_to_other_text_are_not_a_number(text):
    assert rejected("integer", text) == "not_a_number"


@pytest.mark.parametrize(
    ("kind", "text", "expected"),
    [
        ("integer", "25 pcs", 25),
        ("integer", "25pcs", 25),
        ("integer", "2x", 2),
        ("decimal", "62,5 kg", "62.50"),
        ("decimal", "62,5kg", "62.50"),
        ("decimal", "1,5 ton", "1.50"),
        ("integer", "500ml", 500),
        ("integer", "50%", 50),
        ("decimal", "12,5%", "12.50"),
        ("integer", "36 m2", 36),
        ("integer", "36m2", 36),
        ("decimal", "Rp 5.000/kg", "5000.00"),
        ("integer", "Jumlah 3.", 3),
        ("integer", "5 (lima)", 5),
        ("integer", "(5 buah)", 5),
        ("integer", "5 m", 5),
    ],
)
def test_a_unit_or_a_full_stop_after_a_number_is_still_a_number(kind, text, expected):
    assert value_of(kind, text) == expected


# --- a word that changes how much it is -------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Rp 1,5 juta",
        "1,5 juta",
        "2 lusin",
        "5 ribu",
        "5rb",
        "10jt",
        "3 kodi",
        "2.5 million",
        "USD 3 thousand",
        "Rp 2 miliar",
        "1 triliun",
        "10k",
        "Rp 5 M",
        "USD 2 B",
        "3 ratus",
    ],
)
def test_a_number_followed_by_a_word_for_its_magnitude_is_not_returned_without_it(text):
    assert rejected("decimal", text, Context(number_style="en")) == "magnitude_word"


# --- the currency marker ----------------------------------------------------------------------


def test_rp_inside_a_word_is_not_a_currency_and_settles_nothing():
    assert rejected("decimal", "rpm 1.234") == "ambiguous_number_format"
    assert rejected("decimal", "Europe 1.234") == "ambiguous_number_format"
    assert rejected("decimal", "USDA 1,234") == "ambiguous_number_format"
    assert value_of("decimal", "Rp 1.234") == "1234.00"
    assert value_of("decimal", "Rp1.234") == "1234.00"
    assert value_of("decimal", "Rp. 1.234") == "1234.00"
    assert value_of("decimal", "USD 1,234") == "1234.00"


# --- through the engine -----------------------------------------------------------------------


def test_signs_reach_the_answer_from_a_text_layer_and_an_accounting_printout():
    page = page_of(
        form(
            ("Saldo", f"{MINUS}1.500.000,00"),
            ("Selisih", f"{EN_DASH}250"),
            ("Laba", "2.750.000,00-"),
        ),
        method="native",
        confidence=None,
    )
    outcome = read({"saldo": "decimal", "selisih": "int", "laba": "decimal"}, page)

    assert outcome.data == {"saldo": "-1500000.00", "selisih": -250, "laba": "-2750000.00"}
    assert outcome.results["saldo"].source_text == f"{MINUS}1.500.000,00"


def test_what_is_not_a_plain_number_is_null_with_its_reason():
    page = page_of(
        form(
            ("Jumlah", "1e5"),
            ("Harga", "Rp 1,5 juta"),
            ("Tahun", "(2024)"),
            ("Nomor Rumah", "12A"),
            ("Berat", "62,5 kg"),
        )
    )
    schema = {
        "jumlah": "int",
        "harga": "decimal",
        "tahun": "int",
        "nomor_rumah": "int",
        "berat": "decimal",
    }
    outcome = read(schema, page)

    assert outcome.data == {
        "jumlah": None,
        "harga": None,
        "tahun": None,
        "nomor_rumah": None,
        "berat": "62.50",
    }
    reasons = {path: (r.status, r.reason) for path, r in outcome.results.items()}
    assert reasons["jumlah"] == ("invalid", "not_a_number")
    assert reasons["harga"] == ("invalid", "magnitude_word")
    assert reasons["tahun"] == ("invalid", "ambiguous_parentheses")
    assert reasons["nomor_rumah"] == ("invalid", "not_a_number")


def test_a_negative_amount_in_a_sentence_keeps_its_minus():
    page = page_of(
        [[(0.08, f"Dengan ini kami sampaikan selisih kas {MINUS}250.000,00 pada akhir bulan.")]],
        method="native",
        confidence=None,
    )
    outcome = read({"selisih_kas": "decimal"}, page)

    assert outcome.data == {"selisih_kas": "-250000.00"}
