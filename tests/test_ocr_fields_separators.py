"""Where the label ends and the value begins.

A form is printed `Nama : Wahyu`, `Nama= Wahyu`, `Nama .......... : Wahyu`, `Nama :- Wahyu` -
and an engine that reads a row in segments often puts the colon with the *value* (`Nama` |
`: Wahyu`), because the gap before a colon is wide and the gap after it is not. The value is
what comes after the mark, never the mark; and what is part of the value stays: a `+62`, a
`(021)`, a `-5`, a `#A-12`, a `08:30`, a ` - ` inside `Batam - Tanjung Pinang`.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))


def read(schema, rows):
    spec = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages([page_of(rows, confidence=0.97)])

    return FieldEngine(glyph_mode="off").run(doc, spec, Options(), languages=("ind", "eng"))


def apart(label, value, kind="string", name="nama"):
    """The label and the value in cells of their own, as an engine reports a form's two columns."""
    return read({name: kind}, [[(0.08, label), (0.34, value)]]).data[name]


def inline(text, kind="string", name="nama"):
    return read({name: kind}, [[(0.08, text)]]).data[name]


# --- the mark is not the value ----------------------------------------------------------------


@pytest.mark.parametrize(
    "cell",
    [
        ": Wahyu Utami",  # the colon came with the value
        ":Wahyu Utami",  # glued to it
        "= Wahyu Utami",
        "- Wahyu Utami",
        "-- Wahyu Utami",
        ":- Wahyu Utami",
        ": - Wahyu Utami",
        ":: Wahyu Utami",
        "： Wahyu Utami",  # a full-width colon
        "：Wahyu Utami",
        ".......... : Wahyu Utami",  # dot leaders, then the mark
        "........ Wahyu Utami",  # dot leaders alone
    ],
)
def test_the_separator_that_came_with_the_value_cell_is_not_part_of_the_value(cell):
    assert apart("Nama", cell) == "Wahyu Utami"


@pytest.mark.parametrize(
    "text",
    [
        "Nama : Wahyu Utami",
        "Nama: Wahyu Utami",
        "Nama :Wahyu Utami",
        "Nama = Wahyu Utami",
        "Nama :- Wahyu Utami",
        "Nama := Wahyu Utami",
        "Nama ： Wahyu Utami",
        "Nama：Wahyu Utami",
        "Nama .......... : Wahyu Utami",
    ],
)
def test_a_label_and_value_in_one_cell_are_split_at_the_first_mark_and_the_rest_of_it_goes(text):
    assert inline(text) == "Wahyu Utami"


def test_dot_leaders_in_the_label_cell_do_not_become_part_of_the_label():
    assert apart("Nama ..........", ": Wahyu Utami") == "Wahyu Utami"


def test_a_nik_glued_to_its_colon_is_the_number_alone():
    assert apart("NIK", ":3201234567890001", name="nik") == "3201234567890001"


# --- what belongs to the value stays ----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("+62 812-3456-7890", "+62 812-3456-7890"),
        (": +62 812-3456-7890", "+62 812-3456-7890"),
        ("(021) 555-1234", "(021) 555-1234"),
        (": (021) 555-1234", "(021) 555-1234"),
        (": #A-12", "#A-12"),
        (": 08:30", "08:30"),
        (": Batam - Tanjung Pinang", "Batam - Tanjung Pinang"),
        (": Jl. Merdeka No. 5", "Jl. Merdeka No. 5"),
    ],
)
def test_punctuation_that_is_part_of_the_value_is_kept(value, kept):
    assert apart("Kontak", value, name="kontak") == kept


def test_a_negative_number_keeps_its_sign():
    assert apart("Saldo", ": -5", "int", "saldo") == -5
    assert apart("Saldo", "-5", "int", "saldo") == -5


def test_a_dash_that_is_a_separator_is_not_a_sign():
    assert apart("Saldo", "- 5", "int", "saldo") == 5  # spaced: a separator, as in "Nama - Wahyu"


def test_a_value_may_itself_contain_the_separator_after_its_first_character():
    assert apart("Rute", ": Batam: Tanjung Pinang", name="rute") == "Batam: Tanjung Pinang"


def test_a_time_after_a_colon_is_a_time():
    assert inline("Jam : 08:30", name="jam") == "08:30"


# --- across lines ----------------------------------------------------------------------------


def test_a_value_on_the_line_below_that_starts_with_the_mark_loses_it():
    rows = [[(0.08, "Nama")], [(0.08, ": Wahyu Utami")]]

    assert read({"nama": "string"}, rows).data["nama"] == "Wahyu Utami"
