"""An object inside each item of an array: `anggota[].lahir.{tempat, tanggal, umur}`.

A family card, a passenger list, a staff register: the record has a person's name and, grouped
under it, where and when they were born - and the page has one column for each of those. Such an
item used to come back with the nested object `null` and the reason `unsupported_item_structure`.
Its scalar fields are columns like any other: each is matched to a title, read from its cell, and
the object is put back together around them, derivations inside it included.
"""

from __future__ import annotations

import json
from datetime import date

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
CARD = {
    "anggota": [
        {
            "nama": "string",
            "lahir": {
                "tempat": "string",
                "tanggal": "date",
            },
            "pendidikan": "string",
        }
    ]
}
HEADER = [(0.05, "Nama"), (0.34, "Tempat Lahir"), (0.52, "Tanggal Lahir"), (0.78, "Pendidikan")]


def person(name, place, born, school):
    cells = [(0.05, name)]
    for x, text in ((0.34, place), (0.52, born), (0.78, school)):
        if text:
            cells.append((x, text))

    return cells


def read(schema, *rows, options=None):
    spec = parse_schema(json.dumps(schema), LIMITS)
    page = page_of([HEADER, *rows], confidence=0.97)

    return FieldEngine(glyph_mode="off").run(
        DocumentModel.from_pages([page]), spec, options or Options(), languages=("ind", "eng")
    )


def test_the_object_inside_each_item_is_built_from_its_columns():
    out = read(
        CARD,
        person("Dimas Handayani", "Pontianak", "1 Februari 1980", "S1"),
        person("Ayu Kurniawan", "Surabaya", "27 Mei 1983", "SMA"),
    ).data["anggota"]

    assert out == [
        {
            "nama": "Dimas Handayani",
            "lahir": {"tempat": "Pontianak", "tanggal": "1980-02-01"},
            "pendidikan": "S1",
        },
        {
            "nama": "Ayu Kurniawan",
            "lahir": {"tempat": "Surabaya", "tanggal": "1983-05-27"},
            "pendidikan": "SMA",
        },
    ]


def test_each_nested_field_has_its_own_result_under_its_own_path():
    outcome = read(CARD, person("Dimas Handayani", "Pontianak", "1 Februari 1980", "S1"))

    result = outcome.results["anggota[0].lahir.tanggal"]

    assert result.status == "extracted" and result.value == date(1980, 2, 1)
    assert result.source_text == "1 Februari 1980"
    assert outcome.results["anggota[0].lahir.tempat"].value == "Pontianak"


def test_a_blank_nested_cell_is_null_and_does_not_pull_its_neighbour_over():
    out = read(
        CARD,
        person("Dimas Handayani", "", "1 Februari 1980", "S1"),
        person("Ayu Kurniawan", "Surabaya", "27 Mei 1983", ""),
    )

    assert out.data["anggota"][0]["lahir"] == {"tempat": None, "tanggal": "1980-02-01"}
    assert out.data["anggota"][1]["pendidikan"] is None
    assert out.results["anggota[0].lahir.tempat"].reason == "empty_cell"


def test_a_derivation_inside_the_nested_object_reads_its_sibling():
    schema = {
        "anggota": [
            {
                "nama": "string",
                "lahir": {
                    "tanggal": "date",
                    "umur": {
                        "type": "int",
                        "derive": {"operation": "age_in_years", "from": "tanggal"},
                    },
                },
            }
        ]
    }

    out = read(
        schema,
        person("Dimas Handayani", "Pontianak", "1 Februari 1980", "S1"),
        options=Options(reference_date=date(2026, 11, 19)),
    ).data["anggota"]

    assert out[0]["lahir"] == {"tanggal": "1980-02-01", "umur": 46}


def test_the_nested_object_is_matched_by_its_own_titles_not_the_parents():
    # `tempat` is a field of `lahir`; the title on the page is `Tempat Lahir`, not `lahir tempat`
    out = read(CARD, person("Dimas Handayani", "Pontianak", "1 Februari 1980", "S1"))

    assert out.data["anggota"][0]["lahir"]["tempat"] == "Pontianak"
    assert "lahir" not in out.data["anggota"][0]["nama"]


def test_a_nested_field_with_no_column_on_the_page_is_not_found_and_says_why():
    header = [(0.05, "Nama"), (0.52, "Tanggal Lahir"), (0.78, "Pendidikan")]  # no place column
    spec = parse_schema(json.dumps(CARD), LIMITS)
    rows = [
        header,
        [(0.05, "Dimas Handayani"), (0.52, "1 Februari 1980"), (0.78, "S1")],
    ]

    outcome = FieldEngine(glyph_mode="off").run(
        DocumentModel.from_pages([page_of(rows, confidence=0.97)]),
        spec,
        Options(),
        languages=("ind", "eng"),
    )

    assert outcome.data["anggota"][0]["lahir"] == {"tempat": None, "tanggal": "1980-02-01"}
    assert outcome.results["anggota[0].lahir.tempat"].reason == "column_not_found"


def test_an_array_inside_an_item_is_still_unsupported_and_says_so():
    schema = {"anggota": [{"nama": "string", "hobi": ["string"]}]}

    outcome = read(schema, person("Dimas Handayani", "Pontianak", "1 Februari 1980", "S1"))

    assert outcome.results["anggota[0].hobi"].reason == "unsupported_item_structure"
    assert outcome.data["anggota"][0]["nama"] == "Dimas Handayani"
