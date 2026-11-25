"""Array items the engine cannot read are said to be so - not crashed on, not answered with `[]`.

Three ways an item of an array went wrong. A field could be named `__reason__`, which the table
code used as a key of its own among the cells: the "cell" was then a string, or the reason of a
neighbouring field was a list of spans (HTTP 500 either way). An item with no plain field of its
own crashed the search for records under a heading (`max()` of nothing). And an item with no
field a column could be titled for made every row of the page a "header", so any document at all
returned `[]` with status `extracted` - an empty table where there was no table.
"""

from __future__ import annotations

import json

import pytest

from app.api.routes.ocr_fields import _field_out
from app.core.config import Settings
from app.core.errors import InvalidSchemaError
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
FORM = page_of(form(("Nama", "ANDI"), ("Alamat", "Jl. Mawar 1"), ("Telepon", "0812-3456-7890")))
UNDER_A_HEADING = page_of(
    [[(0.08, "Riwayat")], *form(("Institusi", "SMA 1"), ("Reason", "pindah"), ("Tahun", "2010"))]
)


def read(schema: dict, *pages):
    spec = parse_schema(json.dumps(schema), LIMITS)
    outcome = FieldEngine().run(DocumentModel.from_pages(list(pages)), spec, Options())
    for result in outcome.results.values():
        _field_out(result, "detailed")  # what the route does with every result

    return outcome


# --- a field name that was also a key of the table code ---------------------------------------


def test_a_field_called_reason_is_a_field_like_any_other_under_a_heading():
    schema = {"riwayat": [{"__reason__": "string", "institusi": "string", "tahun": "int"}]}
    outcome = read(schema, UNDER_A_HEADING)

    assert outcome.data == {
        "riwayat": [{"__reason__": "pindah", "institusi": "SMA 1", "tahun": 2010}]
    }


def test_a_column_called_reason_does_not_become_the_reason_of_its_neighbours():
    rows = [
        [(0.08, "No"), (0.2, "Barang"), (0.5, "Qty"), (0.7, "Reason")],
        [(0.08, "1"), (0.2, "Pensil"), (0.5, "2"), (0.7, "rusak")],
        [(0.08, "2"), (0.2, "Buku"), (0.5, "5"), (0.7, "hilang")],
        [(0.08, "3"), (0.2, "Pena"), (0.7, "habis")],
    ]
    schema = {"items": [{"barang": "string", "qty": "int", "__reason__": "string"}]}
    outcome = read(schema, page_of(rows))

    assert outcome.data["items"][2] == {"barang": "Pena", "qty": None, "__reason__": "habis"}
    blank = outcome.results["items[2].qty"]
    assert (blank.status, blank.reason) == ("not_found", "empty_cell")


def test_a_field_missing_from_a_record_under_a_heading_still_says_why():
    schema = {"riwayat": [{"institusi": "string", "tahun": "int", "jurusan": "string"}]}
    outcome = read(schema, UNDER_A_HEADING)

    assert outcome.results["riwayat[0].jurusan"].reason == "not_in_record"


# --- an item with nothing to read into --------------------------------------------------------


@pytest.mark.parametrize(
    "item",
    [
        {"daftar": ["string"]},  # only a list inside
        {"daftar": ["string"], "lain": [{"x": "string"}]},
    ],
)
@pytest.mark.parametrize("page", [FORM, UNDER_A_HEADING], ids=["a_form", "a_heading"])
def test_an_item_without_a_field_of_its_own_is_not_an_empty_table(item, page):
    outcome = read({"riwayat": [item]}, page)
    result = outcome.results["riwayat"]

    assert outcome.data == {"riwayat": None}  # no table is not an empty table
    assert (result.status, result.reason) == ("not_found", "unsupported_item_structure")


def test_an_item_of_nested_objects_only_does_not_crash_the_search_under_a_heading():
    outcome = read({"riwayat": [{"lahir": {"tanggal": "date"}}]}, UNDER_A_HEADING)
    result = outcome.results["riwayat"]

    assert outcome.data == {"riwayat": None}
    assert (result.status, result.reason) == ("not_found", "no_table_found")


def test_an_item_of_nested_objects_only_is_still_read_from_a_table():
    rows = [
        [(0.08, "Nama"), (0.4, "Tanggal Lahir")],
        [(0.08, "ANDI"), (0.4, "14 Maret 1990")],
        [(0.08, "BUDI"), (0.4, "2 Mei 1991")],
    ]
    schema = {"anggota": [{"orang": {"nama": "string"}, "lahir": {"tanggal": "date"}}]}
    outcome = read(schema, page_of(rows))

    assert outcome.data == {
        "anggota": [
            {"orang": {"nama": "ANDI"}, "lahir": {"tanggal": "1990-03-14"}},
            {"orang": {"nama": "BUDI"}, "lahir": {"tanggal": "1991-05-02"}},
        ]
    }


# --- two fields of an item that one column would have to serve --------------------------------


@pytest.mark.parametrize(
    "item",
    [
        {"lahir_tanggal": "string", "lahir": {"tanggal": "date"}},
        {"a": {"b_c": "string"}, "a_b": {"c": "string"}},
        {"x": {"y": {"z": "int"}}, "x_y_z": "int"},
    ],
)
def test_item_fields_that_flatten_to_one_column_name_are_refused(item):
    with pytest.raises(InvalidSchemaError) as caught:
        parse_schema(json.dumps({"items": [item]}), LIMITS)

    assert caught.value.details == {"reason": "item_name_collision", "path": "items[]"}


def test_the_same_names_outside_an_array_are_two_fields_and_fine():
    spec = parse_schema(
        json.dumps({"lahir_tanggal": "string", "lahir": {"tanggal": "date"}}), LIMITS
    )

    assert spec.field_count == 3
