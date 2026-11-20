"""A cell of a table is shown to belong to its row and its column before it is a value.

Every cell the engine reads out of a table remembers where it came from - which table, which
record, which column, which page, which spans - and is checked against that before it is accepted:
the spans have to stand on the lines the record was made from, and under the column's title or
within reach of it. A cell assigned by a mistake (a neighbour's number, a note's word) is not
accepted: it is `ambiguous`, null in the data, with the text it was and the reason it was held.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields import tables
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
ROSTER = {"peserta": [{"nama": "string", "instansi": "string"}]}
HEADER = [(0.06, "Nama"), (0.50, "Instansi")]
ROWS = [
    HEADER,
    [(0.06, "Novi Utomo"), (0.50, "Dinas Pendidikan")],
    [(0.50, "kota Kediri")],
    [(0.06, "Rangga Wardhana"), (0.50, "PT Samudra")],
]


def run(rows=ROWS):
    spec = parse_schema(json.dumps(ROSTER), LIMITS)
    page = page_of(rows, confidence=0.97)

    return FieldEngine(glyph_mode="off").run(
        DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng")
    )


def test_every_cell_remembers_its_table_record_column_and_page():
    out = run()

    first = out.provenance["peserta[0].nama"]
    assert first["column"] == "nama" and first["record"] == 0 and first["page"] == 1
    assert out.provenance["peserta[1].instansi"]["record"] == 1
    assert out.provenance["peserta[1].nama"]["table"] == first["table"]


def test_a_wrapped_cell_remembers_every_line_it_was_made_of():
    out = run()

    assert len(out.provenance["peserta[0].instansi"]["refs"]) == 2
    assert out.data["peserta"][0]["instansi"] == "Dinas Pendidikan kota Kediri"


def test_an_empty_cell_has_no_provenance_because_it_has_no_value():
    out = run(
        [
            HEADER,
            [(0.06, "Novi Utomo")],
            [(0.06, "Rangga Wardhana"), (0.50, "PT Samudra")],
        ]
    )

    assert "peserta[0].instansi" not in out.provenance
    assert out.results["peserta[0].instansi"].reason == "empty_cell"


def test_a_cell_that_is_not_on_the_lines_of_its_record_is_held_for_a_person(monkeypatch):
    original = tables._records

    def misplaced(*args, **kwargs):
        records = original(*args, **kwargs)
        for record in records:  # every record claims it was read from a page that is not there
            record.lines[:] = [(9, 0.0, 1.0)]

        return records

    monkeypatch.setattr(tables, "_records", misplaced)
    out = run()

    assert out.data["peserta"][0] == {"nama": None, "instansi": None}
    result = out.results["peserta[0].nama"]
    assert result.status == "ambiguous" and result.reason == "cell_outside_its_record"
    assert result.source_text == "Novi Utomo"  # what was read is there to be looked at
    assert "peserta[0].nama" not in out.provenance


def test_a_cell_far_from_its_column_is_not_proved_to_be_of_it():
    out = run()
    st = type("St", (), {"doc": DocumentModel.from_pages([page_of(ROWS, confidence=0.97)])})()
    ref = out.provenance["peserta[0].instansi"]["refs"][0]
    proof = tables._Proof("1:0", 0, ((1, 0.0, 1.0),), {})
    far = tables.Column(None, 0.0, 0.02)
    near = tables.Column(None, 0.48, 0.60)

    assert tables._unproven([ref], far, proof, st) == "cell_outside_its_column"
    assert tables._unproven([ref], near, proof, st) is None


@pytest.mark.parametrize("what", ["nothing", "nowhere"])
def test_a_cell_whose_evidence_is_gone_is_not_a_value(what):
    out = run()
    st = type("St", (), {"doc": DocumentModel.from_pages([page_of(ROWS, confidence=0.97)])})()
    proof = tables._Proof("1:0", 0, ((1, 0.0, 1.0),), {})
    ref = out.provenance["peserta[0].nama"]["refs"][0]
    gone = type(ref)(ref.page, 99, 0, 5) if what == "nowhere" else ref

    assert tables._unproven([gone], None, proof, st) == (
        "cell_evidence_missing" if what == "nowhere" else None
    )
