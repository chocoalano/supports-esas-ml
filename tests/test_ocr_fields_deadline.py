"""The processing deadline is asked about *inside* matching, not only between two fields.

Matching one field against a long document, or scanning the document before the first field, is
many small units of work. The deadline (and the check for a client that has left) used to be
asked once per schema field, so one field against thousands of labels ran for minutes past it.
Here the document is small and the deadline is a stand-in that fires on its n-th question: if a
stage does not ask, it does not fire.
"""

from __future__ import annotations

import json
import time

import pytest

from app.core.config import Settings
from app.core.errors import ProcessingTimeoutError
from app.services.ocr.fields import matcher as matcher_module
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from app.services.ocr.lifecycle import Deadline
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))
ROWS = 24


class FiresAt:
    """Stands where `Deadline` does: time is up at the n-th checkpoint."""

    def __init__(self, n: int | None = None) -> None:
        self.n = n
        self.asked = 0

    def checkpoint(self) -> None:
        self.asked += 1
        if self.n is not None and self.asked >= self.n:
            raise ProcessingTimeoutError("time is up", details={"deadline_seconds": 0})


def run(schema: dict, rows, deadline, **engine):
    spec = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages([page_of(rows, pitch=0.03)])

    return FieldEngine(**engine).run(doc, spec, Options(semantic="off"), deadline=deadline)


def tall(rows):
    """`rows` as a page that fits: the layout helper puts 0.03 of the page between two rows."""
    assert len(rows) <= 30
    return rows


STAGES = {
    # one field, and a label of it on every line: the field's candidates
    "labels_of_one_field": (
        {"nama": "string"},
        tall(form(*[("Nama", f"ORANG {i}") for i in range(ROWS)])),
    ),
    # `kata - nilai` lines that name no field: scanned before the first field is looked at
    "dash_labels_before_the_first_field": (
        {"nama": "string"},
        tall([[(0.08, f"kata{i} - nilai")] for i in range(ROWS)]),
    ),
    # a number in a sentence, a line at a time
    "sentences": (
        {"total": "decimal"},
        tall([[(0.08, f"catatan nomor {i} tanpa angka di belakang")] for i in range(ROWS)]),
    ),
    # no label names the field: every word of the page against its pattern
    "page_wide_pattern": (
        {"kode": {"type": "string", "pattern": r"[A-Z]{3}-\d{6}"}},
        tall([[(0.08, f"baris {i}")] for i in range(ROWS)]),
    ),
    # no header anywhere: every row is asked whether it is one
    "looking_for_a_table": (
        {"items": [{"barang": "string", "qty": "int"}]},
        tall([[(0.08, f"kalimat biasa {i}"), (0.5, "lagi")] for i in range(ROWS)]),
    ),
    # a header and rows under it
    "rows_of_a_table": (
        {"items": [{"barang": "string", "qty": "int"}]},
        tall(
            [
                [(0.08, "Barang"), (0.5, "Qty")],
                *[[(0.08, f"Pensil {i}"), (0.5, str(i + 1))] for i in range(ROWS)],
            ]
        ),
    ),
    # records under a heading, a label at a time
    "records_under_a_heading": (
        {"riwayat": [{"institusi": "string", "tahun": "int"}]},
        tall(
            [
                [(0.08, "Riwayat")],
                *form(*[("Institusi" if i % 2 == 0 else "Tahun", "2010") for i in range(ROWS)]),
            ]
        ),
    ),
}


@pytest.mark.parametrize("stage", list(STAGES))
def test_each_stage_of_matching_asks_about_the_deadline_as_it_goes(stage):
    schema, rows = STAGES[stage]
    quiet = FiresAt()
    run(schema, rows, quiet)

    # one question per line (or row, or label) at the least - not one per field
    assert quiet.asked >= ROWS, (stage, quiet.asked)


@pytest.mark.parametrize("stage", list(STAGES))
def test_a_deadline_that_runs_out_mid_field_stops_the_request_there(stage):
    schema, rows = STAGES[stage]

    with pytest.raises(ProcessingTimeoutError):
        run(schema, rows, FiresAt(ROWS // 2))


def test_the_same_label_text_is_scored_once_however_often_the_page_prints_it(monkeypatch):
    calls = {"n": 0}
    real = matcher_module.similarity

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(matcher_module, "similarity", counted)
    schema = {
        "nama": "string",
        **{f"isian_{i}": {"type": "string", "aliases": [f"kata{i}"]} for i in range(15)},
    }

    def cost(lines: int) -> int:
        calls["n"] = 0
        run(schema, form(*[("Nama", "ANDI")] * lines), None)
        return calls["n"]

    few, many = cost(3), cost(27)

    assert few > 0 and many == few


def test_a_real_deadline_ends_an_adversarial_request_within_a_small_margin():
    # 120 fields x 8 aliases against 600 lines of one label: the shape that held the extraction
    # slot for 80 s of a 30 s deadline. Scaled down: 0.4 s allowed, and it must end soon after.
    names = [f"isian{i}xq" for i in range(119)]
    schema = {
        "nama": "string",
        **{n: {"type": "string", "aliases": [f"{n}{k}zz" for k in range(8)]} for n in names},
    }
    spec = parse_schema(json.dumps(schema), LIMITS)
    pages = [
        page_of(form(*[("Nama", "x")] * 30), number=number + 1, pitch=0.03) for number in range(20)
    ]
    doc = DocumentModel.from_pages(pages)

    started = time.perf_counter()
    try:
        FieldEngine().run(doc, spec, Options(semantic="off"), deadline=Deadline(0.4))
        ended = "finished"
    except ProcessingTimeoutError:
        ended = "timeout"
    took = time.perf_counter() - started

    # either it is now cheap enough to finish, or the deadline stopped it close to its time
    assert took < 0.4 + 1.0, f"{ended} after {took:.2f}s"


def test_what_a_run_remembers_about_label_texts_is_bounded_and_changes_no_answer(monkeypatch):
    schema = {
        "nama": "string",
        "alamat": "string",
        "telepon": "string",
        **{f"isian_{i}": {"type": "string", "aliases": [f"kata{i}"]} for i in range(10)},
    }
    rows = form(*[(f"Label{i}", f"nilai {i}") for i in range(20)], ("Nama", "ANDI"))
    rows += form(("Alamat", "Jl. Mawar 1"), ("Telepon", "0812-3456-7890"))

    remembered = run(schema, rows, None)

    monkeypatch.setattr(matcher_module, "MAX_REMEMBERED", 7)
    seen: list = []
    real_init = matcher_module.Matcher.__init__

    def keep(self, *args, **kwargs):
        seen.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(matcher_module.Matcher, "__init__", keep)
    forgetful = run(schema, rows, None)

    assert forgetful.data == remembered.data
    assert forgetful.data["nama"] == "ANDI" and forgetful.data["telepon"] == "0812-3456-7890"
    (used,) = seen
    for memo in (used._lexical, used._scores, used._missing, used._named):
        assert 0 < len(memo) <= 7
