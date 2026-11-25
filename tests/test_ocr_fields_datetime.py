"""`datetime` fields: read with their time, from the text that has both - and never guessed.

A date is cut out of what stands around it (`Jakarta, 14 Maret 2026`), and the evidence is the
date alone. A datetime used to be cut the same way, so its evidence lost the time and the check
that re-derives every value from its evidence refused all of them: no datetime was ever
returned. And where one slipped through, the time was whatever looked like one first: the start
of a range, an amount.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.normalize import Context, ValueRejected, normalize, to_json
from app.services.ocr.fields.schema import FieldSpec, Limits, Options, parse_schema
from tests import ocr_samples as samples
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client
from tests.ocr_layouts import form, page_of
from tests.test_ocr_fields_api import URL, reader_for

LIMITS = Limits.from_settings(Settings(_env_file=None))


def read(schema: dict, *pages, options: Options | None = None):
    spec = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages(list(pages))

    return FieldEngine().run(doc, spec, options or Options())


def value_of(text: str, **extra) -> str:
    field = FieldSpec(name="f", path="f", type="datetime", **extra)

    return to_json(field, normalize(field, text, Context()).value)


def rejected(text: str, **extra) -> str:
    with pytest.raises(ValueRejected) as caught:
        normalize(FieldSpec(name="f", path="f", type="datetime", **extra), text, Context())

    return caught.value.reason


# --- what a time is, and is not ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "iso"),
    [
        ("14 Maret 2026 10:30", "2026-03-14T10:30:00"),
        ("14 Maret 2026, 10:30", "2026-03-14T10:30:00"),
        ("14 Maret 2026 pukul 10.30 WIB", "2026-03-14T10:30:00+07:00"),
        ("14 Maret 2026 jam 10:30", "2026-03-14T10:30:00"),
        ("14/03/2026 - 10:30", "2026-03-14T10:30:00"),
        ("2026-03-14 at 10:30:05", "2026-03-14T10:30:05"),
        ("10:30 14 Maret 2026", "2026-03-14T10:30:00"),
        ("10:30 WIB, 14 Maret 2026", "2026-03-14T10:30:00+07:00"),
        ("Jakarta, 14 Maret 2026 10:30.", "2026-03-14T10:30:00"),
        # `AM` in a word is not a meridiem: Ambon is a place, and 13:30 is half past one
        ("14 Maret 2026 13:30 Ambon", "2026-03-14T13:30:00"),
        ("14 Maret 2026 12:30 Ambon", "2026-03-14T12:30:00"),
        ("14 Maret 2026 12:30 AM", "2026-03-14T00:30:00"),
        # an offset belongs to the time it follows; in a full timestamp a minus is one too
        ("14 Maret 2026 10:30 +07:00", "2026-03-14T10:30:00+07:00"),
        ("2026-03-14T10:30-05:00", "2026-03-14T10:30:00-05:00"),
        ("2026-03-14 10:30:00-05:00", "2026-03-14T10:30:00-05:00"),
    ],
)
def test_a_time_next_to_its_date_is_read(text, iso):
    assert value_of(text) == iso


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        # two times: the start of a range is not "the" time
        ("14 Maret 2026 08:00 - 17:00", "multiple_times"),
        ("14 Maret 2026 08:00-17:00", "multiple_times"),
        ("08:00 14 Maret 2026 17:00", "multiple_times"),
        # something that only looks like a time, away from the date: an amount, a number
        ("14/03/2026 Rp 10.50", "time_not_next_to_date"),
        ("14/03/2026 No. 12.34", "time_not_next_to_date"),
        ("14 Maret 2026 di Jakarta, total 12.50", "time_not_next_to_date"),
        ("14 Maret 2026", "no_time"),
        ("14 Maret 2026 25:00", "invalid_time"),
        ("14 Maret 2026 13:30 PM", "invalid_time"),
        # a dotted time with seconds has the shape of a date: not decided here
        ("14 Maret 2026 10.30.45", "multiple_dates"),
    ],
)
def test_what_is_not_plainly_the_time_of_that_date_is_refused_with_a_reason(text, reason):
    assert rejected(text) == reason


# --- through the engine -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "iso"),
    [
        ("14 Maret 2026 10:30", "2026-03-14T10:30:00"),
        ("2026-03-14 10:30:00", "2026-03-14T10:30:00"),
        ("14/03/2026 10:30 WIB", "2026-03-14T10:30:00+07:00"),
        ("10:30 14 Maret 2026", "2026-03-14T10:30:00"),
    ],
)
def test_a_datetime_field_is_extracted_with_its_time(written, iso):
    outcome = read({"waktu": "datetime"}, page_of(form(("Waktu", written))))
    result = outcome.results["waktu"]

    assert outcome.data == {"waktu": iso}
    assert (result.status, result.source_text) == ("extracted", written)


def test_the_evidence_of_a_datetime_is_the_date_and_the_time_and_nothing_else():
    outcome = read(
        {"waktu": "datetime"}, page_of(form(("Waktu", "Jakarta, 14 Maret 2026 10:30 WIB (hadir)")))
    )
    result = outcome.results["waktu"]

    assert outcome.data == {"waktu": "2026-03-14T10:30:00+07:00"}
    assert result.source_text == "14 Maret 2026 10:30 WIB"


def test_a_field_s_own_date_order_is_used_to_find_its_date():
    # with the format the date is plain; the request says nothing about the order
    schema = {
        "waktu": {"type": "datetime", "format": "DD/MM/YYYY"},
        "tanggal": {"type": "date", "format": "MM/DD/YYYY"},
    }
    outcome = read(
        schema, page_of(form(("Waktu", "03/04/2026 10:30"), ("Tanggal", "Bandung, 03/04/2026")))
    )

    assert outcome.data == {"waktu": "2026-04-03T10:30:00", "tanggal": "2026-03-04"}
    assert outcome.results["waktu"].source_text == "03/04/2026 10:30"
    assert outcome.results["tanggal"].source_text == "03/04/2026"


@pytest.mark.parametrize(
    ("written", "reason"),
    [
        ("03/04/2026 08:00 - 17:00", "multiple_times"),
        ("03/04/2026 Rp 10.50", "time_not_next_to_date"),
    ],
)
def test_a_guessed_time_is_null_with_a_reason_even_where_a_datetime_used_to_get_through(
    written, reason
):
    schema = {"waktu": {"type": "datetime", "format": "DD/MM/YYYY"}}
    outcome = read(schema, page_of(form(("Waktu", written))))
    result = outcome.results["waktu"]

    assert outcome.data == {"waktu": None}
    assert (result.status, result.reason) == ("invalid", reason)


def test_datetimes_in_the_cells_of_a_table_are_read_row_by_row():
    rows = [
        [(0.08, "No"), (0.2, "Waktu"), (0.6, "Nama")],
        [(0.08, "1"), (0.2, "2026-03-14 10:30"), (0.6, "ANDI")],
        [(0.08, "2"), (0.2, "2026-03-15 11:00"), (0.6, "BUDI")],
        [(0.08, "3"), (0.2, "2026-03-16"), (0.6, "CITRA")],
    ]
    outcome = read({"items": [{"waktu": "datetime", "nama": "string"}]}, page_of(rows))

    assert outcome.data == {
        "items": [
            {"waktu": "2026-03-14T10:30:00", "nama": "ANDI"},
            {"waktu": "2026-03-15T11:00:00", "nama": "BUDI"},
            {"waktu": None, "nama": "CITRA"},
        ]
    }
    assert outcome.results["items[2].waktu"].reason == "no_time"


# --- over HTTP --------------------------------------------------------------------------------


def test_a_datetime_comes_back_over_http_as_an_iso_string_with_its_offset(ocr_settings):
    rows = form(("Waktu Kedatangan", "14 Maret 2026 10:30 WIB"), ("Jam Kerja", "08:00 - 17:00"))
    schema = {"waktu_kedatangan": "datetime", "jam_kerja": "datetime"}

    with make_ocr_client(ocr_settings, FakeOcrEngine(reader_for(rows))) as client:
        response = client.post(
            URL,
            files={
                "file": ("doc", samples.png(samples.render_text(["x"])), "application/octet-stream")
            },
            data={"schema": json.dumps(schema)},
        )
    body = response.json()

    assert response.status_code == 200
    assert body["data"] == {"waktu_kedatangan": "2026-03-14T10:30:00+07:00", "jam_kerja": None}
    arrival = body["meta"]["field_results"]["waktu_kedatangan"]
    assert (arrival["status"], arrival["source_text"]) == ("extracted", "14 Maret 2026 10:30 WIB")
    assert body["meta"]["field_results"]["jam_kerja"]["status"] == "invalid"
