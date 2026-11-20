"""Labels as forms write them: in two languages, with a rate in them, under a heading, in a grid.

None of this is about one document. A label is what a reader takes it for, and a reader knows that

* `Company / Instansi` is one label said twice, and either half names the field;
* `Service 5%` names the service charge, and the 5% is its rate, not part of its name;
* `Name` under `FROM` is the sender's, and under `TO` the receiver's - the field's own name
  (`sender_name`) says which, and the heading above the label says it is that one;
* a row of capitals with a row of values under it is a grid: the word to the right of a label is
  the next label, not its value;
* `For the Company`, with `Signature:`, `Name:` and `Title:` under it, heads a block - it is not
  a label whose value is whatever stands beside it.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))


def read(rows, schema):
    spec = parse_schema(json.dumps(schema), LIMITS)
    page = page_of(rows, confidence=0.97)

    return (
        FieldEngine(glyph_mode="off")
        .run(DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng"))
        .data
    )


def test_either_half_of_a_two_language_label_names_the_field():
    out = read(
        [
            [(0.08, "Ticket No. / No. Tiket"), (0.50, "#T-85G25")],
            [(0.08, "Attendee / Peserta"), (0.50, "Nanda Effendi")],
            [(0.08, "Company / Instansi"), (0.50, "CV Lentera Karya")],
        ],
        {"ticket_number": "string", "attendee": "string", "company": "string"},
    )

    assert out == {
        "ticket_number": "#T-85G25",
        "attendee": "Nanda Effendi",
        "company": "CV Lentera Karya",
    }


def test_a_rate_in_a_label_is_not_part_of_its_name():
    out = read(
        [
            [(0.50, "Subtotal"), (0.80, "210.000,00")],
            [(0.50, "Service 5%"), (0.80, "10.500,00")],
            [(0.50, "PB1 (10%)"), (0.80, "22.050,00")],
        ],
        {"service": "decimal", "pb1": "decimal"},
    )

    assert out == {"service": "10500.00", "pb1": "22050.00"}


def test_the_heading_above_a_label_says_whose_it_is():
    rows = [
        [(0.06, "FROM"), (0.52, "TO")],
        [(0.06, "Name: Dedi Hartono"), (0.52, "Name: Gita Darmawan")],
        [(0.06, "Phone: (021) 186-4745"), (0.52, "Phone: +62 895-3251-1648")],
    ]
    out = read(
        rows,
        {
            "sender_name": "string",
            "receiver_name": "string",
            "sender_phone": "string",
            "receiver_phone": "string",
        },
    )

    assert out == {
        "sender_name": "Dedi Hartono",
        "receiver_name": "Gita Darmawan",
        "sender_phone": "(021) 186-4745",
        "receiver_phone": "+62 895-3251-1648",
    }


def test_a_name_under_the_wrong_heading_is_nobodys():
    # `Name` under SUPPLIER is the supplier's; nothing here says it is the customer's
    out = read(
        [
            [(0.06, "SUPPLIER")],
            [(0.06, "Name: PT Maju Jaya")],
        ],
        {"customer_name": "string"},
    )

    assert out == {"customer_name": None}


def test_the_word_after_a_label_in_a_row_of_labels_is_not_its_value():
    out = read(
        [
            [(0.06, "SEAT"), (0.40, "BOARDING TIME"), (0.72, "SEO")],
            [(0.06, "6E"), (0.40, "09:50"), (0.72, "005")],
        ],
        {"seat": "string", "boarding_time": "string"},
    )

    assert out == {"seat": "6E", "boarding_time": "09:50"}


def test_a_label_over_a_block_of_labelled_lines_is_a_heading_and_not_a_label():
    out = read(
        [
            [(0.06, "For the Company"), (0.55, "The Employee")],
            [(0.06, "Signature: ______"), (0.55, "Signature: ______")],
            [(0.06, "Name: Farhan Firmansyah"), (0.55, "Name: Mario Sihombing")],
        ],
        {"company": "string"},
    )

    assert out == {"company": None}


def test_a_label_and_its_value_in_a_form_without_colons_are_still_a_pair():
    out = read(
        [
            [(0.08, "Nama"), (0.40, "Budi Santoso")],
            [(0.08, "Alamat"), (0.40, "Jl. Merdeka 5")],
        ],
        {"nama": "string", "alamat": "string"},
    )

    assert out == {"nama": "Budi Santoso", "alamat": "Jl. Merdeka 5"}


def test_a_label_whose_value_follows_a_colon_is_not_a_heading_whatever_is_under_it():
    # the value is `: Gedung Utama` - a separator leads it, so it is a value - and the lines under
    # the label are labelled lines of the same form, not a block this label is the title of
    out = read(
        [
            [(0.06, "Lokasi"), (0.24, ": Gedung Utama, Lantai 2")],
            [(0.06, "Tanggal Inspeksi : 24 Oktober 2026")],
            [(0.06, "Petugas : Budi")],
        ],
        {"lokasi": "string"},
    )

    assert out == {"lokasi": "Gedung Utama, Lantai 2"}


def test_one_labelled_line_under_a_label_does_not_make_it_a_heading():
    out = read(
        [
            [(0.06, "Lokasi"), (0.40, "Gedung Utama")],
            [(0.06, "Petugas : Budi")],
        ],
        {"lokasi": "string"},
    )

    assert out == {"lokasi": "Gedung Utama"}


def test_a_label_and_its_value_set_apart_by_a_dash_in_one_run_of_text():
    out = read(
        [
            [(0.08, "Kode Booking - KR7425QT")],
            [(0.08, "Pemesan - Bima Nasution")],
            [(0.08, "Rute - Batam - Tanjung Pinang")],
        ],
        {"kode_booking": "string", "pemesan": "string", "rute": "string"},
    )

    # the first dash separates; the dash inside the value is the value's own
    assert out == {
        "kode_booking": "KR7425QT",
        "pemesan": "Bima Nasution",
        "rute": "Batam - Tanjung Pinang",
    }


def test_a_dash_only_separates_when_what_is_before_it_names_a_field():
    # nothing asked for is called `Batam`: this is a route, not a labelled value
    out = read([[(0.08, "Batam - Tanjung Pinang")]], {"kota": "string"})

    assert out == {"kota": None}


def test_a_colon_label_keeps_a_dash_in_its_value_as_it_always_did():
    out = read([[(0.08, "Rute : Batam - Tanjung Pinang")]], {"rute": "string"})

    assert out == {"rute": "Batam - Tanjung Pinang"}


def test_a_label_followed_by_leaders_the_engine_turned_into_noise_is_still_the_label():
    out = read(
        [[(0.08, "Tanggal ....eeesssssscscsss"), (0.40, "23 Agustus 2026")]],
        {"tanggal": {"type": "date", "format": "DD/MM/YYYY"}},
    )

    assert out == {"tanggal": "2026-08-23"}
