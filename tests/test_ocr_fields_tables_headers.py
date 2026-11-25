"""What is a header, and what only has words in it that a header has.

A header is a row of *titles*: cells that name the columns under them. Three things that are not one
were taken for one, and a table found twice is a table not found (`several_tables`):

* `Total Liters  284.79` under the table - a total names `total` and `liters` in one breath;
* `Bulan pertama adalah masa tenggang tanpa cicilan.` - a sentence with two of the item's words in
  it, five words apart;

and one that is a header was not taken for one: a column titled `Batch No.` for the field `batch`,
`Date Given` for `date`, `Dose` for `vaccine.dose`. A title that says a little more or a little less
than the field's name, in a row that already has a title that is plainly one, is that field's.
"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))


def read(pages, schema, name):
    spec = parse_schema(json.dumps(schema), LIMITS)
    built = [page_of(rows, number=i + 1, confidence=0.97) for i, rows in enumerate(pages)]
    out = FieldEngine(glyph_mode="off").run(
        DocumentModel.from_pages(built), spec, Options(), languages=("ind", "eng")
    )

    return out.data[name], out


LOG = {
    "refuels": [
        {"date": {"type": "date", "format": "DD-MM-YYYY"}, "liters": "decimal", "total": "decimal"}
    ]
}
LOG_HEADER = [(0.06, "Date"), (0.40, "Liters"), (0.70, "Total")]


def test_a_total_row_that_names_two_of_the_fields_is_not_a_second_table():
    rows, out = read(
        [
            [
                LOG_HEADER,
                [(0.06, "02-10-2026"), (0.40, "54,69"), (0.70, "716.439,00")],
                [(0.06, "04-10-2026"), (0.40, "54,02"), (0.70, "707.662,00")],
            ],
            [[(0.06, "Total Liters"), (0.40, "108,71")]],
        ],
        LOG,
        "refuels",
    )

    assert len(rows) == 2
    assert out.results["refuels"].status == "extracted"


def test_a_sentence_with_two_of_the_fields_words_far_apart_is_not_a_header():
    schedule = {"jadwal": [{"bulan": "string", "cicilan": "string", "sisa": "string"}]}
    rows, out = read(
        [
            [
                [(0.06, "Bulan"), (0.50, "Cicilan"), (0.80, "Sisa")],
                [(0.06, "November"), (0.50, "-"), (0.80, "4.000")],
                [(0.06, "Desember"), (0.50, "1.000"), (0.80, "3.000")],
                [(0.06, "Bulan pertama tanpa cicilan")],
            ]
        ],
        schedule,
        "jadwal",
    )

    assert [r["bulan"] for r in rows] == ["November", "Desember"]
    assert out.results["jadwal"].reason != "several_tables"


VACCINES = {
    "doses": [
        {
            "vaccine": {"name": "string", "dose": "int"},
            "shot": {"date": {"type": "date", "format": "DD/MM/YYYY"}},
            "batch": "string",
            "site": "string",
        }
    ]
}
VACCINE_HEADER = [
    (0.06, "Vaccine"),
    (0.36, "Dose"),
    (0.46, "Date Given"),
    (0.66, "Batch No."),
    (0.84, "Site"),
]


def test_titles_that_say_a_little_more_or_less_than_the_field_are_the_fields():
    rows, _ = read(
        [
            [
                VACCINE_HEADER,
                [(0.06, "BCG"), (0.36, "1"), (0.46, "06/05/2024"), (0.66, "BN-8"), (0.84, "Arm")],
                [(0.06, "Polio"), (0.36, "2"), (0.46, "14/06/2024"), (0.66, "BN-9"), (0.84, "Leg")],
            ]
        ],
        VACCINES,
        "doses",
    )

    assert rows[0] == {
        "vaccine": {"name": "BCG", "dose": 1},
        "shot": {"date": "2024-05-06"},
        "batch": "BN-8",
        "site": "Arm",
    }
    assert rows[1]["vaccine"] == {"name": "Polio", "dose": 2}


def test_a_row_of_partial_titles_with_no_plain_title_among_them_is_not_a_header():
    # `Vaccine` is a part of `vaccine.name` and of `vaccine.dose`, `Shot` of three fields: neither
    # is plainly a title, and a title two fields want equally is given to neither
    rows, out = read(
        [[[(0.06, "Vaccine"), (0.40, "Shot")], [(0.06, "BCG"), (0.40, "06/05/2024")]]],
        VACCINES,
        "doses",
    )

    assert rows is None
    assert out.results["doses"].reason == "no_table_found"


def test_a_column_of_a_nested_object_is_titled_by_its_own_name_alone():
    # `dose`, `batch` and `site` are `vaccine.dose`, `shot.batch`, `shot.site`: nothing on the page
    # says `shot`, and a title that is a field's own name is plainly its title
    schema = {
        "doses": [
            {
                "vaccine": {"name": "string", "dose": "int"},
                "shot": {"batch": "string", "site": "string"},
            }
        ]
    }
    rows, _ = read(
        [
            [
                [(0.06, "Vaccine"), (0.36, "Dose"), (0.50, "Batch"), (0.76, "Site")],
                [(0.06, "BCG"), (0.36, "1"), (0.50, "BN-8"), (0.76, "Arm")],
                [(0.06, "Polio"), (0.36, "2"), (0.50, "BN-9"), (0.76, "Leg")],
            ]
        ],
        schema,
        "doses",
    )

    assert rows[1] == {
        "vaccine": {"name": "Polio", "dose": 2},
        "shot": {"batch": "BN-9", "site": "Leg"},
    }


SHIFTS = {
    "shift": [{"shift": "string", "tunai": "decimal", "total": "decimal", "selisih": "decimal"}]
}


def test_a_label_with_an_amount_beside_it_is_not_a_header_whatever_the_label_names():
    # `Total Tunai` names two of the fields, and has an amount in the next cell: a sum, not titles
    rows, out = read(
        [
            [
                [(0.06, "Shift"), (0.30, "Tunai"), (0.52, "Total"), (0.76, "Selisih")],
                [(0.06, "Pagi"), (0.30, "12.450.000,00"), (0.52, "20.750.000,00"), (0.76, "0,00")],
                [
                    (0.06, "Siang"),
                    (0.30, "15.100.000,00"),
                    (0.52, "26.350.000,00"),
                    (0.76, "-25.000,00"),
                ],
                [(0.06, "Total Tunai"), (0.52, "27.550.000,00")],
            ]
        ],
        SHIFTS,
        "shift",
    )

    assert [r["shift"] for r in rows] == ["Pagi", "Siang"]
    assert out.results["shift"].status == "extracted"


def test_a_year_is_a_title_and_not_an_amount():
    schema = {
        "rows": [
            {
                "item": "string",
                "a": {"type": "string", "aliases": ["2023"]},
                "b": {"type": "string", "aliases": ["2024"]},
            }
        ]
    }
    rows, _ = read(
        [
            [
                [(0.06, "Item"), (0.40, "2023"), (0.70, "2024")],
                [(0.06, "Sales"), (0.40, "10"), (0.70, "12")],
            ]
        ],
        schema,
        "rows",
    )

    assert rows is not None  # a four-digit year in a header row does not make it a sum


PLAIN = {
    "aset": [{"kode": "string", "nama": "string", "tgl_perolehan": "date", "nilai": "decimal"}]
}


def test_the_second_line_of_a_header_is_not_a_second_table():
    from tests.test_ocr_fields_tables_lines import page_at

    page = page_at(
        [
            (0.100, [(0.06, "Kode"), (0.20, "Nama Aset"), (0.50, "Tgl."), (0.72, "Nilai")]),
            (0.121, [(0.20, "Aset"), (0.50, "Perolehan"), (0.72, "Perolehan (Rp)")]),
            (
                0.160,
                [
                    (0.06, "AST-1"),
                    (0.20, "Laptop Lenovo"),
                    (0.50, "14/03/2019"),
                    (0.72, "15.750.000,00"),
                ],
            ),
            (
                0.200,
                [
                    (0.06, "AST-2"),
                    (0.20, "Meja kerja"),
                    (0.50, "21/03/2019"),
                    (0.72, "3.250.000,00"),
                ],
            ),
            (
                0.240,
                [(0.06, "AST-3"), (0.20, "AC split"), (0.50, "15/07/2020"), (0.72, "6.900.000,00")],
            ),
        ]
    )
    spec = parse_schema(json.dumps(PLAIN), LIMITS)
    out = FieldEngine(glyph_mode="off").run(
        DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng")
    )

    assert out.results["aset"].reason != "several_tables"
    assert [r["kode"] for r in out.data["aset"]] == ["AST-1", "AST-2", "AST-3"]
    assert out.data["aset"][1]["nilai"] == "3250000.00"


def test_a_line_directly_under_a_header_that_titles_other_columns_is_not_another_table():
    from tests.test_ocr_fields_tables_lines import page_at

    swapped = {"rows": [{"kode": "string", "nama": "string", "nilai": "string"}]}
    page = page_at(
        [
            (0.100, [(0.06, "Kode"), (0.30, "Nama"), (0.70, "Nilai")]),
            (0.121, [(0.30, "Nilai"), (0.70, "Nama")]),
            (0.160, [(0.06, "A-1"), (0.30, "Baut"), (0.70, "10")]),
            (0.200, [(0.06, "A-2"), (0.30, "Mur"), (0.70, "12")]),
        ]
    )
    spec = parse_schema(json.dumps(swapped), LIMITS)
    out = FieldEngine(glyph_mode="off").run(
        DocumentModel.from_pages([page]), spec, Options(), languages=("ind", "eng")
    )

    assert out.results["rows"].reason != "several_tables"
