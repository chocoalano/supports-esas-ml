"""What the document's own figures say about its number notation - and what they do not.

`12,500` is twelve thousand five hundred in one notation and twelve and a half in the other, and
is refused unless something settles it. The weakest thing that may is the document itself: a
figure on the page that can only be read one way. An identifier is not such a figure. A tax
number (`01.234.567.8-901.000`), an IP address, a telephone number and a list of room numbers
have dots and commas in them and say nothing about how the page writes an amount - but each of
them used to settle it, and `12,500` beside a tax number came back as 12.5.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine, _infer_style
from app.services.ocr.fields.schema import Limits, Options, parse_schema
from tests.ocr_layouts import form, page_of

LIMITS = Limits.from_settings(Settings(_env_file=None))


def read(schema: dict, *pairs: tuple[str, str]):
    spec = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages([page_of(form(*pairs))])

    return FieldEngine().run(doc, spec, Options())


def style_of(*lines: str) -> str | None:
    return _infer_style(DocumentModel.from_pages([page_of([[(0.08, line)] for line in lines])]))


@pytest.mark.parametrize(
    "identifier",
    [
        ("NPWP", "01.234.567.8-901.000"),
        ("Server", "192.168.100.1"),
        ("Versi", "10.123.456"),
        ("Telepon", "555.123.456"),
        ("Rekening", "123.456.789.012"),
        ("Kode Pos", "40.123"),
        ("Tanggal", "14.03.2026"),
    ],
)
def test_an_identifier_with_dots_does_not_settle_how_an_amount_is_read(identifier):
    outcome = read({"total": "decimal"}, identifier, ("Total", "12,500"))
    result = outcome.results["total"]

    assert outcome.data == {"total": None}
    assert (result.status, result.reason) == ("invalid", "ambiguous_number_format")


@pytest.mark.parametrize(
    "identifier", [("Kamar", "101,102,103"), ("Kode", "100,200,300,400"), ("Seri", "1,234,567")]
)
def test_a_list_of_codes_with_commas_does_not_settle_it_either(identifier):
    outcome = read({"total": "decimal"}, identifier, ("Total", "12.500"))
    result = outcome.results["total"]

    assert outcome.data == {"total": None}
    assert (result.status, result.reason) == ("invalid", "ambiguous_number_format")


@pytest.mark.parametrize(
    ("evidence", "written", "expected"),
    [
        # thousands in one separator and a decimal part in the other: only one way to read it
        ("1.234.567,89", "12.500", "12500.00"),
        ("12.500,00", "1.250", "1250.00"),
        ("1,234,567.89", "12,500", "12500.00"),
        ("12,500.00", "1,250", "1250.00"),
        # a figure marked as money and grouped more than once
        ("Rp 1.500.000", "12.500", "12500.00"),
        ("Rp1.500.000,-", "12.500", "12500.00"),
        ("USD 1,500,000", "12,500", "12500.00"),
        ("$ 2,400,000", "12,500", "12500.00"),
    ],
)
def test_a_figure_that_is_plainly_an_amount_does_settle_it(evidence, written, expected):
    outcome = read({"total": "decimal"}, ("Keterangan", evidence), ("Total", written))

    assert outcome.data == {"total": expected}


def test_the_documents_notation_is_only_what_its_amounts_agree_on():
    assert style_of("Total 1.234.567,89", "Pajak 123.456,70") == "id"
    assert style_of("Total 1,234,567.89") == "en"
    assert style_of("Total 1.234.567,89", "Total 1,234,567.89") is None  # it contradicts itself
    assert style_of("NPWP 01.234.567.8-901.000", "IP 192.168.1.10", "Kamar 101,102,103") is None
    assert style_of("Jumlah 1.500.000") is None  # grouped, unmarked: a figure or an identifier
    assert style_of("Rp 12.500") is None  # one separator: the very case that is being asked
    assert style_of("No. 1.234.567,89-A", "ref:1.234.567,89") is None  # a piece of a code
    assert style_of("Harga 1.234.567,89.", "(Rp 2.500.000)") == "id"  # sentence punctuation
