"""Derived values are exact, or they are not returned - and never an exception.

The arithmetic ran under Python's default decimal context: 28 significant digits. A sum or a
product longer than that came back rounded, with status `derived`; a decimal result of 27 digits
raised `InvalidOperation` while it was being tidied; a chain of products grew without bound until
an integer could not be printed (`ValueError`, 4300 digits) or a float became `inf` - which JSON
writes as `null`, under a status that said the value had been derived.
"""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from app.core.config import Settings
from app.core.errors import InvalidSchemaError
from app.services.ocr.fields.derive import compute
from app.services.ocr.fields.document import DocumentModel
from app.services.ocr.fields.engine import FieldEngine
from app.services.ocr.fields.normalize import (
    MAX_NUMBER_DIGITS,
    Context,
    ValueRejected,
    normalize,
)
from app.services.ocr.fields.schema import Derive, FieldSpec, Limits, Options, parse_schema
from tests import ocr_samples as samples
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client
from tests.ocr_layouts import form, page_of
from tests.test_ocr_fields_api import URL, reader_for

LIMITS = Limits.from_settings(Settings(_env_file=None))


def spec(kind: str) -> FieldSpec:
    return FieldSpec(name="f", path="f", type=kind)


def computed(operation: str, kind: str, *operands):
    names = [f"v{i}" for i in range(len(operands))]
    values = dict(zip(names, operands, strict=True))

    return compute(Derive(operation, tuple(names)), spec(kind), values, None).value


def refused(operation: str, kind: str, *operands) -> str:
    with pytest.raises(ValueRejected) as caught:
        computed(operation, kind, *operands)

    return caught.value.reason


def schema_of(kind: str, operation: str) -> dict:
    return {
        "berat": kind,
        "tinggi": kind,
        "hasil": {
            "type": kind,
            "derive": {"operation": operation, "operands": ["berat", "tinggi"]},
        },
    }


def read(schema: dict, a: str, b: str):
    parsed = parse_schema(json.dumps(schema), LIMITS)
    doc = DocumentModel.from_pages([page_of(form(("Berat", a), ("Tinggi", b)))])

    return FieldEngine().run(doc, parsed, Options())


# --- exact --------------------------------------------------------------------------------------


def test_sums_and_products_longer_than_28_digits_are_exact():
    big = 12345678901234567891

    assert computed("product", "integer", big, big) == big * big  # 39 digits
    assert computed("sum", "integer", 123456789012345678901234567891, 1) == (
        123456789012345678901234567892
    )
    assert computed("difference", "integer", 10**39, 1) == 10**39 - 1
    assert computed("sum", "decimal", Decimal("9" * 27), Decimal("1")) == Decimal("1" + "0" * 27)
    assert computed("product", "decimal", Decimal("9" * 14), Decimal("9" * 14)) == Decimal(
        (10**14 - 1) ** 2
    )
    assert computed("difference", "decimal", Decimal("9" * 30), Decimal("1.25")) == Decimal(
        "9" * 29 + "7.75"
    )


def test_ordinary_arithmetic_is_what_it_was():
    assert computed("product", "decimal", Decimal("123456.78"), Decimal("1234.5678")) == Decimal(
        "152415765.279684"
    )
    assert computed("product", "decimal", 3, Decimal("12500.00")) == Decimal("37500.00")
    assert computed("sum", "decimal", Decimal("1.1"), Decimal("2.2")) == Decimal("3.30")
    assert computed("product", "number", 0.1, 3) == 0.3


# --- or refused, with a reason ------------------------------------------------------------------


def test_a_result_with_more_digits_than_a_number_may_have_is_refused():
    limit = "9" * MAX_NUMBER_DIGITS

    assert refused("product", "integer", int(limit), int(limit)) == "number_too_large"
    assert refused("sum", "integer", int(limit), int(limit)) == "number_too_large"
    assert refused("product", "decimal", Decimal(limit), Decimal("1.5")) == "number_too_large"


def test_a_float_that_cannot_hold_the_figure_is_refused_not_rounded():
    # 17 significant digits fit a float; these do not
    assert refused("product", "number", 12345678901234567, 10) != ""
    assert refused("sum", "number", Decimal("12345678901234567.89"), 0) == "number_not_exact"
    assert refused("product", "number", 1e200, 1e200) in ("number_too_large", "number_not_exact")


def test_a_written_number_that_a_float_cannot_hold_is_refused_too():
    field = FieldSpec(name="f", path="f", type="number")

    assert normalize(field, "0.1", Context()).value == 0.1
    assert normalize(field, "1234567.89", Context()).value == 1234567.89
    for text in ("12345678901234567.89", "9" * 40):
        with pytest.raises(ValueRejected) as caught:
            normalize(field, text, Context())
        assert caught.value.reason == "number_not_exact"


@pytest.mark.parametrize("kind", ["integer", "decimal", "number"])
@pytest.mark.parametrize("operation", ["sum", "difference", "product"])
def test_no_pair_of_operands_makes_the_arithmetic_raise_anything_else(kind, operation):
    edges = [0, 1, -1, 10**39, -(10**39), int("9" * 40), Decimal("0.01"), Decimal("9" * 38 + ".99")]
    if kind == "number":
        edges += [1e308, -1e308, 5e-324, 0.1]

    for a in edges:
        for b in edges:
            try:
                value = computed(operation, kind, a, b)
            except ValueRejected:
                continue
            assert value == value and abs(value) != float("inf")  # never NaN, never infinite


# --- through the engine and over HTTP -----------------------------------------------------------


def test_a_long_sum_is_derived_exactly_through_the_engine():
    outcome = read(schema_of("decimal", "sum"), "9" * 27, "1")

    assert outcome.data["hasil"] == "1" + "0" * 27 + ".00"
    assert outcome.results["hasil"].status == "derived"


def test_a_result_too_long_is_invalid_with_a_reason_and_null():
    outcome = read(schema_of("int", "product"), "9" * 40, "9" * 40)
    result = outcome.results["hasil"]

    assert outcome.data["hasil"] is None
    assert (result.status, result.reason) == ("invalid", "number_too_large")


def test_a_chain_of_products_never_reaches_the_answer_as_infinity():
    schema: dict = {"berat": "number", "tinggi": "number"}
    for level in range(6):
        left = "berat" if level == 0 else f"p{level - 1}"
        right = "tinggi" if level == 0 else f"p{level - 1}"
        schema[f"p{level}"] = {
            "type": "number",
            "derive": {"operation": "product", "operands": [left, right]},
        }
    outcome = read(schema, "1e5", "123456789012345")  # `1e5` is not a number: p0 has no source
    assert outcome.data["p0"] is None and outcome.results["p0"].status == "not_found"

    outcome = read(schema, "123456789012345", "123456789012345")
    for level in range(6):
        result, value = outcome.results[f"p{level}"], outcome.data[f"p{level}"]
        assert result.status in ("derived", "invalid", "not_found")
        assert (value is None) == (result.status != "derived")
        assert value is None or abs(value) < float("inf")
    assert outcome.results["p0"].reason == "number_not_exact"  # 30 digits do not fit a float


def test_a_derivation_of_derivations_has_a_depth_limit():
    def chain(levels: int) -> dict:
        schema: dict = {"a": "int", "b": "int"}
        for level in range(levels):
            source = "a" if level == 0 else f"p{level - 1}"
            schema[f"p{level}"] = {
                "type": "int",
                "derive": {"operation": "sum", "operands": [source, "b"]},
            }
        return schema

    parse_schema(json.dumps(chain(8)), LIMITS)
    with pytest.raises(InvalidSchemaError) as caught:
        parse_schema(json.dumps(chain(9)), LIMITS)
    assert caught.value.details["reason"] == "derive_chain_too_deep"


def test_over_http_a_long_decimal_sum_is_an_answer_not_a_500(ocr_settings):
    engine = FakeOcrEngine(reader_for(form(("Berat", "9" * 27), ("Tinggi", "1"))))
    with make_ocr_client(ocr_settings, engine, raise_server_exceptions=False) as client:
        response = client.post(
            URL,
            files={
                "file": ("doc", samples.png(samples.render_text(["x"])), "application/octet-stream")
            },
            data={"schema": json.dumps(schema_of("decimal", "sum"))},
        )

    assert response.status_code == 200, response.text
    assert response.json()["data"]["hasil"] == "1" + "0" * 27 + ".00"
