"""A keyword the service will not act on is refused, not accepted and ignored - and early.

`derive` on the item of a list of plain values was neither checked nor computed: a schema could
name sources that do not exist and get its list back as if nothing had been asked. `as_of` beside
`to` was accepted and never read, although the schema's own rule is that a key an operation does
not read is refused. And a derivation that needs a reference date nobody gave was refused only
after the document had been uploaded, queued and read.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from app.core.config import Settings
from app.core.errors import InvalidSchemaError
from app.services.ocr.fields.schema import Limits, Options, parse_schema, require_reference_dates
from tests import ocr_samples as samples
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client
from tests.ocr_layouts import form
from tests.test_ocr_fields_api import URL, reader_for

LIMITS = Limits.from_settings(Settings(_env_file=None))


def refusal(schema: dict) -> dict:
    with pytest.raises(InvalidSchemaError) as caught:
        parse_schema(json.dumps(schema), LIMITS)

    return caught.value.details


@pytest.mark.parametrize(
    "derive",
    [
        {"operation": "sum", "operands": ["tidak_ada", "juga_tidak"]},
        {"operation": "age_in_years", "from": "tidak_ada"},
        {"operation": "age_in_years", "from": "tidak_ada", "as_of": "2026-01-01"},
    ],
)
def test_derive_on_the_item_of_a_list_of_plain_values_is_refused(derive):
    schema = {"angka": [{"type": "int", "derive": derive}]}

    assert refusal(schema) == {"reason": "keyword_not_applicable", "path": "angka[]"}


def test_derive_inside_the_objects_of_a_list_is_still_read():
    schema = {
        "items": [
            {
                "qty": "int",
                "harga": "decimal",
                "subtotal": {
                    "type": "decimal",
                    "derive": {"operation": "product", "operands": ["qty", "harga"]},
                },
            }
        ]
    }

    assert parse_schema(json.dumps(schema), LIMITS).field_count == 4


@pytest.mark.parametrize("operation", ["duration_days", "duration_months", "duration_years"])
def test_as_of_beside_to_is_refused_because_it_would_never_be_read(operation):
    schema = {
        "mulai": "date",
        "selesai": "date",
        "lama": {
            "type": "int",
            "derive": {
                "operation": operation,
                "from": "mulai",
                "to": "selesai",
                "as_of": "2030-01-01",
            },
        },
    }

    assert refusal(schema) == {"reason": "derive_arity", "path": "lama"}


def test_a_duration_takes_an_end_date_or_a_reference_date():
    def lama(**derive):
        schema = {
            "mulai": "date",
            "selesai": "date",
            "lama": {"type": "int", "derive": {"operation": "duration_days", **derive}},
        }
        return parse_schema(json.dumps(schema), LIMITS).root.children[2].derive

    assert lama(**{"from": "mulai", "to": "selesai"}).sources == ("mulai", "selesai")
    assert str(lama(**{"from": "mulai", "as_of": "2030-01-01"}).as_of) == "2030-01-01"


AGE = {
    "tanggal_lahir": "date",
    "umur": {"type": "int", "derive": {"operation": "age_in_years", "from": "tanggal_lahir"}},
}


def test_a_missing_reference_date_can_be_seen_from_the_schema_and_the_options_alone():
    schema = parse_schema(json.dumps(AGE), LIMITS)

    with pytest.raises(InvalidSchemaError) as caught:
        require_reference_dates(schema.root, Options())
    assert caught.value.details == {"reason": "reference_date_required", "path": "umur"}

    require_reference_dates(schema.root, Options(reference_date=date(2026, 11, 19)))


def test_a_missing_reference_date_is_refused_before_the_document_is_read(ocr_settings):
    engine = FakeOcrEngine(reader_for(form(("Tanggal Lahir", "14 Maret 1990"))))
    with make_ocr_client(ocr_settings, engine) as client:
        response = client.post(
            URL,
            files={
                "file": ("doc", samples.png(samples.render_text(["x"])), "application/octet-stream")
            },
            data={"schema": json.dumps(AGE)},
        )

    assert response.status_code == 422
    assert response.json()["error"]["details"]["reason"] == "reference_date_required"
    assert engine.reads == [] and engine.rotation_checks == 0  # the engine was never asked
