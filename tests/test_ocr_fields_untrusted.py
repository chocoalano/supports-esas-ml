"""A schema or an options object that is wrong in a way nobody planned for is a 422, not a 500.

Everything here reached an uncaught exception: a JSON list where a word was expected (lists
cannot be looked up in a table of names), and a lone surrogate - which JSON can spell with an
escape and UTF-8 cannot carry - echoed into the very error that was refusing it.
"""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.core.errors import InvalidOptionsError, InvalidSchemaError
from app.services.ocr.fields.schema import Limits, parse_options, parse_schema
from tests import ocr_samples as samples
from tests.ocr_fixtures import FakeOcrEngine, make_ocr_client
from tests.ocr_layouts import form
from tests.test_ocr_fields_api import URL, reader_for

LIMITS = Limits.from_settings(Settings(_env_file=None))
SURROGATE = "\\ud800"  # as a caller writes it: six characters of JSON, valid UTF-8 on the wire


def refusal(schema) -> dict:
    raw = schema if isinstance(schema, str) else json.dumps(schema)
    with pytest.raises(InvalidSchemaError) as caught:
        parse_schema(raw, LIMITS)

    return caught.value.details


def option_refusal(raw: str) -> dict:
    with pytest.raises(InvalidOptionsError) as caught:
        parse_options(raw)

    return caught.value.details


# --- a list or an object where a word belongs -------------------------------------------------


@pytest.mark.parametrize("value", [["x"], {"a": 1}, 5, True, None, [["DD/MM/YYYY"]]])
def test_a_format_that_is_not_a_word_is_refused(value):
    assert refusal({"d": {"type": "date", "format": value}})["reason"] == "unsupported_format"
    assert refusal({"n": {"type": "int", "format": value}})["reason"] == "unsupported_format"


@pytest.mark.parametrize("value", [["sum"], {"sum": 1}, 5, None])
def test_a_derive_operation_that_is_not_a_word_is_refused(value):
    schema = {"s": "date", "d": {"type": "int", "derive": {"operation": value, "from": "s"}}}

    assert refusal(schema) == {"reason": "unsupported_operation", "path": "d"}


@pytest.mark.parametrize("key", ["evidence", "semantic", "date_order", "number_style"])
@pytest.mark.parametrize("value", [["minimal"], {"a": 1}, 5, True])
def test_an_option_that_is_not_a_word_is_refused(key, value):
    assert option_refusal(json.dumps({key: value})) == {"reason": "invalid_option", "option": key}


# --- text that cannot be written down ---------------------------------------------------------


@pytest.mark.parametrize(
    "schema",
    [
        f'{{"a{SURROGATE}": "string"}}',
        f'{{"{SURROGATE}": "string", "{SURROGATE}": "int"}}',
        f'{{"a": {{"type": "string", "aliases": ["nama {SURROGATE}"]}}}}',
        f'{{"a": {{"type": "string", "description": "x{SURROGATE}y"}}}}',
        f'{{"a": {{"type": "enum", "enum": ["{SURROGATE}"]}}}}',
        f'{{"a": {{"type": "string", "pattern": "{SURROGATE}"}}}}',
        f'{{"a": {{"type": "int", "minimum": "{SURROGATE}"}}}}',
    ],
)
def test_a_schema_with_a_lone_surrogate_is_refused_and_never_echoed(schema):
    details = refusal(schema)

    assert details["reason"] in ("invalid_text", "duplicate_key", "invalid_field_name")
    json.dumps(details, ensure_ascii=False).encode("utf-8")  # the refusal can be sent


def test_the_path_of_a_refusal_is_short_and_printable_whatever_the_name_was():
    details = refusal({"a" * 20000: "string"})

    assert details["reason"] == "invalid_field_name" and len(details["path"]) <= 200


@pytest.mark.parametrize(
    "options",
    [f'{{"{SURROGATE}": 1}}', f'{{"evidence": "{SURROGATE}"}}', f'{{"x{SURROGATE}": [1]}}'],
)
def test_options_with_a_lone_surrogate_are_refused_and_never_echoed(options):
    details = option_refusal(options)

    json.dumps(details, ensure_ascii=False).encode("utf-8")


# --- over HTTP --------------------------------------------------------------------------------


def post(client, schema, options=None):
    data = {"schema": schema if isinstance(schema, str) else json.dumps(schema)}
    if options is not None:
        data["options"] = options
    picture = samples.png(samples.render_text(["x"]))

    return client.post(URL, files={"file": ("doc", picture, "application/octet-stream")}, data=data)


@pytest.mark.parametrize(
    ("schema", "options", "code"),
    [
        ({"d": {"type": "date", "format": ["x"]}}, None, "invalid_schema"),
        (
            {"s": "date", "d": {"type": "int", "derive": {"operation": ["x"], "from": "s"}}},
            None,
            "invalid_schema",
        ),
        ({"nama": "string"}, '{"evidence": ["minimal"]}', "invalid_options"),
        (f'{{"a{SURROGATE}": "string"}}', None, "invalid_schema"),
        (f'{{"{SURROGATE}": "string", "{SURROGATE}": "string"}}', None, "invalid_schema"),
        (f'{{"a": {{"type": "string", "aliases": ["{SURROGATE}"]}}}}', None, "invalid_schema"),
        ({"nama": "string"}, f'{{"{SURROGATE}": 1}}', "invalid_options"),
    ],
)
def test_over_http_each_of_them_is_a_422_with_a_reason(ocr_settings, schema, options, code):
    engine = FakeOcrEngine(reader_for(form(("Nama", "ANDI"))))
    with make_ocr_client(ocr_settings, engine, raise_server_exceptions=False) as client:
        response = post(client, schema, options)

    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["details"]["reason"]
