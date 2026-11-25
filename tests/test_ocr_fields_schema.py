"""The schema a caller sends to `/ocr/extract-fields` is untrusted input: every refusal here is a
bound on something the caller chooses, and every accepted shape is spelled out in the README."""

from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.core.errors import InvalidOptionsError, InvalidSchemaError
from app.services.ocr.fields.schema import Limits, parse_options, parse_schema

LIMITS = Limits.from_settings(Settings(_env_file=None))


def parse(schema, limits: Limits = LIMITS):
    return parse_schema(json.dumps(schema) if not isinstance(schema, str) else schema, limits)


def refusal(schema, limits: Limits = LIMITS) -> InvalidSchemaError:
    with pytest.raises(InvalidSchemaError) as caught:
        parse(schema, limits)

    return caught.value


def reason(schema, limits: Limits = LIMITS) -> tuple[str, str]:
    error = refusal(schema, limits)

    return error.details["reason"], error.details.get("path", "")


# --- compact ----------------------------------------------------------------------------------


def test_compact_schema_gets_canonical_types_in_the_callers_order():
    root = parse(
        {"name": "string", "umur": "int", "berat": "float", "ok": "bool", "tgl": "date"}
    ).root

    assert [(c.name, c.type) for c in root.children] == [
        ("name", "string"),
        ("umur", "integer"),
        ("berat", "number"),
        ("ok", "boolean"),
        ("tgl", "date"),
    ]


def test_compact_nested_objects_and_arrays_keep_the_structure_asked_for():
    root = parse(
        {
            "supplier": {"name": "string", "address": "string"},
            "items": [{"product_name": "string", "quantity": "int", "unit_price": "decimal"}],
            "tags": ["string"],
            "grand_total": "decimal",
        }
    ).root
    supplier, items, tags, total = root.children

    assert supplier.type == "object"
    assert [c.path for c in supplier.children] == ["supplier.name", "supplier.address"]
    assert items.type == "array" and items.item.type == "object"
    assert [c.path for c in items.item.children] == [
        "items[].product_name",
        "items[].quantity",
        "items[].unit_price",
    ]
    assert tags.type == "array" and tags.item.type == "string"
    assert total.type == "decimal"


def test_a_field_called_type_inside_a_nested_object_is_a_nested_field_not_a_descriptor():
    # `{"type": "string", "name": "string"}` has a key that is not a descriptor keyword.
    root = parse({"doc": {"type": "string", "name": "string"}}).root

    assert root.children[0].type == "object"
    assert [c.name for c in root.children[0].children] == ["type", "name"]


# --- extended ---------------------------------------------------------------------------------


def test_extended_descriptor_carries_every_supported_keyword():
    root = parse(
        {
            "name": {
                "type": "string",
                "description": "Nama lengkap subjek dokumen",
                "aliases": ["Nama", "Full Name"],
                "required": True,
                "min_length": 2,
                "max_length": 80,
                "pattern": "[A-Z ]+",
            },
            "gender": {"type": "enum", "enum": ["LAKI-LAKI", "PEREMPUAN"]},
            "tanggal_lahir": {"type": "date", "format": "YYYY-MM-DD"},
            "total": {"type": "decimal", "minimum": 0, "maximum": "1000000.50"},
        }
    ).root
    name, gender, born, total = root.children

    assert name.description == "Nama lengkap subjek dokumen"
    assert name.aliases == ("Nama", "Full Name") and name.required is True
    assert (name.min_length, name.max_length) == (2, 80) and name.pattern == "[A-Z ]+"
    assert gender.enum == ("LAKI-LAKI", "PEREMPUAN")
    assert born.format == "YYYY-MM-DD"
    assert str(total.minimum) == "0" and str(total.maximum) == "1000000.50"


def test_extended_object_and_array_descriptors():
    root = parse(
        {
            "buyer": {
                "type": "object",
                "description": "Pihak pembeli",
                "properties": {"name": "string"},
            },
            "lines": {"type": "array", "items": {"qty": "int"}},
            "skills": {"type": "array", "items": "string"},
        }
    ).root
    buyer, lines, skills = root.children

    assert buyer.description == "Pihak pembeli" and buyer.children[0].path == "buyer.name"
    assert lines.item.children[0].path == "lines[].qty"
    assert skills.item.type == "string"


def test_derive_is_parsed_into_a_typed_operation():
    root = parse(
        {
            "tanggal_lahir": "date",
            "umur": {
                "type": "int",
                "derive": {
                    "operation": "age_in_years",
                    "from": "tanggal_lahir",
                    "as_of": "2026-11-19",
                },
            },
        }
    ).root
    derive = root.children[1].derive

    assert (derive.operation, derive.sources, str(derive.as_of)) == (
        "age_in_years",
        ("tanggal_lahir",),
        "2026-11-19",
    )


# --- what is refused, and why -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"a": "uuid"}, ("unsupported_type", "a")),
        ({"a": "null"}, ("unsupported_type", "a")),
        ({"a": {"type": "string", "$ref": "#/x"}}, ("unsupported_keyword", "a")),
        ({"a": {"type": "string", "oneOf": []}}, ("unsupported_keyword", "a")),
        ({"a": {"type": "string", "default": "x"}}, ("unsupported_keyword", "a")),
        ({"a": {"type": "string", "required": ["a"]}}, ("invalid_keyword_value", "a")),
        ({"a": {"type": "integer", "min_length": 1}}, ("keyword_not_applicable", "a")),
        ({"a": {"type": "string", "minimum": 1}}, ("keyword_not_applicable", "a")),
        ({"a": {"type": "enum"}}, ("enum_required", "a")),
        ({"a": {"type": "string", "enum": ["x"]}}, ("keyword_not_applicable", "a")),
        ({"a": {"type": "object"}}, ("properties_required", "a")),
        ({"a": {"type": "array"}}, ("items_required", "a")),
        ({"a": []}, ("invalid_array", "a")),
        ({"a": ["string", "int"]}, ("invalid_array", "a")),
        ({"a": [["string"]]}, ("nested_array", "a[]")),
        ({"a": 5}, ("invalid_field", "a")),
        ({"a": None}, ("invalid_field", "a")),
        ({"a": {"type": "date", "format": "DD Mon YYYY"}}, ("unsupported_format", "a")),
        ({"a": {"type": "string", "pattern": "("}}, ("invalid_pattern", "a")),
        ({"a": {"type": "string", "min_length": -1}}, ("invalid_keyword_value", "a")),
        ({"a": {"type": "string", "min_length": 5, "max_length": 2}}, ("invalid_range", "a")),
        ({"a": {"type": "integer", "minimum": 5, "maximum": 2}}, ("invalid_range", "a")),
        ({"a": {"type": "integer", "minimum": "abc"}}, ("invalid_keyword_value", "a")),
        ({"a": {"type": "string", "aliases": "Nama"}}, ("invalid_keyword_value", "a")),
        ({"a": {"type": "string", "aliases": [1]}}, ("invalid_keyword_value", "a")),
        ({"a": {"type": "string", "description": 5}}, ("invalid_keyword_value", "a")),
        ({"a": {"type": "string", "required": "yes"}}, ("invalid_keyword_value", "a")),
        ({"bad name": "string"}, ("invalid_field_name", "bad name")),
        ({"a.b": "string"}, ("invalid_field_name", "a.b")),
        ({"1a": "string"}, ("invalid_field_name", "1a")),
        ({"": "string"}, ("invalid_field_name", "")),
    ],
)
def test_vocabulary_outside_the_supported_subset_is_a_controlled_refusal(schema, expected):
    assert reason(schema) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("not json", "not_json"),
        ('{"a": "string"', "not_json"),
        ("[]", "root_not_object"),
        ('"string"', "root_not_object"),
        ("{}", "empty_schema"),
        ('{"a": "string", "a": "int"}', "duplicate_key"),
        ('{"a": {"x": "string", "x": "string"}}', "duplicate_key"),
        ('{"a": NaN}', "not_json"),
        ('{"a": {"type": "integer", "minimum": Infinity}}', "not_json"),
    ],
)
def test_text_that_is_not_a_clean_json_object_is_refused(text, expected):
    assert reason(text)[0] == expected


def test_the_error_names_the_path_and_never_repeats_the_schema_back():
    error = refusal({"supplier": {"address": "uuid"}})

    assert error.details == {"reason": "unsupported_type", "path": "supplier.address"}
    assert "uuid" not in error.message


# --- limits -----------------------------------------------------------------------------------


def small(**overrides) -> Limits:
    base = {
        "max_bytes": 4096,
        "max_fields": 6,
        "max_depth": 3,
        "max_array_items": 50,
        "max_derive_dependencies": 2,
        "max_name_length": 12,
        "max_description_length": 20,
        "max_aliases": 2,
    }
    return Limits(**{**base, **overrides})


def test_schema_bytes_are_bounded_before_anything_is_parsed():
    huge = json.dumps({"a": "string", "pad": "x" * 5000})

    assert reason(huge, small()) == ("schema_too_large", "")


def test_field_count_includes_nested_and_array_item_fields():
    schema = {"a": "string", "o": {"b": "string", "c": "string"}, "l": [{"d": "int", "e": "int"}]}

    # a, o, b, c, l, d, e = 7 fields > 6
    assert reason(schema, small())[0] == "too_many_fields"
    assert parse(schema, small(max_fields=7))


def test_nesting_depth_is_bounded_and_deep_json_is_not_a_crash():
    deep = {"a": {"b": {"c": {"d": "string"}}}}

    # a.b.c is three levels and fits; the field that goes past it is the one named
    assert reason(deep, small(max_depth=3)) == ("schema_too_deep", "a.b.c.d")

    # JSON far deeper than the interpreter will recurse is a refusal, never a 500
    for text in (
        '{"a":' + "[" * 5000 + "1" + "]" * 5000 + "}",
        '{"a":' * 5000 + "1" + "}" * 5000,
    ):
        assert refusal(text).details["reason"]


def test_name_description_and_alias_bounds():
    assert reason({"x" * 13: "string"}, small()) == ("invalid_field_name", "x" * 13)
    assert reason({"a": {"type": "string", "description": "d" * 21}}, small()) == (
        "description_too_long",
        "a",
    )
    assert reason({"a": {"type": "string", "aliases": ["a", "b", "c"]}}, small()) == (
        "too_many_aliases",
        "a",
    )
    assert reason({"a": {"type": "string", "aliases": ["a" * 200]}}, small())[0] == (
        "invalid_keyword_value"
    )


def test_enum_values_are_bounded():
    many = {"a": {"type": "enum", "enum": [str(i) for i in range(500)]}}

    assert reason(many)[0] == "enum_too_large"
    assert reason({"a": {"type": "enum", "enum": ["x", "x"]}})[0] == "invalid_keyword_value"


# --- patterns come from the caller, so only the safe subset is compiled -----------------------


@pytest.mark.parametrize(
    "pattern",
    [
        "(a+)+",
        "(a*)*b",
        "(a|aa)+",
        "(?=a)b",
        "(?!a)b",
        "(?<=a)b",
        r"(a)\1",
        "a*a*a*a*b",
        "a?" * 24 + "a" * 24,
        "a" * 201,
    ],
)
def test_patterns_that_could_blow_up_the_matcher_are_refused(pattern):
    assert reason({"a": {"type": "string", "pattern": pattern}}) == ("unsafe_pattern", "a")


# `(a|b)*c` is here on purpose: Python folds a one-character alternation into the class
# `[ab]`, so it is linear, not the `(a|aa)+` shape that is refused above.
@pytest.mark.parametrize(
    "pattern", [r"\d{16}", r"[A-Z]{2}-\d{4}", r"\d+\.\d{2}", "(abc|def)\\d+", "(a|b)*c", ""]
)
def test_ordinary_patterns_are_kept(pattern):
    spec = parse({"a": {"type": "string", "pattern": pattern}}).root.children[0]

    assert spec.pattern == pattern


# --- derive -----------------------------------------------------------------------------------


def derive_schema(**fields):
    return {"tanggal_lahir": "date", "umur": {"type": "int", "derive": fields}}


@pytest.mark.parametrize(
    ("derive", "expected"),
    [
        ({"operation": "eval", "from": "tanggal_lahir"}, "unsupported_operation"),
        ({"from": "tanggal_lahir"}, "unsupported_operation"),
        ({"operation": "age_in_years"}, "derive_source_required"),
        ({"operation": "age_in_years", "from": "nope"}, "derive_unknown_field"),
        ({"operation": "age_in_years", "from": "umur"}, "derive_cycle"),
        (
            {"operation": "age_in_years", "from": "tanggal_lahir", "as_of": "19/11/2026"},
            "invalid_keyword_value",
        ),
        (
            {"operation": "age_in_years", "from": "tanggal_lahir", "code": "x"},
            "unsupported_keyword",
        ),
        ({"operation": "age_in_years", "from": "tanggal_lahir", "to": "umur"}, "derive_arity"),
        ({"operation": "age_in_years", "from": "tanggal_lahir", "operands": ["a"]}, "derive_arity"),
        ({"operation": "age_in_years", "from": ["tanggal_lahir", "umur"]}, "invalid_keyword_value"),
    ],
)
def test_a_derivation_must_be_an_allowed_operation_over_real_sibling_fields(derive, expected):
    assert reason(derive_schema(**derive))[0] == expected


def test_derivation_cycles_across_fields_are_refused():
    schema = {
        "a": {"type": "integer", "derive": {"operation": "sum", "operands": ["b", "c"]}},
        "b": {"type": "integer", "derive": {"operation": "sum", "operands": ["c", "a"]}},
        "c": "integer",
    }

    assert reason(schema)[0] == "derive_cycle"


def test_a_derivation_may_not_name_more_operands_than_the_limit():
    schema = {
        "t": {"type": "integer", "derive": {"operation": "sum", "operands": ["a", "b", "c"]}},
        "a": "integer",
        "b": "integer",
        "c": "integer",
    }

    assert reason(schema, small()) == ("too_many_derive_dependencies", "t")


def test_derivation_operands_must_have_the_right_types():
    age = {"operation": "age_in_years", "from": "d"}
    total = {"operation": "sum", "operands": ["a", "b"]}
    assert reason({"d": "string", "n": {"type": "integer", "derive": age}})[0] == (
        "derive_type_mismatch"
    )
    assert reason({"a": "string", "b": "integer", "t": {"type": "integer", "derive": total}})[
        0
    ] == ("derive_type_mismatch")
    # age is a whole number of years: a decimal cannot be the field that holds it
    assert (
        reason(
            {
                "d": "date",
                "t": {"type": "decimal", "derive": {"operation": "age_in_years", "from": "d"}},
            }
        )[0]
        == "derive_type_mismatch"
    )
    # and a field of a type that has no derivation at all is refused for that, not for the type
    assert (
        reason(
            {
                "d": "date",
                "t": {"type": "string", "derive": {"operation": "age_in_years", "from": "d"}},
            }
        )[0]
        == "keyword_not_applicable"
    )


def test_duration_and_arithmetic_derivations_inside_array_items_refer_to_item_siblings():
    root = parse(
        {
            "items": [
                {
                    "quantity": "int",
                    "unit_price": "decimal",
                    "subtotal": {
                        "type": "decimal",
                        "derive": {"operation": "product", "operands": ["quantity", "unit_price"]},
                    },
                }
            ],
            "start": "date",
            "end": "date",
            "days": {
                "type": "int",
                "derive": {"operation": "duration_days", "from": "start", "to": "end"},
            },
        }
    ).root

    assert root.children[0].item.children[2].derive.sources == ("quantity", "unit_price")
    assert root.children[3].derive.sources == ("start", "end")


# --- options ----------------------------------------------------------------------------------


def test_options_default_to_the_safe_choices():
    options = parse_options(None)

    assert (options.evidence, options.semantic, options.date_order, options.number_style) == (
        "standard",
        "auto",
        None,
        None,
    )
    assert options.reference_date is None


def test_options_accept_only_their_vocabulary():
    options = parse_options(
        json.dumps(
            {
                "evidence": "detailed",
                "semantic": "off",
                "date_order": "dmy",
                "number_style": "id",
                "reference_date": "2026-11-19",
            }
        )
    )

    assert options.evidence == "detailed" and options.semantic == "off"
    assert options.date_order == "dmy" and options.number_style == "id"
    assert str(options.reference_date) == "2026-11-19"


@pytest.mark.parametrize(
    "text",
    [
        "nope",
        "[]",
        '{"evidence": "everything"}',
        '{"semantic": "maybe"}',
        '{"date_order": "xyz"}',
        '{"reference_date": "tomorrow"}',
        '{"unknown": 1}',
        '{"evidence": "full", "evidence": "none"}',
    ],
)
def test_unknown_or_malformed_options_are_refused(text):
    with pytest.raises(InvalidOptionsError):
        parse_options(text)
