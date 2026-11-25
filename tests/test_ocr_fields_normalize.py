"""Turning the text of a value into a typed one - or saying exactly why it cannot be.

Expected values are worked out by hand from the calendar and from the notation, not copied from
what the code returns. A value that is not certain is a refusal with a reason, never a guess.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from app.services.ocr.fields.derive import compute
from app.services.ocr.fields.normalize import (
    Context,
    ValueRejected,
    find_dates,
    normalize,
    to_json,
)
from app.services.ocr.fields.schema import Derive, FieldSpec


def spec(kind: str, **extra) -> FieldSpec:
    return FieldSpec(name="f", path="f", type=kind, **extra)


def value_of(kind: str, text: str, ctx: Context | None = None, **extra):
    field = spec(kind, **extra)

    return to_json(field, normalize(field, text, ctx or Context()).value)


def rejected(kind: str, text: str, ctx: Context | None = None, **extra) -> str:
    with pytest.raises(ValueRejected) as caught:
        normalize(spec(kind, **extra), text, ctx or Context())

    return caught.value.reason


# --- dates ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "iso"),
    [
        ("14 Mei 1990", "1990-05-14"),
        ("14 mei 1990", "1990-05-14"),
        ("14 MEI 1990", "1990-05-14"),
        ("May 14, 1990", "1990-05-14"),
        ("14 May 1990", "1990-05-14"),
        ("14th May 1990", "1990-05-14"),
        ("Mei 14, 1990", "1990-05-14"),
        ("14-05-1990", "1990-05-14"),
        ("14/05/1990", "1990-05-14"),
        ("14.05.1990", "1990-05-14"),
        ("1990-05-14", "1990-05-14"),
        ("1990/05/14", "1990-05-14"),
        ("3 Agustus 2001", "2001-08-03"),
        ("3 Agu 2001", "2001-08-03"),
        ("3 Aug 2001", "2001-08-03"),
        ("17 Agt 1945", "1945-08-17"),
        ("1 Des 2020", "2020-12-01"),
        ("1 Dec 2020", "2020-12-01"),
        ("9 Oktober 1999", "1999-10-09"),
        ("9 Oct 1999", "1999-10-09"),
        ("2 Pebruari 2010", "2010-02-02"),
        ("29 Februari 2024", "2024-02-29"),
        ("05/05/2026", "2026-05-05"),  # day and month agree: no order needed
        ("05/14/2026", "2026-05-14"),  # 14 cannot be a month, so this is month-first
        ("Lahir di Bandung pada 14 Mei 1990", "1990-05-14"),
        ("Bandung, 14 Mei 1990", "1990-05-14"),
    ],
)
def test_dates_in_indonesian_and_english_become_iso(text, iso):
    assert value_of("date", text) == iso


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("03/04/2026", "ambiguous_date_format"),  # 3 April or 4 March: not guessed
        ("14-05-90", "two_digit_year"),
        ("29 Februari 2023", "invalid_date"),
        ("31 April 2026", "invalid_date"),
        ("32 Januari 2026", "invalid_date"),
        ("14 Mei 1990 dan 2 Juni 1991", "multiple_dates"),
        ("tidak ada", "not_a_date"),
        ("", "empty_value"),
        ("   ", "empty_value"),
        ("Mei 1990", "not_a_date"),  # no day: a month is not a date
    ],
)
def test_a_date_that_is_not_certain_is_refused_with_the_reason(text, reason):
    assert rejected("date", text) == reason


def test_the_order_of_a_numeric_date_comes_from_the_schema_or_the_options_and_nowhere_else():
    assert value_of("date", "03/04/2026", Context(date_order="dmy")) == "2026-04-03"
    assert value_of("date", "03/04/2026", Context(date_order="mdy")) == "2026-03-04"
    assert value_of("date", "03/04/2026", format="DD/MM/YYYY") == "2026-04-03"
    assert value_of("date", "03/04/2026", format="MM/DD/YYYY") == "2026-03-04"
    # an order that makes the date impossible is refused rather than flipped
    assert rejected("date", "05/14/2026", Context(date_order="dmy")) == "invalid_date"
    # the schema's own choice beats the request-wide one
    assert value_of("date", "03/04/2026", Context(date_order="mdy"), format="DD/MM/YYYY") == (
        "2026-04-03"
    )


def test_find_dates_reports_where_each_date_is_so_a_combined_value_can_be_split():
    text = "Bandung, 14 Mei 1990"
    (hit,) = find_dates(text, None)

    assert text[hit.start : hit.end] == "14 Mei 1990"
    assert hit.value == date(1990, 5, 14)
    assert find_dates("nothing here", None) == []
    assert len(find_dates("1 Mei 2020 sampai 3 Juni 2020", None)) == 2


# --- datetime ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "iso"),
    [
        ("2026-03-14 09:30", "2026-03-14T09:30:00"),
        ("2026-03-14T09:30:15", "2026-03-14T09:30:15"),
        ("14 Maret 2026 09.30 WIB", "2026-03-14T09:30:00+07:00"),
        ("14 Maret 2026 09:30 WITA", "2026-03-14T09:30:00+08:00"),
        ("14 Maret 2026 09:30 WIT", "2026-03-14T09:30:00+09:00"),
        ("2026-03-14T09:30:00+07:00", "2026-03-14T09:30:00+07:00"),
        ("2026-03-14T02:30:00Z", "2026-03-14T02:30:00+00:00"),
        ("March 14, 2026 9:30 PM", "2026-03-14T21:30:00"),
        ("March 14, 2026 12:05 AM", "2026-03-14T00:05:00"),
    ],
)
def test_datetime_keeps_the_offset_the_document_wrote_and_never_invents_one(text, iso):
    assert value_of("datetime", text) == iso


def test_datetime_without_a_time_or_with_an_impossible_one_is_refused():
    assert rejected("datetime", "14 Maret 2026") == "no_time"
    assert rejected("datetime", "14 Maret 2026 25:00") == "invalid_time"
    assert rejected("datetime", "kemarin sore") == "not_a_date"


# --- numbers ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "ctx", "expected"),
    [
        ("Rp 5.000.000", None, "5000000.00"),
        ("Rp. 5.000.000", None, "5000000.00"),
        ("Rp 1.132.200,00", None, "1132200.00"),
        ("Rp 5.000.000,-", None, "5000000.00"),
        ("IDR 2.500.000", None, "2500000.00"),
        ("1,132,200.50", None, "1132200.50"),
        ("USD 1,200.00", None, "1200.00"),
        ("$1,200", Context(), "1200.00"),
        ("1.000.000", None, "1000000.00"),  # two separators of one kind: thousands
        ("1,000,000.5", None, "1000000.50"),
        ("12,50", None, "12.50"),
        ("12.5", None, "12.50"),
        ("0,125", None, "0.125"),  # fraction digits are never rounded away
        ("-1.500,25", None, "-1500.25"),
        ("(1.500,25)", None, "-1500.25"),
        ("1.500", Context(number_style="id"), "1500.00"),
        ("1.500", Context(number_style="en"), "1.500"),
        ("1,500", Context(number_style="en"), "1500.00"),
        ("1,500", Context(number_style="id"), "1.500"),
    ],
)
def test_decimals_are_read_from_either_notation_without_rounding(text, ctx, expected):
    assert value_of("decimal", text, ctx) == expected


def test_a_single_separator_with_three_digits_after_it_is_not_guessed():
    # 1.500 is fifteen hundred in Indonesian and one and a half in English
    assert rejected("decimal", "1.500") == "ambiguous_number_format"
    assert rejected("decimal", "1,500") == "ambiguous_number_format"
    assert rejected("integer", "1.000") == "ambiguous_number_format"


def test_the_schema_format_and_a_currency_symbol_both_settle_the_notation():
    assert value_of("decimal", "1.500", format="id") == "1500.00"
    assert value_of("decimal", "1.500", format="en") == "1.500"
    # `Rp` is the Indonesian notation, so 5.000 here is five thousand
    assert value_of("decimal", "Rp 5.000") == "5000.00"
    assert value_of("decimal", "USD 5,000") == "5000.00"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("25", 25), ("25 pcs", 25), ("  25 Unit", 25), ("Rp 5.000.000", 5000000), ("-3", -3)],
)
def test_integers_accept_a_unit_after_the_number(text, expected):
    assert value_of("integer", text) == expected


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("25,5", "not_an_integer"),
        ("dua puluh", "not_a_number"),
        ("12 x 85.000", "multiple_numbers"),
        ("", "empty_value"),
        ("-", "placeholder"),  # a lone dash is "none", not a number that failed to parse
    ],
)
def test_integers_that_are_not_whole_numbers_are_refused(text, reason):
    assert rejected("integer", text) == reason


def test_number_is_a_float_and_decimal_is_a_lossless_string():
    assert value_of("number", "3,14", Context(number_style="id")) == 3.14
    assert value_of("decimal", "0.1") == "0.10"
    assert isinstance(value_of("decimal", "5.000.000,00"), str)
    assert value_of("decimal", "12345678901234567890,12") == "12345678901234567890.12"


def test_minimum_and_maximum_apply_after_normalisation():
    assert rejected("decimal", "Rp 500", minimum=Decimal("1000")) == "below_minimum"
    assert rejected("integer", "11", maximum=Decimal("10")) == "above_maximum"
    assert value_of("integer", "10", maximum=Decimal("10")) == 10


# --- boolean, enum ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ya", True),
        ("YES", True),
        ("benar", True),
        ("true", True),
        ("Tidak", False),
        ("NO", False),
        ("salah", False),
        (" false ", False),
    ],
)
def test_booleans_map_from_both_languages(text, expected):
    assert value_of("boolean", text) is expected


def test_a_boolean_that_is_neither_is_refused():
    assert rejected("boolean", "mungkin") == "not_a_boolean"


def test_enum_answers_with_the_schemas_own_spelling():
    values = ("LAKI-LAKI", "PEREMPUAN")

    assert value_of("enum", "laki-laki", enum=values) == "LAKI-LAKI"
    assert value_of("enum", "  Perempuan ", enum=values) == "PEREMPUAN"
    assert value_of("enum", "Jenis kelamin Perempuan", enum=values) == "PEREMPUAN"
    assert rejected("enum", "lainnya", enum=values) == "not_in_enum"
    assert rejected("enum", "laki-laki atau perempuan", enum=values) == "ambiguous_enum"


# --- strings and identifiers ------------------------------------------------------------------


def test_strings_lose_only_extra_whitespace():
    assert value_of("string", "  ANDI \n  PRATAMA\t") == "ANDI PRATAMA"
    assert value_of("string", "Siti  Nur-Aini, S.Pd.") == "Siti Nur-Aini, S.Pd."


@pytest.mark.parametrize("identifier", ["0012345", "3171234567890001", "00-01/AB", "+62 812 3456"])
def test_identifiers_are_never_turned_into_numbers(identifier):
    assert value_of("string", identifier) == identifier


def test_string_length_and_pattern_rules():
    assert rejected("string", "A", min_length=2) == "too_short"
    assert rejected("string", "ABCDE", max_length=4) == "too_long"
    assert value_of("string", "3171234567890001", pattern=r"\d{16}") == "3171234567890001"
    assert rejected("string", "317123", pattern=r"\d{16}") == "pattern_mismatch"
    # the pattern finds the one token of a longer value that it describes
    assert value_of("string", "NIK 3171234567890001 ", pattern=r"\d{16}") == "3171234567890001"
    assert rejected("string", "3171234567890001 3171234567890002", pattern=r"\d{16}") == (
        "ambiguous_pattern_match"
    )


# --- derivations ------------------------------------------------------------------------------


def derive(operation: str, *sources: str, as_of: date | None = None) -> Derive:
    return Derive(operation=operation, sources=sources, as_of=as_of)


@pytest.mark.parametrize(
    ("born", "as_of", "age"),
    [
        (date(1990, 5, 14), date(2026, 11, 19), 36),
        (date(1990, 5, 14), date(2026, 5, 13), 35),  # the day before the birthday
        (date(1990, 5, 14), date(2026, 5, 14), 36),  # the birthday itself
        (date(2000, 2, 29), date(2026, 2, 28), 25),  # a leap-day birth, before its 1 March
        (date(2000, 2, 29), date(2026, 3, 1), 26),
        (date(2026, 11, 19), date(2026, 11, 19), 0),
    ],
)
def test_age_is_completed_years_at_the_reference_date(born, as_of, age):
    out = compute(derive("age_in_years", "d", as_of=as_of), spec("integer"), {"d": born}, None)

    assert out.value == age


def test_age_of_someone_not_yet_born_is_refused():
    with pytest.raises(ValueRejected) as caught:
        compute(
            derive("age_in_years", "d", as_of=date(2026, 1, 1)),
            spec("integer"),
            {"d": date(2027, 1, 1)},
            None,
        )

    assert caught.value.reason == "date_in_future"


def test_the_reference_date_comes_from_the_schema_then_the_options_and_is_never_the_clock():
    born = {"d": date(1990, 5, 14)}
    op = derive("age_in_years", "d")

    assert compute(op, spec("integer"), born, date(2026, 11, 19)).value == 36
    assert (
        compute(
            derive("age_in_years", "d", as_of=date(2020, 5, 14)),
            spec("integer"),
            born,
            date(2026, 1, 1),
        ).value
        == 30
    )
    with pytest.raises(ValueRejected) as caught:
        compute(op, spec("integer"), born, None)
    assert caught.value.reason == "reference_date_required"


@pytest.mark.parametrize(
    ("operation", "start", "end", "expected"),
    [
        ("duration_days", date(2026, 3, 1), date(2026, 3, 15), 14),
        ("duration_days", date(2024, 2, 28), date(2024, 3, 1), 2),  # a leap February
        ("duration_months", date(2026, 1, 15), date(2026, 3, 15), 2),
        ("duration_months", date(2026, 1, 31), date(2026, 2, 28), 0),  # not a whole month yet
        ("duration_months", date(2025, 11, 20), date(2026, 3, 19), 3),
        ("duration_years", date(2020, 6, 1), date(2026, 5, 31), 5),
        ("duration_years", date(2020, 6, 1), date(2026, 6, 1), 6),
    ],
)
def test_durations_are_whole_units_between_two_dates(operation, start, end, expected):
    out = compute(derive(operation, "a", "b"), spec("integer"), {"a": start, "b": end}, None)

    assert out.value == expected


def test_a_duration_may_end_at_the_reference_date_and_never_runs_backwards():
    one_end = derive("duration_days", "a", as_of=date(2026, 3, 15))

    assert compute(one_end, spec("integer"), {"a": date(2026, 3, 1)}, None).value == 14
    with pytest.raises(ValueRejected) as caught:
        compute(
            derive("duration_days", "a", "b"),
            spec("integer"),
            {"a": date(2026, 3, 15), "b": date(2026, 3, 1)},
            None,
        )
    assert caught.value.reason == "negative_duration"


def test_arithmetic_is_exact_decimal_and_lands_in_the_fields_own_type():
    values = {"qty": 12, "price": Decimal("85000.00"), "x": Decimal("1.1"), "y": Decimal("2.2")}

    product = compute(derive("product", "qty", "price"), spec("decimal"), values, None)
    assert product.value == Decimal("1020000.00")
    assert to_json(spec("decimal"), product.value) == "1020000.00"

    assert compute(derive("sum", "x", "y"), spec("decimal"), values, None).value == Decimal("3.3")
    assert compute(derive("difference", "y", "x"), spec("decimal"), values, None).value == (
        Decimal("1.1")
    )
    assert compute(derive("product", "qty", "qty"), spec("integer"), values, None).value == 144


def test_a_result_that_does_not_fit_the_field_type_is_refused_not_rounded():
    with pytest.raises(ValueRejected) as caught:
        compute(derive("sum", "a", "b"), spec("integer"), {"a": 1, "b": Decimal("1.5")}, None)

    assert caught.value.reason == "not_an_integer"


def test_the_derivation_records_what_it_was_computed_from():
    out = compute(
        derive("age_in_years", "d", as_of=date(2026, 11, 19)),
        spec("integer"),
        {"d": date(1990, 5, 14)},
        None,
    )

    assert out.steps == ("derived:age_in_years",)
    assert out.reference_date == date(2026, 11, 19)


def test_a_product_of_two_decimals_is_written_with_the_digits_it_needs_and_no_more():
    # 15.850,00 x 25.658,00: four decimal places of arithmetic, the value of two. Written out with
    # the extra zeros it is the same number and not the same answer to a caller that compares.
    out = compute(
        derive("product", "rate", "total"),
        spec("decimal"),
        {"rate": Decimal("15850.00"), "total": Decimal("25658.00")},
        None,
    )

    assert format(out.value, "f") == "406679300.00"


def test_decimals_that_really_have_more_places_keep_them():
    out = compute(
        derive("product", "a", "b"),
        spec("decimal"),
        {"a": Decimal("1.25"), "b": Decimal("0.75")},
        None,
    )

    assert format(out.value, "f") == "0.9375"
