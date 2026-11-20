"""The only computation a schema can ask for: a small allow-list over fields already read.

Every operation is arithmetic on typed values the document supplied (dates and numbers), done
here with `date` and `Decimal` - never handed to a model, never evaluated from text. The
result carries what it was computed from, so the response can say `derived` and show why.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Context, Decimal
from typing import Any

from app.services.ocr.fields.normalize import ValueRejected, coerce_number
from app.services.ocr.fields.schema import Derive, FieldSpec

_PRECISE = Context(prec=80)


@dataclass(frozen=True)
class Derived:
    value: Any
    steps: tuple[str, ...]
    reference_date: date | None = None


def _day(value: Any) -> date:
    return value.date() if isinstance(value, datetime) else value


def _whole_months(start: date, end: date) -> int:
    months = (end.year - start.year) * 12 + (end.month - start.month)

    return months - (1 if end.day < start.day else 0)


def _number(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueRejected("not_a_number")

    return Decimal(str(value))


def compute(
    derive: Derive,
    spec: FieldSpec,
    values: dict[str, Any],
    reference_date: date | None,
) -> Derived:
    operation = derive.operation
    as_of = derive.as_of or reference_date

    if operation == "age_in_years" or operation.startswith("duration_"):
        start = _day(values[derive.sources[0]])
        if len(derive.sources) == 2:
            end, used = _day(values[derive.sources[1]]), None
        else:
            if as_of is None:
                raise ValueRejected("reference_date_required")
            end, used = as_of, as_of

        if end < start:
            raise ValueRejected(
                "date_in_future" if operation == "age_in_years" else "negative_duration"
            )

        if operation == "duration_days":
            amount = (end - start).days
        elif operation == "duration_months":
            amount = _whole_months(start, end)
        else:
            amount = _whole_months(start, end) // 12

        return Derived(coerce_number(spec, Decimal(amount)), (f"derived:{operation}",), used)

    operands = [_number(values[name]) for name in derive.sources]
    if operation == "sum":
        result = sum(operands, Decimal(0))
    elif operation == "difference":
        result = operands[0] - operands[1]
    else:
        result = Decimal(1)
        for operand in operands:
            result *= operand

    return Derived(_tidy(coerce_number(spec, result)), (f"derived:{operation}",))


def _tidy(value: Any) -> Any:
    """A computed decimal without the zeros its arithmetic left on it - never fewer than two places.

    A product of two prices has four places of arithmetic and, as often as not, two places of value.
    What a document *wrote* keeps every place it wrote (`1.500` is three places of precision); what
    was *computed* has no written precision, only a scale the operation happened to produce. Nothing
    is rounded: trailing zeros are the only thing taken away.
    """
    if not isinstance(value, Decimal):
        return value

    reduced = value.normalize(_PRECISE)

    return reduced if reduced.as_tuple().exponent <= -2 else reduced.quantize(Decimal("0.01"))
