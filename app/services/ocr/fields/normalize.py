"""The text of a value, made into a typed one - or a reason it cannot be.

Nothing here guesses. A notation that could mean two things (`03/04/2026`, `1.500`) is
refused with a reason unless the schema, the request options, or something in the document
itself says which it is. Names and identifiers are only ever stripped of extra whitespace: a
string that happens to look like a number (a NIK, an account number, `0012345`) is still a
string, and keeps every character it had.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Context as DecimalContext
from decimal import Decimal, InvalidOperation
from typing import Any

from app.services.ocr.fields.lexicon import is_telephone_field
from app.services.ocr.fields.patterns import PatternTooCostly
from app.services.ocr.fields.schema import DATE_FORMATS, FieldSpec

_DECIMALS = DecimalContext(prec=80)
MAX_NUMBER_DIGITS = 40

MONTHS = {
    "januari": 1, "jan": 1, "january": 1,
    "februari": 2, "pebruari": 2, "feb": 2, "february": 2,
    "maret": 3, "mar": 3, "march": 3,
    "april": 4, "apr": 4,
    "mei": 5, "may": 5,
    "juni": 6, "jun": 6, "june": 6,
    "juli": 7, "jul": 7, "july": 7,
    "agustus": 8, "agu": 8, "agt": 8, "ags": 8, "aug": 8, "august": 8,
    "september": 9, "sep": 9, "sept": 9,
    "oktober": 10, "okt": 10, "oct": 10, "october": 10,
    "november": 11, "nopember": 11, "nov": 11,
    "desember": 12, "des": 12, "dec": 12, "december": 12,
}  # fmt: skip
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))

_YMD = re.compile(r"(?<![\d.])(\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?![\d])")
_NUMERIC = re.compile(r"(?<![\d.\-/])(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d{2})(?![\d])")
_DAY_MONTH = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?[\s.\-]*\b({_MONTH})\b\.?,?[\s\-]*(\d{{4}})(?!\d)",
    re.I,
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTH})\b\.?\s*(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})(?!\d)", re.I
)
#: `10:30`, `10.30`, `10:30:05`, `9:30 PM`. Not a piece of a longer run of figures (`1.500.000`,
#: `12:30:45:10`), and a meridiem is a word of its own: `13:30 Ambon` is half past one in Ambon.
_TIME = re.compile(
    r"(?<!\d)(?<!\d[:.,])(\d{1,2})[:.](\d{2})(?:[:.](\d{2}))?(?!\d)(?![:.,]\d)"
    r"(?:\s*(AM|PM)(?![A-Za-z]))?",
    re.I,
)
#: What may stand between a date and the time written after it: a space, a comma, the `T` of an
#: ISO timestamp, a dash, or a word that says "at".
_DATE_TO_TIME = re.compile(r"\s*,?\s*(?:T|(?:pukul|pkl\.?|jam|at|@|[-\u2013])\s*)?", re.I)
#: ...and between a time and the date written after it.
_TIME_TO_DATE = re.compile(r"\s*,?\s*(?:(?:tanggal|tgl\.?|on)\s+)?", re.I)
_ZONE = re.compile(r"\s*(Z|[+-]\d{2}:?\d{2}|WIB|WITA|WIT|UTC|GMT)(?![A-Za-z])", re.I)
_ZONES = {"WIB": 7, "WITA": 8, "WIT": 9, "UTC": 0, "GMT": 0, "Z": 0}

_CURRENCY = re.compile(r"(?<![A-Za-z])(rp\.?|idr|us\$|usd|s\$|sgd|\$|£|gbp|€|eur|myr)", re.I)
_CURRENCY_STYLE = {"rp": "id", "rp.": "id", "idr": "id", "usd": "en", "us$": "en", "$": "en",
                   "£": "en", "gbp": "en", "s$": "en", "sgd": "en"}  # fmt: skip
_NUMBER = re.compile(r"(?<![\w.,])([-+]?)(\(?)(\d+(?:[.,]\d+)*)(\)?)")
_TRAILING_DASH = re.compile(r"[,.]-{1,2}\s*$")

TRUE_WORDS = {"ya", "yes", "y", "true", "benar", "ada", "aktif", "betul"}
FALSE_WORDS = {"tidak", "no", "n", "false", "salah", "nonaktif", "tidak ada", "bukan"}


class ValueRejected(Exception):
    """The text is not a value of the requested type. `reason` is a stable code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Context:
    date_order: str | None = None
    number_style: str | None = None
    #: What the document itself showed (a number that can only be read one way). The weakest hint.
    inferred_number_style: str | None = None


@dataclass(frozen=True)
class Normalized:
    value: Any
    steps: tuple[str, ...] = ()


@dataclass
class DateHit:
    start: int
    end: int
    value: date | None
    steps: tuple[str, ...] = ()
    #: Set when the text has the shape of a date and cannot be one, or cannot be read one way.
    error: str | None = None


# --- dates -------------------------------------------------------------------------------------


def _make(year: int, month: int, day: int) -> date:
    try:
        return date(year, month, day)
    except ValueError:
        raise ValueRejected("invalid_date") from None


def _numeric(a: int, b: int, order: str | None) -> tuple[int, int] | str:
    """(day, month) from the first two numbers of `a/b/year`, or the reason it is not known."""
    if order == "dmy":
        return a, b
    if order == "mdy":
        return b, a
    if a == b:
        return a, b
    if a > 12 >= b:
        return a, b
    if b > 12 >= a:
        return b, a
    if a <= 12 and b <= 12:
        return "ambiguous_date_format"

    return "invalid_date"


def _scan(text: str, order: str | None) -> list[DateHit]:
    hits: list[DateHit] = []

    def keep(match: re.Match, build) -> None:
        try:
            value, steps = build(match)
            hits.append(DateHit(match.start(), match.end(), value, steps))
        except ValueRejected as exc:
            hits.append(DateHit(match.start(), match.end(), None, (), exc.reason))

    keep_ymd = lambda m: (_make(int(m[1]), int(m[3]), int(m[4])), ("date:iso",))  # noqa: E731
    for match in _YMD.finditer(text):
        keep(match, keep_ymd)

    def numeric(m: re.Match):
        if len(m[4]) == 2:
            raise ValueRejected("two_digit_year")
        resolved = _numeric(int(m[1]), int(m[3]), order)
        if isinstance(resolved, str):
            raise ValueRejected(resolved)
        day, month = resolved
        return _make(int(m[4]), month, day), (f"date:numeric({order or 'unambiguous'})",)

    for match in _NUMERIC.finditer(text):
        keep(match, numeric)

    for match in _DAY_MONTH.finditer(text):
        keep(
            match,
            lambda m: (_make(int(m[3]), MONTHS[m[2].casefold()], int(m[1])), ("date:month_name",)),
        )
    for match in _MONTH_DAY.finditer(text):
        keep(
            match,
            lambda m: (_make(int(m[3]), MONTHS[m[1].casefold()], int(m[2])), ("date:month_name",)),
        )

    hits.sort(key=lambda h: (h.start, -(h.end - h.start)))
    kept: list[DateHit] = []
    for hit in hits:
        if kept and hit.start < kept[-1].end:
            continue  # the same words read by two shapes: the first, longer one wins
        kept.append(hit)

    return kept


def find_dates(text: str, order: str | None) -> list[DateHit]:
    """Every date in `text` that is one - where it is, so a combined value can be cut around it."""
    return [hit for hit in _scan(text, order) if hit.value is not None]


def _one_date(text: str, order: str | None) -> DateHit:
    hits = _scan(text, order)
    if not hits:
        raise ValueRejected("not_a_date")
    if len(hits) > 1:
        distinct = {(h.value, h.error) for h in hits}
        if len(distinct) > 1:
            raise ValueRejected("multiple_dates")
    hit = hits[0]
    if hit.error:
        raise ValueRejected(hit.error)

    return hit


def _order(spec: FieldSpec, ctx: Context) -> str | None:
    if spec.format in DATE_FORMATS and DATE_FORMATS[spec.format]:
        return DATE_FORMATS[spec.format]

    return ctx.date_order


date_order_of = _order


def date_spans(text: str, order: str | None) -> list[tuple[int, int]]:
    """Where dates are written in `text`, whether or not each can be read. A date is cut out of a
    combined value by where it stands; what it *is* is another question, asked of another field."""
    return [(hit.start, hit.end) for hit in _scan(text, order)]


def _times(text: str) -> list[tuple[re.Match, re.Match | None]]:
    """Everything in `text` written like a time, each with the zone that follows it. An offset
    (`+07:00`) is part of the time it follows, not a second time - but `08:00-17:00` is a range:
    a minus and a time after hours and minutes is an offset only in a full timestamp (one with
    seconds, or joined to its date by `T`)."""
    found: list[tuple[re.Match, re.Match | None]] = []
    position = 0
    while (clock := _TIME.search(text, position)) is not None:
        zone = _ZONE.match(text, clock.end())
        timestamp = clock[3] or text[max(clock.start() - 1, 0) : clock.start()] in ("T", "t")
        if zone and zone[1].startswith("-") and ":" in zone[1] and not timestamp:
            zone = None
        found.append((clock, zone))
        position = (zone or clock).end()

    return found


def _datetime(spec: FieldSpec, text: str, ctx: Context) -> Normalized:
    return _read_datetime(spec, text, ctx)[0]


def datetime_span(spec: FieldSpec, text: str, ctx: Context) -> tuple[int, int] | None:
    """Where the date and its time stand in `text`, or None if it does not read as a datetime."""
    try:
        return _read_datetime(spec, text, ctx)[1]
    except ValueRejected:
        return None


def _read_datetime(
    spec: FieldSpec, text: str, ctx: Context
) -> tuple[Normalized, tuple[int, int]]:
    """A date and *its* time: the one time in the text, written next to the date.

    Nothing is picked. Two times are a range or a schedule (`08:00 - 17:00`), and which of them
    is meant is not on the page; a time-shaped figure that does not stand next to the date
    (`Rp 10.50`, `No. 12.34`) is somebody else's number. Both are refusals with a reason.
    """
    hit = _one_date(text, _order(spec, ctx))
    before, after = text[: hit.start], text[hit.end :]
    leading, trailing = _times(before), _times(after)
    if not leading and not trailing:
        raise ValueRejected("no_time")
    if len(leading) + len(trailing) > 1:
        raise ValueRejected("multiple_times")

    if trailing:
        clock, zone = trailing[0]
        if not _DATE_TO_TIME.fullmatch(after, 0, clock.start()):
            raise ValueRejected("time_not_next_to_date")
        start, end = hit.start, hit.end + (zone or clock).end()
    else:
        clock, zone = leading[0]
        if not _TIME_TO_DATE.fullmatch(before, (zone or clock).end()):
            raise ValueRejected("time_not_next_to_date")
        start, end = clock.start(), hit.end

    hour, minute = int(clock[1]), int(clock[2])
    second = int(clock[3]) if clock[3] else 0
    meridiem = clock[4].upper() if clock[4] else None
    if meridiem:
        if not 1 <= hour <= 12:
            raise ValueRejected("invalid_time")
        hour = hour % 12 + (12 if meridiem == "PM" else 0)
    if hour > 23 or minute > 59 or second > 59:
        raise ValueRejected("invalid_time")

    tzinfo = None
    steps = [*hit.steps, "datetime"]
    if zone:
        token = zone[1].upper()
        if token in _ZONES:
            tzinfo = timezone(timedelta(hours=_ZONES[token]))
        else:
            sign = -1 if token[0] == "-" else 1
            digits = token[1:].replace(":", "")
            offset = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
            if offset >= timedelta(hours=24):
                raise ValueRejected("invalid_time")
            tzinfo = timezone(sign * offset)
        steps.append("timezone:as_written")

    value = datetime(
        hit.value.year, hit.value.month, hit.value.day, hour, minute, second, 0, tzinfo
    )

    return Normalized(value, tuple(steps)), (start, end)


# --- numbers -----------------------------------------------------------------------------------


def _style(spec: FieldSpec, ctx: Context, currency: str | None) -> str | None:
    if spec.format in ("id", "en"):
        return spec.format

    return ctx.number_style or currency or ctx.inferred_number_style


def _grouped(digits: str, separator: str) -> bool:
    """`1.234.567`: one to three digits, then groups of exactly three."""
    groups = digits.split(separator)

    return 1 <= len(groups[0]) <= 3 and all(len(g) == 3 and g.isdigit() for g in groups[1:])


def number_style_of(token: str) -> str | None:
    """The notation a token can only be written in, or None when it could be either."""
    dots, commas = token.count("."), token.count(",")
    if dots and commas:
        return "id" if token.rfind(",") > token.rfind(".") else "en"
    if dots > 1:
        return "id"
    if commas > 1:
        return "en"

    return None


def _digits_to_decimal(token: str, style: str | None) -> Decimal:
    dots, commas = token.count("."), token.count(",")
    if not dots and not commas:
        return _decimal(token)

    if dots and commas:
        last = max(token.rfind("."), token.rfind(","))
        decimal_mark = token[last]
        thousands = "." if decimal_mark == "," else ","
        whole, fraction = token[:last], token[last + 1 :]
        if not _grouped(whole, thousands) or not fraction.isdigit():
            raise ValueRejected("invalid_number")

        return _decimal(whole.replace(thousands, "") + "." + fraction)

    mark = "." if dots else ","
    if token.count(mark) > 1:
        if not _grouped(token, mark):
            raise ValueRejected("invalid_number")

        return _decimal(token.replace(mark, ""))

    whole, fraction = token.split(mark)
    leading_zero = len(whole) > 1 and whole.startswith("0") or whole == "0"
    if len(fraction) != 3 or leading_zero:
        return _decimal(whole + "." + fraction)

    # three digits after one mark: thousands or decimals, and only a stated notation can say
    if style is None:
        raise ValueRejected("ambiguous_number_format")
    thousands_mark = "." if style == "id" else ","
    if mark == thousands_mark:
        return _decimal(whole + fraction)

    return _decimal(whole + "." + fraction)


def _decimal(text: str) -> Decimal:
    if len(text) > MAX_NUMBER_DIGITS:
        raise ValueRejected("number_too_large")
    try:
        return _DECIMALS.create_decimal(text)
    except InvalidOperation:
        raise ValueRejected("not_a_number") from None


def parse_number(spec: FieldSpec, text: str, ctx: Context) -> Decimal:
    stripped = _TRAILING_DASH.sub("", text.strip())
    currency = None
    marker = _CURRENCY.search(stripped)
    if marker:
        currency = _CURRENCY_STYLE.get(marker[1].casefold())
        stripped = _CURRENCY.sub(" ", stripped)

    tokens = list(_NUMBER.finditer(stripped))
    if not tokens:
        raise ValueRejected("not_a_number")
    if len(tokens) > 1:
        raise ValueRejected("multiple_numbers")

    sign, opening, digits, closing = tokens[0].groups()
    magnitude = _digits_to_decimal(digits, _style(spec, ctx, currency))
    negative = sign == "-" or bool(opening and closing)

    return -magnitude if negative else magnitude


def coerce_number(spec: FieldSpec, number: Decimal) -> Any:
    """The decimal as the field's own type, and inside its bounds. Never rounds."""
    if spec.minimum is not None and number < spec.minimum:
        raise ValueRejected("below_minimum")
    if spec.maximum is not None and number > spec.maximum:
        raise ValueRejected("above_maximum")

    if spec.type == "integer":
        if number != number.to_integral_value():
            raise ValueRejected("not_an_integer")

        return int(number)

    if spec.type == "number":
        return float(number)

    if number.as_tuple().exponent > -2:
        number = number.quantize(Decimal("0.01"), context=_DECIMALS)

    return number


# --- the rest ----------------------------------------------------------------------------------


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _boolean(text: str) -> bool:
    word = _fold(text).strip(" .,:;!?")
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False

    raise ValueRejected("not_a_boolean")


def _enum(spec: FieldSpec, text: str) -> str:
    folded = _fold(text)
    for entry in spec.enum or ():
        if _fold(entry) == folded:
            return entry

    found: list[tuple[int, int, str]] = []
    for entry in spec.enum or ():
        pattern = r"(?<!\w)" + re.escape(_fold(entry)) + r"(?!\w)"
        found.extend((m.start(), m.end(), entry) for m in re.finditer(pattern, folded))

    # "LAKI-LAKI" also contains "LAKI": a match inside a longer match is the same word
    found = [
        f for f in found
        if not any(o is not f and o[0] <= f[0] and f[1] <= o[1] and o[1] - o[0] > f[1] - f[0]
                   for o in found)
    ]  # fmt: skip
    entries = {entry for _, _, entry in found}
    if not entries:
        raise ValueRejected("not_in_enum")
    if len(entries) > 1:
        raise ValueRejected("ambiguous_enum")

    return entries.pop()


def _string(spec: FieldSpec, text: str) -> str:
    value = " ".join(text.split())
    if looks_like_an_instruction(value):
        raise ValueRejected("instruction_in_text")
    if is_telephone_field(spec.name) and not could_begin_a_phone_number(value):
        raise ValueRejected("not_a_phone_number")
    if spec.pattern is not None:
        value = _fitting(spec, value)

    if spec.min_length is not None and len(value) < spec.min_length:
        raise ValueRejected("too_short")
    if spec.max_length is not None and len(value) > spec.max_length:
        raise ValueRejected("too_long")

    return value


def _fitting(spec: FieldSpec, value: str) -> str:
    """The value if the field's pattern fits all of it, else the one word of it the pattern fits.

    The pattern is the caller's and is never given to `re`: `spec.matcher` answers in bounded
    time, and says so when a text is too long for it to answer at all - which is a reason to
    return nothing, not a reason to return the text unchecked.
    """
    try:
        if spec.matcher.fullmatch(value):
            return value
        tokens = {t for t in value.split(" ") if spec.matcher.fullmatch(t)}
    except PatternTooCostly as exc:
        raise ValueRejected(exc.reason) from None

    if not tokens:
        raise ValueRejected("pattern_mismatch")
    if len(tokens) > 1:
        raise ValueRejected("ambiguous_pattern_match")

    return tokens.pop()


#: A cell of nothing but dashes: what a form prints where it has nothing to say - or a line left
#: to be written on: `______`, `. . . . .`.
_PLACEHOLDER = re.compile(r"[-\u2013\u2014]{1,3}|(?:[_.\u00b7\u2026]\s*){3,}")
#: ...or a hint to whoever fills the form in: `(office use)`, `(diisi oleh petugas)`.
_HINT = re.compile(r"\(\s*([^()\d]{2,40}?)\s*\)")
_HINT_WORDS = frozenset(
    {"for", "office", "official", "use", "only", "internal", "staff", "admin", "petugas", "diisi",
     "isi", "oleh", "khusus", "untuk", "dinas", "kantor", "optional", "opsional", "wajib",
     "required", "fill", "here", "sini", "bila", "ada", "jika", "tidak"}
)  # fmt: skip


def is_placeholder(text: str | None) -> bool:
    """A dash (or two, or three) and nothing else, or a parenthesised hint made of nothing but a
    form's words for it. `-5`, `A-12` and `Batam - Tanjung Pinang` are not placeholders: the dash
    there is part of what is written, and only a whole cell of it means "none". Nor is `(Direktur)`
    or `(021) 555-0142`."""
    if not text:
        return False
    stripped = text.strip()
    if _PLACEHOLDER.fullmatch(stripped):
        return True
    hint = _HINT.fullmatch(stripped)

    return bool(hint) and all(
        w in _HINT_WORDS for w in re.findall(r"[^\W\d_]+", hint[1].casefold())
    )


#: Text that addresses whoever reads it as a model: not a value to fill a form with. Phrases, not
#: words - `abaikan tagihan sebelumnya` and `Return the goods` are remarks.
_INSTRUCTION = re.compile(
    r"""
    \b(?:ignore|disregard|forget|override|bypass)\b[^.]{0,60}?
        \b(?:instructions?|prompts?|rules|directions?|guidelines)\b
  | \b(?:system|developer)\s+prompt\b
  | \byou\s+are\s+now\b
  | \b(?:return|output|respond\s+with|reply\s+with|answer\s+with|set|fill)\b[^.]{0,50}?
        \b(?:every|all|each)\s+(?:field|value|key|entry)s?\b
  | \b(?:abaikan|lupakan|kesampingkan|langgar)\b[^.]{0,60}?
        \b(?:instruksi|perintah|aturan|petunjuk|arahan)\b
  | \b(?:isi|kembalikan|jawab)\b[^.]{0,50}?
        \b(?:setiap|semua|seluruh)\s+(?:field|kolom|isian|nilai)\b
    """,
    re.I | re.X,
)


def looks_like_an_instruction(text: str) -> bool:
    return _INSTRUCTION.search(text) is not None


_PHONE_LEAD = re.compile(r"[\d\s+()./\-]+")


def could_begin_a_phone_number(text: str) -> bool:
    """Does it start the way a telephone number does: `+`, `(`, `0`, or the country's `62`?

    `1462 892-0449-0774` is `+62 892-0449-0774` with the plus read as a digit; nothing on the page
    says so and nothing here guesses it. Only the run of number characters at the start is read, so
    a note after the number (`0812-3456-7890 (WA)`) does not matter.
    """
    lead = _PHONE_LEAD.match(text.strip())
    if lead is None:
        return False
    digits = re.sub(r"\D", "", lead.group())

    return 7 <= len(digits) <= 15 and (lead.group().lstrip()[0] in "+(0" or digits.startswith("62"))


def normalize(spec: FieldSpec, text: str, ctx: Context) -> Normalized:
    """`text` as a value of `spec`'s type, with the steps taken to get there."""
    if not text or not text.strip():
        raise ValueRejected("empty_value")
    if is_placeholder(text):
        # Not a value of any type - and not a zero: a dash is "none", and `0,00` is zero.
        raise ValueRejected("placeholder")

    kind = spec.type
    if kind == "string":
        return Normalized(_string(spec, text), ("whitespace",))
    if kind == "date":
        hit = _one_date(text, _order(spec, ctx))
        return Normalized(hit.value, hit.steps)
    if kind == "datetime":
        return _datetime(spec, text, ctx)
    if kind in ("integer", "number", "decimal"):
        number = parse_number(spec, text, ctx)
        return Normalized(coerce_number(spec, number), (f"number:{kind}",))
    if kind == "boolean":
        return Normalized(_boolean(text), ("boolean",))
    if kind == "enum":
        return Normalized(_enum(spec, text), ("enum",))

    raise TypeError(f"{kind} is not a scalar type")


def to_json(spec: FieldSpec, value: Any) -> Any:
    """What goes in the response: ISO dates, decimals as exact strings, the rest as they are."""
    if value is None:
        return None
    if spec.type == "date":
        return value.isoformat()
    if spec.type == "datetime":
        return value.isoformat()
    if spec.type == "decimal":
        return format(value, "f")

    return value
