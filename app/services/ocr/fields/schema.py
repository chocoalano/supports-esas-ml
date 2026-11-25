"""The schema a caller sends, parsed into a typed tree - and refused if it is anything else.

The schema is untrusted input. It is not JSON Schema: it is a small vocabulary of its own,
listed in `DESCRIPTOR_KEYWORDS` and documented in the README, and anything outside it is
refused with a controlled `invalid_schema` error naming the field's path and a reason code.
It never carries code, references to other documents, or anything that is evaluated; the only
computation it can ask for is one of the operations in `DERIVE_OPERATIONS`.

Two spellings of the same thing are accepted:

* compact - `{"name": "string", "items": [{"qty": "int"}]}`: a type name, an object of fields,
  or a one-element list;
* extended - `{"name": {"type": "string", "description": "...", "aliases": [...]}}`.

An object is read as an extended *descriptor* when it has a `"type"` naming a type and no key
outside the vocabulary, or any key that is plainly JSON Schema (so `{"type": "string",
"default": "x"}` is refused as an unsupported keyword instead of being read as an object with
fields called `type` and `default`). `{"type": "string"}` on its own is therefore a string
field, never an object with a field called `type`; spell that one out with `properties`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from app.core.config import Settings
from app.core.errors import InvalidOptionsError, InvalidSchemaError
from app.services.ocr.fields.patterns import CompiledPattern, PatternRefused, compile_pattern

TYPE_NAMES = {
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "decimal": "decimal",
    "bool": "boolean",
    "boolean": "boolean",
    "date": "date",
    "datetime": "datetime",
    "enum": "enum",
    "object": "object",
    "array": "array",
}
SCALARS = {"string", "integer", "number", "decimal", "boolean", "date", "datetime", "enum"}
NUMERIC = {"integer", "number", "decimal"}

DESCRIPTOR_KEYWORDS = {
    "type",
    "description",
    "aliases",
    "required",
    "format",
    "enum",
    "pattern",
    "minimum",
    "maximum",
    "min_length",
    "max_length",
    "derive",
    "properties",
    "items",
}
#: Keys that are plainly JSON Schema (or a close cousin). Their presence next to a valid `type`
#: means "a descriptor using something unsupported", and that is said, not guessed around.
FOREIGN_KEYWORDS = {
    "$ref",
    "$schema",
    "$id",
    "$defs",
    "definitions",
    "oneOf",
    "anyOf",
    "allOf",
    "not",
    "if",
    "then",
    "else",
    "default",
    "const",
    "examples",
    "title",
    "additionalProperties",
    "patternProperties",
    "dependencies",
    "multipleOf",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minLength",
    "maxLength",
    "nullable",
    "contentEncoding",
    "contentMediaType",
}
APPLICABLE = {
    "string": {"pattern", "min_length", "max_length"},
    "integer": {"minimum", "maximum", "format", "derive"},
    "number": {"minimum", "maximum", "format", "derive"},
    "decimal": {"minimum", "maximum", "format", "derive"},
    "boolean": set(),
    "date": {"format"},
    "datetime": {"format"},
    "enum": {"enum"},
    "object": {"properties"},
    "array": {"items"},
}
#: Document layouts a date's `format` may name. Only the *order* of day and month matters to the
#: reader; the answer is always ISO (`YYYY-MM-DD`).
DATE_FORMATS = {
    "YYYY-MM-DD": None,
    "DD-MM-YYYY": "dmy",
    "DD/MM/YYYY": "dmy",
    "DD.MM.YYYY": "dmy",
    "MM/DD/YYYY": "mdy",
    "MM-DD-YYYY": "mdy",
}
NUMBER_FORMATS = {"id": "id", "en": "en"}
DERIVE_OPERATIONS = {
    "age_in_years": ("date", {"integer"}),
    "duration_days": ("date", {"integer"}),
    "duration_months": ("date", {"integer"}),
    "duration_years": ("date", {"integer"}),
    "sum": ("numeric", NUMERIC),
    "difference": ("numeric", NUMERIC),
    "product": ("numeric", NUMERIC),
}
DERIVE_KEYWORDS = {"operation", "from", "to", "operands", "as_of"}
#: How many derivations may stand on one another: `total` from `subtotal` from `qty x price` is
#: three. Every derived value is bounded on its own; this bounds how far a mistake can travel.
MAX_DERIVE_DEPTH = 8
OPTION_KEYS = {"evidence", "semantic", "date_order", "number_style", "reference_date"}

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
MAX_ENUM_VALUES = 100
MAX_ALIAS_LENGTH = 100
MAX_ENUM_LENGTH = 100


@dataclass(frozen=True)
class Limits:
    max_bytes: int
    max_fields: int
    max_depth: int
    max_array_items: int
    max_derive_dependencies: int
    max_name_length: int
    max_description_length: int
    max_aliases: int

    @staticmethod
    def from_settings(settings: Settings) -> Limits:
        return Limits(
            max_bytes=settings.ocr_schema_max_bytes,
            max_fields=settings.ocr_schema_max_fields,
            max_depth=settings.ocr_schema_max_depth,
            max_array_items=settings.ocr_schema_max_array_items,
            max_derive_dependencies=settings.ocr_schema_max_derive_dependencies,
            max_name_length=settings.ocr_schema_max_name_length,
            max_description_length=settings.ocr_schema_max_description_length,
            max_aliases=settings.ocr_schema_max_aliases,
        )


@dataclass(frozen=True)
class Derive:
    operation: str
    sources: tuple[str, ...]
    as_of: date | None = None


@dataclass(frozen=True)
class FieldSpec:
    name: str
    #: Stable path: `supplier.name`, `items[].quantity`. Results add the row: `items[0].quantity`.
    path: str
    type: str
    description: str | None = None
    aliases: tuple[str, ...] = ()
    required: bool = False
    format: str | None = None
    enum: tuple[str, ...] | None = None
    pattern: str | None = None
    minimum: Decimal | None = None
    maximum: Decimal | None = None
    min_length: int | None = None
    max_length: int | None = None
    derive: Derive | None = None
    children: tuple[FieldSpec, ...] = ()
    item: FieldSpec | None = None
    #: `pattern`, as the only thing that ever matches it: a bounded matcher (`patterns.py`), never
    #: `re` on the caller's text. Built with the field, and carried along when a field is copied.
    matcher: CompiledPattern | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.pattern is not None and self.matcher is None:
            object.__setattr__(self, "matcher", compile_pattern(self.pattern))

    @property
    def is_scalar(self) -> bool:
        return self.type in SCALARS


@dataclass(frozen=True)
class SchemaSpec:
    root: FieldSpec
    field_count: int = 0

    def walk(self):
        """Every field, parents before children, in the caller's order."""
        stack = [*reversed(self.root.children)]
        while stack:
            current = stack.pop()
            yield current
            if current.item is not None:
                stack.append(current.item)
            stack.extend(reversed(current.children))


@dataclass(frozen=True)
class Options:
    #: `minimal`: status and review flag only. `standard`: plus page and source text.
    #: `detailed`: plus boxes and the candidates behind an ambiguity.
    evidence: str = "standard"
    #: `auto`: use the local model if it is there. `off`: never. `required`: 503 without it.
    semantic: str = "auto"
    date_order: str | None = None
    number_style: str | None = None
    reference_date: date | None = None


#: How much of a caller's own text an error says back to it.
MAX_ECHO = 200


def _printable(text: str, limit: int = MAX_ECHO) -> str:
    """A caller's text as it may be said back in an error: cut short, and writable.

    JSON can spell a lone surrogate (`"\\ud800"`) and UTF-8 cannot carry one: echoed as it came,
    it turned the refusal into a 500 while the refusal was being written.
    """
    return "".join("\ufffd" if "\ud800" <= ch <= "\udfff" else ch for ch in text[:limit])


def _writable(tree: Any) -> bool:
    """Can everything in the parsed JSON be written as UTF-8? Not with a lone surrogate in it."""
    try:
        json.dumps(tree, ensure_ascii=False).encode("utf-8")
    except (UnicodeEncodeError, ValueError, RecursionError):
        return False

    return True


def _refuse(reason: str, path: str = "", message: str | None = None) -> InvalidSchemaError:
    return InvalidSchemaError(
        message or "The field schema is outside what this service reads.",
        details={"reason": reason, "path": _printable(path)},
    )


class _Counter:
    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.fields = 0

    def add(self, path: str) -> None:
        self.fields += 1
        if self.fields > self.limits.max_fields:
            raise _refuse("too_many_fields", path)


# --- entry points ----------------------------------------------------------------------------


def parse_schema(raw: str | bytes, limits: Limits) -> SchemaSpec:
    data = raw.encode("utf-8", "replace") if isinstance(raw, str) else raw
    if len(data) > limits.max_bytes:
        raise _refuse("schema_too_large")

    try:
        tree = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicates,
            parse_constant=_no_constants,
        )
    except _Refusal as exc:
        raise _refuse(exc.reason, exc.path) from None
    except (ValueError, RecursionError):
        raise _refuse("not_json") from None

    if not isinstance(tree, dict):
        raise _refuse("root_not_object")
    if not tree:
        raise _refuse("empty_schema")
    if not _writable(tree):
        # in a name, an alias, a description, an enum value: wherever it is, it is not text
        raise _refuse("invalid_text")

    counter = _Counter(limits)
    children = _object_fields(tree, "", 0, counter)
    root = FieldSpec(name="", path="", type="object", children=children)
    _check_derivations(root, limits)

    return SchemaSpec(root=root, field_count=counter.fields)


def parse_options(raw: str | None) -> Options:
    if raw is None or not raw.strip():
        return Options()

    try:
        data = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except (_Refusal, ValueError, RecursionError):
        raise InvalidOptionsError(
            "options must be a JSON object.", details={"reason": "not_json"}
        ) from None

    if not isinstance(data, dict):
        raise InvalidOptionsError(
            "options must be a JSON object.", details={"reason": "not_object"}
        )

    unknown = sorted(set(data) - OPTION_KEYS)
    if unknown:
        raise InvalidOptionsError(
            "options contains a key this service does not read.",
            details={"reason": "unknown_option", "option": _printable(str(unknown[0]), 40)},
        )

    def choice(key: str, allowed: set[str], default: str | None) -> str | None:
        value = data.get(key, default)
        # a list or an object is not one of the words, and cannot even be looked up among them
        if value is not default and (not isinstance(value, str) or value not in allowed):
            raise InvalidOptionsError(
                f"{key} is not one of {sorted(allowed)}.",
                details={"reason": "invalid_option", "option": key},
            )

        return value

    reference = data.get("reference_date")
    if reference is not None:
        reference = _iso_date(reference)
        if reference is None:
            raise InvalidOptionsError(
                "reference_date must be an ISO date, YYYY-MM-DD.",
                details={"reason": "invalid_option", "option": "reference_date"},
            )

    return Options(
        evidence=choice("evidence", {"minimal", "standard", "detailed"}, "standard"),
        semantic=choice("semantic", {"auto", "off", "required"}, "auto"),
        date_order=choice("date_order", {"dmy", "mdy"}, None),
        number_style=choice("number_style", {"id", "en"}, None),
        reference_date=reference,
    )


# --- JSON hooks ------------------------------------------------------------------------------


class _Refusal(Exception):
    def __init__(self, reason: str, path: str = "") -> None:
        self.reason = reason
        self.path = path


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise _Refusal("duplicate_key", key[:64])
        seen[key] = value

    return seen


def _no_constants(name: str) -> Any:
    raise _Refusal("not_json")


# --- the tree --------------------------------------------------------------------------------


def _join(parent: str, name: str) -> str:
    return f"{parent}.{name}" if parent else name


def _object_fields(
    node: dict, parent_path: str, depth: int, counter: _Counter
) -> tuple[FieldSpec, ...]:
    out = []
    for name, value in node.items():
        path = _join(parent_path, name)
        if (
            not isinstance(name, str)
            or len(name) > counter.limits.max_name_length
            or not _NAME.fullmatch(name)
        ):
            raise _refuse("invalid_field_name", path if name else "")
        out.append(_field(value, name, path, depth + 1, counter))

    return tuple(out)


def _field(node: Any, name: str, path: str, depth: int, counter: _Counter) -> FieldSpec:
    counter.add(path)
    if depth > counter.limits.max_depth:
        raise _refuse("schema_too_deep", path)

    if isinstance(node, str):
        return _scalar_from_name(node, name, path)

    if isinstance(node, list):
        if len(node) != 1:
            raise _refuse("invalid_array", path)

        return FieldSpec(
            name=name,
            path=path,
            type="array",
            item=_item(node[0], name, path, depth, counter),
        )

    if isinstance(node, dict):
        if _is_descriptor(node):
            return _descriptor(node, name, path, depth, counter)

        return FieldSpec(
            name=name,
            path=path,
            type="object",
            children=_object_fields(node, path, depth, counter),
        )

    raise _refuse("invalid_field", path)


def _item(node: Any, name: str, path: str, depth: int, counter: _Counter) -> FieldSpec:
    """The element of an array field. Its path ends in `[]`, and it is not counted as a field."""
    item_path = f"{path}[]"
    if isinstance(node, list):
        raise _refuse("nested_array", item_path)
    if isinstance(node, dict) and _is_descriptor(node) and node.get("type") == "array":
        raise _refuse("nested_array", item_path)

    counter.fields -= 1  # `_field` counts every node; an element is the array's own content
    item = _field(node, name, item_path, depth, counter)
    if item.is_scalar and item.derive is not None:
        # A derivation is computed from the fields beside it, and one value of a list has none:
        # it would be accepted, never checked and never computed. Refused, not ignored.
        raise _refuse("keyword_not_applicable", item_path)

    # A table has one column per field of the item, nested objects flattened into it
    # (`lahir.tanggal` is the column `lahir_tanggal`). Two fields that flatten to one name would
    # be one column read twice, as two types: said here, not decided on the page.
    names = _flattened(item, "")
    if len(names) != len(set(names)):
        raise _refuse("item_name_collision", item_path)

    return item


def _flattened(item: FieldSpec, prefix: str) -> list[str]:
    names: list[str] = []
    for child in item.children:
        if child.is_scalar:
            names.append(prefix + child.name)
        elif child.type == "object":
            names.extend(_flattened(child, f"{prefix}{child.name}_"))

    return names


def _is_descriptor(node: dict) -> bool:
    kind = node.get("type")
    if not isinstance(kind, str) or kind not in TYPE_NAMES and kind != "null":
        return False

    keys = set(node)

    return keys <= DESCRIPTOR_KEYWORDS or bool(keys & FOREIGN_KEYWORDS)


def _scalar_from_name(type_name: str, name: str, path: str) -> FieldSpec:
    canonical = TYPE_NAMES.get(type_name)
    if canonical is None:
        raise _refuse("unsupported_type", path)
    if canonical in ("object", "array"):
        raise _refuse("properties_required" if canonical == "object" else "items_required", path)
    if canonical == "enum":
        raise _refuse("enum_required", path)

    return FieldSpec(name=name, path=path, type=canonical)


def _descriptor(node: dict, name: str, path: str, depth: int, counter: _Counter) -> FieldSpec:
    limits = counter.limits
    foreign = sorted(set(node) - DESCRIPTOR_KEYWORDS)
    if foreign:
        raise _refuse("unsupported_keyword", path)

    canonical = TYPE_NAMES.get(node["type"])
    if canonical is None:
        raise _refuse("unsupported_type", path)

    stray = (set(node) - {"type", "description", "aliases", "required"}) - APPLICABLE[canonical]
    if stray:
        raise _refuse("keyword_not_applicable", path)

    description = node.get("description")
    if description is not None:
        if not isinstance(description, str):
            raise _refuse("invalid_keyword_value", path)
        if len(description) > limits.max_description_length:
            raise _refuse("description_too_long", path)

    aliases = node.get("aliases", [])
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise _refuse("invalid_keyword_value", path)
    if len(aliases) > limits.max_aliases:
        raise _refuse("too_many_aliases", path)
    if any(not a.strip() or len(a) > MAX_ALIAS_LENGTH for a in aliases):
        raise _refuse("invalid_keyword_value", path)

    required = node.get("required", False)
    if not isinstance(required, bool):
        raise _refuse("invalid_keyword_value", path)

    common = {
        "name": name,
        "path": path,
        "type": canonical,
        "description": description,
        "aliases": tuple(aliases),
        "required": required,
    }

    if canonical == "object":
        props = node.get("properties")
        if not isinstance(props, dict) or not props:
            raise _refuse("properties_required", path)

        return FieldSpec(**common, children=_object_fields(props, path, depth, counter))

    if canonical == "array":
        if "items" not in node:
            raise _refuse("items_required", path)

        return FieldSpec(**common, item=_item(node["items"], name, path, depth, counter))

    extras: dict[str, Any] = {}
    if canonical == "enum":
        values = node.get("enum")
        if not isinstance(values, list) or not values:
            raise _refuse("enum_required", path)
        if len(values) > MAX_ENUM_VALUES:
            raise _refuse("enum_too_large", path)
        if not all(isinstance(v, str) and v.strip() and len(v) <= MAX_ENUM_LENGTH for v in values):
            raise _refuse("invalid_keyword_value", path)
        if len({v.casefold() for v in values}) != len(values):
            raise _refuse("invalid_keyword_value", path)
        extras["enum"] = tuple(values)

    if "format" in node:
        extras["format"] = _format(canonical, node["format"], path)

    if canonical == "string":
        extras.update(_string_rules(node, path))

    if canonical in NUMERIC:
        extras.update(_numeric_rules(node, path))

    if "derive" in node:
        extras["derive"] = _derive(node["derive"], path)

    return FieldSpec(**common, **extras)


def _format(canonical: str, value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise _refuse("unsupported_format", path)
    if canonical in ("date", "datetime"):
        if value not in DATE_FORMATS:
            raise _refuse("unsupported_format", path)
    elif value not in NUMBER_FORMATS:
        raise _refuse("unsupported_format", path)

    return value


def _string_rules(node: dict, path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("min_length", "max_length"):
        if key in node:
            value = node[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise _refuse("invalid_keyword_value", path)
            out[key] = value
    if (
        out.get("min_length") is not None
        and out.get("max_length") is not None
        and out["min_length"] > out["max_length"]
    ):
        raise _refuse("invalid_range", path)

    if "pattern" in node:
        pattern = node["pattern"]
        if not isinstance(pattern, str):
            raise _refuse("invalid_keyword_value", path)
        out["matcher"] = _check_pattern(pattern, path)
        out["pattern"] = pattern

    return out


def _numeric_rules(node: dict, path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("minimum", "maximum"):
        if key in node:
            value = node[key]
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise _refuse("invalid_keyword_value", path)
            try:
                number = Decimal(str(value))
            except InvalidOperation:
                raise _refuse("invalid_keyword_value", path) from None
            if not number.is_finite():
                raise _refuse("invalid_keyword_value", path)
            out[key] = number
    low, high = out.get("minimum"), out.get("maximum")
    if low is not None and high is not None and low > high:
        raise _refuse("invalid_range", path)

    return out


def _iso_date(value: Any) -> date | None:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


# --- patterns --------------------------------------------------------------------------------


def _check_pattern(pattern: str, path: str) -> CompiledPattern:
    """The pattern as the bounded matcher that will run it - or a refusal.

    `re` cannot be interrupted and the pattern comes from the caller, so `re` never runs it:
    `patterns.py` accepts a subset (literals, classes, anchors, alternation, groups, and repeats
    of a single item or of a group that holds no repeat and no alternation - never a
    back-reference, a look-around, an atomic group, or more than three open-ended
    repeats) and matches it in time bounded by the size of the pattern and of the
    text. The shape of a pattern is not what makes it safe; how it is run is.
    """
    try:
        return compile_pattern(pattern)
    except PatternRefused as exc:
        raise _refuse(exc.reason, path) from None


# --- derive ----------------------------------------------------------------------------------


def _derive(node: Any, path: str) -> Derive:
    if not isinstance(node, dict):
        raise _refuse("invalid_keyword_value", path)
    if set(node) - DERIVE_KEYWORDS:
        raise _refuse("unsupported_keyword", path)

    operation = node.get("operation")
    if not isinstance(operation, str) or operation not in DERIVE_OPERATIONS:
        raise _refuse("unsupported_operation", path)

    if operation.startswith("duration_"):
        sources = [node.get("from"), node.get("to")]
        if node.get("to") is None and node.get("as_of") is not None:
            sources = [node.get("from")]
    elif operation in ("sum", "difference", "product"):
        sources = node.get("operands")
        if not isinstance(sources, list):
            raise _refuse("derive_source_required", path)
    else:
        sources = [node.get("from")]

    if not sources or any(s is None for s in sources):
        raise _refuse("derive_source_required", path)
    if not all(isinstance(s, str) and _NAME.fullmatch(s) for s in sources):
        raise _refuse("invalid_keyword_value", path)

    # A key the operation does not read is refused, not ignored: `{"operation": "age_in_years",
    # "from": "a", "to": "b"}` would otherwise be accepted and quietly mean something narrower.
    uses = {"from", "to", "as_of"} if operation.startswith("duration_") else {"operands"}
    if operation == "age_in_years":
        uses = {"from", "as_of"}
    if set(node) - {"operation"} - uses:
        raise _refuse("derive_arity", path)
    if operation.startswith("duration_") and len(sources) == 2 and node.get("as_of") is not None:
        raise _refuse("derive_arity", path)  # counted to `to`: `as_of` would never be read
    if operation.startswith("duration_") and len(sources) > 2:
        raise _refuse("derive_arity", path)
    if operation in ("sum", "difference", "product") and len(sources) < 2:
        raise _refuse("derive_arity", path)
    if operation == "difference" and len(sources) != 2:
        raise _refuse("derive_arity", path)

    as_of = node.get("as_of")
    if as_of is not None:
        as_of = _iso_date(as_of)
        if as_of is None:
            raise _refuse("invalid_keyword_value", path)

    return Derive(operation=operation, sources=tuple(sources), as_of=as_of)


def _check_derivations(parent: FieldSpec, limits: Limits) -> None:
    """Sources are siblings; the graph of who-needs-whom has no cycle; the types fit."""
    siblings = {child.name: child for child in parent.children}
    graph: dict[str, tuple[str, ...]] = {}

    for child in parent.children:
        if child.derive is not None:
            derive = child.derive
            if len(derive.sources) > limits.max_derive_dependencies:
                raise _refuse("too_many_derive_dependencies", child.path)

            wanted, produced = DERIVE_OPERATIONS[derive.operation]
            if child.type not in produced:
                raise _refuse("derive_type_mismatch", child.path)

            for source in derive.sources:
                target = siblings.get(source)
                if target is None:
                    raise _refuse("derive_unknown_field", child.path)
                if source == child.name:
                    raise _refuse("derive_cycle", child.path)
                if wanted == "date" and target.type not in ("date", "datetime"):
                    raise _refuse("derive_type_mismatch", child.path)
                if wanted == "numeric" and target.type not in NUMERIC:
                    raise _refuse("derive_type_mismatch", child.path)

            graph[child.name] = derive.sources

        if child.type == "object":
            _check_derivations(child, limits)
        elif child.type == "array" and child.item is not None and child.item.type == "object":
            _check_derivations(child.item, limits)

    _no_cycle(graph, parent.path)


def require_reference_dates(spec: FieldSpec, options: Options) -> None:
    """A derivation that counts to a date nobody gave is refused, never read off a clock.

    It needs the schema and the options and nothing of the document, so it is asked before the
    document is read - and again by the engine, for whoever calls that directly."""
    nodes = [*spec.children]
    for node in nodes:
        if node.type == "object":
            nodes.extend(node.children)
        elif node.type == "array" and node.item is not None and node.item.type == "object":
            nodes.extend(node.item.children)
        derive = node.derive
        if derive is None:
            continue
        needs_date = derive.operation == "age_in_years" or (
            derive.operation.startswith("duration_") and len(derive.sources) == 1
        )
        if needs_date and derive.as_of is None and options.reference_date is None:
            raise InvalidSchemaError(
                "A derivation counts to a reference date; give as_of in the schema or "
                "reference_date in the options.",
                details={"reason": "reference_date_required", "path": node.path},
            )


def _no_cycle(graph: dict[str, tuple[str, ...]], path: str) -> None:
    state: dict[str, int] = {}

    def visit(node: str) -> None:
        if state.get(node) == 1:
            raise _refuse("derive_cycle", path)
        if state.get(node) == 2:
            return
        state[node] = 1
        for nxt in graph.get(node, ()):
            if nxt in graph:
                visit(nxt)
        state[node] = 2

    for node in graph:
        visit(node)

    depths: dict[str, int] = {}

    def depth(node: str) -> int:
        if node not in depths:
            depths[node] = 1 + max((depth(n) for n in graph[node] if n in graph), default=0)
        return depths[node]

    for node in graph:
        if depth(node) > MAX_DERIVE_DEPTH:
            raise _refuse("derive_chain_too_deep", _join(path, node))
