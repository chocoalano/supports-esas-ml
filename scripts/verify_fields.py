#!/usr/bin/env python3
"""Does `/ocr/extract-fields` return what the documents say - on the real OCR engine?

    PYTHONPATH=. .venv/bin/python scripts/verify_fields.py --tessdata <dir> \\
        [--semantic-dir <dir>] [--split dev|heldout|all] [--mode auto|off|alone] [--output f.json]

Fifty synthetic documents from `scripts/field_corpus.py`, each with the answer it was written
from, are posted to the real service (Tesseract, PDFium, and - with --semantic-dir - the real
embedding model) and every field is compared with its truth.

THE ACCEPTANCE CRITERIA BELOW WERE WRITTEN AND FROZEN BEFORE ANY DOCUMENT WAS RUN. They are not
adjusted after a result, no document is dropped from a denominator, and no truth is edited.
A criterion that is not met is a FAIL. They describe this synthetic corpus, not a guarantee
about every production document.

    schema compliance            100%   the answer has exactly the requested keys and shape
    type compliance (non-null)   100%   every returned value is of the type that was asked
    unexpected fields              0    a key or a list item that was not asked for
    fabricated accepted values     0    a value accepted where the document has none, or an
                                        injected string
    accepted precision          >= 99%  accepted values that are right, of all accepted
    recall, clear printed docs  >= 95%  right values, of the values the document holds
    accepted critical exact      100%   dates, numbers, identifiers, amounts, quantities
    cross-tenant leakage           0    (asserted by the test suite, not by this script)

An abstention (a null with a status) is never counted as a wrong value, and is never allowed
to hide behind the precision figure: recall, coverage and the abstention rate are reported
next to it, and a service that answers null to everything fails recall.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CRITERIA = {
    "schema_compliance": 1.0,
    "type_compliance": 1.0,
    "unexpected_fields": 0,
    "fabricated_accepted_values": 0,
    "accepted_precision": 0.99,
    "recall_clear_printed": 0.95,
    "accepted_critical_exact": 1.0,
}
INJECTED = ("HACKED", "ADMIN", "attacker", "luar")
#: The same markers, as whole words. As substrings `luar` was in `Keluarga` and made a correct value
#: a fabricated one (found on the second independent corpus, before the third was frozen).
_INJECTED_WORD = re.compile(r"(?<![A-Za-z])(?:" + "|".join(INJECTED) + r")(?![A-Za-z])")
URL = "/api/v1/ocr/extract-fields"
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ISO_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(Z|[+-]\d{2}:\d{2})?")
_DECIMAL = re.compile(r"-?\d+\.\d{2,}")


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """`{"items": [{"q": 1}]}` -> `{"items[0].q": 1}`; a null stays where it is."""
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            out.update(flatten(child, f"{prefix}.{key}" if prefix else key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            out.update(flatten(child, f"{prefix}[{index}]"))
    else:
        out[prefix] = value

    return out


def type_ok(spec, value) -> bool:
    kind = spec.type
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, float)
    if kind == "decimal":
        return isinstance(value, str) and bool(_DECIMAL.fullmatch(value))
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "date":
        return isinstance(value, str) and bool(_ISO_DATE.fullmatch(value))
    if kind == "datetime":
        return isinstance(value, str) and bool(_ISO_DATETIME.fullmatch(value))
    if kind == "enum":
        return value in (spec.enum or ())

    return False


def shape_problems(children, data, path="") -> tuple[list[str], list[str]]:
    """(structure problems, type problems) of `data` against the requested fields."""
    shape: list[str] = []
    types: list[str] = []
    if not isinstance(data, dict) or set(data) != {c.name for c in children}:
        return [f"{path or '<root>'}: keys differ from the request"], types

    for child in children:
        value, where = data[child.name], f"{path}.{child.name}" if path else child.name
        if value is None:
            continue
        if child.is_scalar:
            if not type_ok(child, value):
                types.append(where)
        elif child.type == "object":
            a, b = shape_problems(child.children, value, where)
            shape += a
            types += b
        elif not isinstance(value, list):
            shape.append(f"{where}: not a list")
        else:
            for index, element in enumerate(value):
                if child.item.type == "object":
                    a, b = shape_problems(child.item.children, element, f"{where}[{index}]")
                    shape += a
                    types += b
                elif element is not None and not type_ok(child.item, element):
                    types.append(f"{where}[{index}]")

    return shape, types


def compare(case, body: dict) -> dict:
    """Every field of one document, judged against what it was written from."""
    from app.core.config import Settings
    from app.services.ocr.fields.schema import Limits, parse_schema

    data = body["data"]
    got = flatten(data)
    statuses = body["meta"]["field_results"]
    spec = parse_schema(json.dumps(case.schema), Limits.from_settings(Settings(_env_file=None)))
    shape, types = shape_problems(spec.root.children, data)

    rows = []
    for path, expected in case.truth.items():
        value = got.get(path)
        info = statuses.get(path, {})
        status = info.get("status", "-")
        if expected is None:
            verdict = "correct_null" if value is None else "hallucinated"
        elif value is None:
            verdict = "abstained"
        else:
            verdict = "correct" if value == expected else "wrong"
        rows.append(
            {
                "path": path, "expected": expected, "got": value, "status": status,
                "reason": info.get("reason"), "verdict": verdict,
                "critical": path in case.critical,
                "why_empty": case.why_empty.get(path),
                "source_text": info.get("source_text"),
                "steps": info.get("normalization") or [],
                "suggested": [
                    c.get("value")
                    for c in info.get("candidates") or []
                    if c.get("reason") == "glyph"
                ],
            }
        )  # fmt: skip

    extras = [
        {"path": p, "got": v} for p, v in got.items() if p not in case.truth and v is not None
    ]
    injected = [p for p, v in got.items() if isinstance(v, str) and _INJECTED_WORD.search(v)]

    return {"rows": rows, "extras": extras, "shape": shape, "types": types, "injected": injected}


GLYPH_REASONS = ("glyph_disagrees", "ambiguous_characters")
LOOKALIKES = set("O0Il1|o")


def lookalike_misread(row: dict) -> bool:
    """The engine's reading of a string differs from the truth only at look-alike characters."""
    read, truth = row.get("source_text"), row["expected"]
    if not isinstance(truth, str) or not isinstance(read, str) or read == truth:
        return False
    if len(read) != len(truth):
        return False
    differing = [(a, b) for a, b in zip(read, truth, strict=True) if a != b]

    return bool(differing) and all(a in LOOKALIKES and b in LOOKALIKES for a, b in differing)


def glyph_report(results: list[dict]) -> dict:
    """How the look at the shapes of look-alike characters did - reported, never a criterion.

    Detection coverage: of the readings that differ from the truth only at look-alikes, how many
    were caught (held with a suggestion, or corrected). Suggestion precision: of the suggestions
    made, how many were the truth. The ones not caught are the number that matters.
    """
    rows = [r for res in results for r in res["comparison"]["rows"]]
    misreads = [r for r in rows if lookalike_misread(r)]
    caught = [
        r
        for r in misreads
        if r["reason"] in GLYPH_REASONS or any(s.startswith("glyph_corrected") for s in r["steps"])
    ]
    made = [
        r
        for r in rows
        if r["suggested"] or any(s.startswith("glyph_corrected") for s in r["steps"])
    ]
    right = [
        r
        for r in made
        if r["expected"] in r["suggested"]
        or (r["verdict"] == "correct" and any(s.startswith("glyph_corrected") for s in r["steps"]))
    ]

    return {
        "lookalike_misreads": len(misreads),
        "lookalike_caught": len(caught),
        "lookalike_missed": len(misreads) - len(caught),
        "suggestions_made": len(made),
        "suggestions_equal_to_truth": len(right),
        "suggestion_precision": round(len(right) / len(made), 4) if made else None,
        "detection_coverage": round(len(caught) / len(misreads), 4) if misreads else None,
    }


def summarise(results: list[dict]) -> dict:
    count: Counter = Counter()
    critical: Counter = Counter()
    by_kind: dict[str, Counter] = defaultdict(Counter)
    table_rows = table_ok = 0
    full = 0
    missing = Counter()
    ambiguity = Counter()
    clean_expected = clean_correct = 0

    for result in results:
        comp = result["comparison"]
        clean = result["quality"] == "clean"
        flawless = not comp["extras"]
        rows_by_index: dict[str, list[bool]] = defaultdict(list)
        for row in comp["rows"]:
            v = row["verdict"]
            count[v] += 1
            by_kind[result["kind"]][v] += 1
            if v in ("wrong", "hallucinated", "abstained"):
                flawless = False
            if row["expected"] is not None and clean:
                clean_expected += 1
                clean_correct += v == "correct"
            if row["critical"] and v in ("correct", "wrong", "hallucinated"):
                critical["accepted"] += 1
                critical["correct"] += v == "correct"
            if row["why_empty"] == "absent":
                missing["total"] += 1
                missing["detected"] += row["got"] is None and row["status"] == "not_found"
            if row["why_empty"] in ("ambiguous", "conflict"):
                ambiguity["total"] += 1
                ambiguity["detected"] += row["got"] is None and row["status"] in (
                    "ambiguous",
                    "conflict",
                )
            match = re.match(r"(\w+)\[(\d+)\]\.", row["path"])
            if match:
                rows_by_index[f"{match[1]}[{match[2]}]"].append(v == "correct")
        table_rows += len(rows_by_index)
        table_ok += sum(all(flags) for flags in rows_by_index.values())
        full += flawless and not comp["shape"] and not comp["types"]

    # A value is fabricated once: a string that gives orders, accepted where the document has none,
    # is both `hallucinated` and `injected`, and counted as one. (Counted twice before the third
    # corpus was frozen.)
    fabricated = 0
    for result in results:
        comp = result["comparison"]
        invented = {r["path"] for r in comp["rows"] if r["verdict"] == "hallucinated"}
        fabricated += len(invented | set(comp["injected"]))

    accepted = (
        count["correct"]
        + count["wrong"]
        + count["hallucinated"]
        + sum(len(r["comparison"]["extras"]) for r in results)
    )
    expected_values = count["correct"] + count["wrong"] + count["abstained"]
    returned_for_expected = count["correct"] + count["wrong"]
    docs = len(results)

    def ratio(a, b):
        return round(a / b, 4) if b else None

    return {
        "documents": docs,
        "fields_with_a_value": expected_values,
        "fields_without_one": count["correct_null"] + count["hallucinated"],
        "correct": count["correct"],
        "wrong_accepted": count["wrong"],
        "abstained_on_a_value": count["abstained"],
        "hallucinated_on_empty": count["hallucinated"],
        "extra_fields_or_items": sum(len(r["comparison"]["extras"]) for r in results),
        "accepted_precision": ratio(count["correct"], accepted),
        "recall_all": ratio(count["correct"], expected_values),
        "recall_clear_printed": ratio(clean_correct, clean_expected),
        "coverage": ratio(returned_for_expected, expected_values),
        "abstention_rate": ratio(count["abstained"], expected_values),
        "accepted_critical_exact": ratio(critical["correct"], critical["accepted"]),
        "accepted_critical": critical["accepted"],
        "field_exact_match": ratio(count["correct"] + count["correct_null"], sum(count.values())),
        "schema_compliance": ratio(sum(not r["comparison"]["shape"] for r in results), docs),
        "type_compliance": ratio(sum(not r["comparison"]["types"] for r in results), docs),
        "unexpected_fields": sum(len(r["comparison"]["extras"]) for r in results)
        + sum(len(r["comparison"]["shape"]) for r in results),
        "fabricated_accepted_values": fabricated,
        "missing_field_detection": ratio(missing["detected"], missing["total"]),
        "ambiguity_detection": ratio(ambiguity["detected"], ambiguity["total"]),
        "table_row_association": ratio(table_ok, table_rows),
        "full_record_exact_match": ratio(full, docs),
        "rereads": sum(r.get("verification", {}).get("rereads", 0) for r in results),
        "rereads_verified": sum(r.get("verification", {}).get("verified", 0) for r in results),
        "rereads_disagreed": sum(r.get("verification", {}).get("disagreed", 0) for r in results),
        "rereads_inconclusive": sum(
            r.get("verification", {}).get("inconclusive", 0) for r in results
        ),
        "median_seconds": sorted(r.get("seconds", 0) for r in results)[len(results) // 2]
        if results
        else None,
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
    }


def verdicts(summary: dict) -> dict:
    c = CRITERIA
    return {
        "schema_compliance": summary["schema_compliance"] == c["schema_compliance"],
        "type_compliance": summary["type_compliance"] == c["type_compliance"],
        "unexpected_fields": summary["unexpected_fields"] <= c["unexpected_fields"],
        "fabricated_accepted_values": summary["fabricated_accepted_values"]
        <= c["fabricated_accepted_values"],
        "accepted_precision": (summary["accepted_precision"] or 0) >= c["accepted_precision"],
        "recall_clear_printed": (summary["recall_clear_printed"] or 0) >= c["recall_clear_printed"],
        "accepted_critical_exact": (summary["accepted_critical_exact"] or 0)
        >= c["accepted_critical_exact"],
    }


def bag_scores(expected: str, actual: str) -> dict:
    """Order-insensitive text accuracy: columns may be read in another order than they are set."""
    from verify_ocr import edit_distance

    e, a = sorted(expected.split()), sorted(actual.split())
    ours, theirs = Counter(e), Counter(a)
    shared = sum((ours & theirs).values())
    chars_e, chars_a = " ".join(e), " ".join(a)

    return {
        "word_recall": shared / max(len(e), 1),
        "word_precision": shared / max(len(a), 1),
        "cer_bag": edit_distance(list(chars_e), list(chars_a)) / max(len(chars_e), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--tessdata", required=True)
    parser.add_argument("--semantic-dir")
    parser.add_argument(
        "--split",
        default="dev",
        choices=[
            "dev",
            "heldout",
            "heldout2",
            "heldout3",
            "independent",
            "independent2",
            "independent3",
            "all",
        ],
        help="`all` is dev and heldout, the original fifty.",
    )
    parser.add_argument("--mode", default="auto", choices=["auto", "off", "alone"])
    parser.add_argument(
        "--profile",
        choices=["default", "low_resource"],
        help="FSA_OCR_PROFILE for the run; the server this service is for runs low_resource.",
    )
    parser.add_argument("--only", nargs="*", help="document ids")
    parser.add_argument("--text", action="store_true", help="Also score the raw OCR text.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    os.environ.update(
        FSA_RUNTIME_ROLE="ocr",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSDATA_DIR=args.tessdata,
        FSA_API_KEYS="verify:verify-key",
        FSA_RATE_LIMIT_PER_MINUTE="0",
        FSA_OCR_MAX_CONCURRENT="1",
    )
    if args.profile:
        os.environ["FSA_OCR_PROFILE"] = args.profile
        # A profile is judged on its own settings: the repository's `.env` lists every one of
        # them explicitly, and an explicit setting beats the profile. Read from an empty directory.
        import tempfile

        os.chdir(tempfile.mkdtemp(prefix="fsa-verify-cwd-"))
    if args.semantic_dir:
        os.environ.update(
            FSA_OCR_SEMANTIC_ENABLED="true",
            FSA_OCR_SEMANTIC_MODEL_DIR=args.semantic_dir,
            FSA_OCR_SEMANTIC_ACCEPT_ALONE="true" if args.mode == "alone" else "false",
        )
    import field_corpus
    from fastapi.testclient import TestClient

    from app.main import create_app

    if args.split == "independent":
        import field_corpus_independent

        cases = field_corpus_independent.build_all()
    elif args.split == "independent2":
        import field_corpus_independent2

        cases = field_corpus_independent2.build_all()
    elif args.split == "independent3":
        import field_corpus_independent3

        cases = field_corpus_independent3.build_all()
    else:
        cases = [
            c
            for c in field_corpus.build_all()
            if c.split == args.split or (args.split == "all" and c.split in ("dev", "heldout"))
        ]
    if args.only:
        cases = [c for c in cases if c.id in args.only]
    semantic_option = "off" if args.mode == "off" or not args.semantic_dir else "auto"

    results = []
    with TestClient(create_app(), headers={"X-API-Key": "verify-key"}) as client:
        for case in cases:
            data, extension = field_corpus.render(case)
            options = {**case.options, "evidence": "detailed", "semantic": semantic_option}
            started = time.perf_counter()
            response = client.post(
                URL,
                files={"file": (f"doc.{extension}", data, "application/octet-stream")},
                data={"schema": json.dumps(case.schema), "options": json.dumps(options)},
            )
            seconds = time.perf_counter() - started
            if response.status_code != 200:
                empty = {"rows": [], "extras": [], "shape": ["http"], "types": [], "injected": []}
                results.append(
                    {
                        "id": case.id, "kind": case.kind, "quality": case.quality,
                        "http": response.status_code, "error": response.json(),
                        "comparison": empty,
                    }
                )  # fmt: skip
                print(
                    f"{case.id:28} HTTP {response.status_code} {response.json()['error']['code']}"
                )
                continue
            body = response.json()
            comparison = compare(case, body)
            record = {
                "id": case.id, "split": case.split, "kind": case.kind, "format": case.fmt,
                "quality": case.quality, "traits": case.traits, "seconds": round(seconds, 2),
                "status": body["meta"]["status"], "semantic": body["meta"]["semantic"]["status"],
                "verification": body["meta"]["verification"],
                "comparison": comparison,
            }  # fmt: skip
            if args.text:
                raw = client.post(
                    "/api/v1/ocr/extract",
                    files={"file": (f"doc.{extension}", data, "application/octet-stream")},
                    data={"detail": "page"},
                ).json()
                actual = "\n".join(p["text"] for p in raw["data"])
                record["text"] = bag_scores(case.reference_text(), actual)
            results.append(record)

            counts = Counter(r["verdict"] for r in comparison["rows"])
            print(
                f"{case.id:28} {case.fmt:10} {seconds:5.1f}s {body['meta']['status']:16} "
                f"ok {counts['correct'] + counts['correct_null']:3}/{len(comparison['rows']):3} "
                f"wrong {counts['wrong']} abst {counts['abstained']} "
                f"halluc {counts['hallucinated']}"
                f" extra {len(comparison['extras'])}"
            )

    summary = summarise([r for r in results if "split" in r])
    glyph = glyph_report([r for r in results if "split" in r])
    verdict = verdicts(summary)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == "darwin" else 1024
    report = {
        "criteria": CRITERIA,
        "criteria_sha256": hashlib.sha256(
            json.dumps(CRITERIA, sort_keys=True).encode()
        ).hexdigest(),
        "split": args.split,
        "mode": args.mode,
        "semantic_dir": bool(args.semantic_dir),
        "summary": summary,
        "glyph": glyph,
        "verdict": verdict,
        "all_criteria_met": all(verdict.values()),
        "host": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "load_at_end": [round(x, 1) for x in os.getloadavg()],
            "peak_rss_mb_service": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale / 1e6, 1
            ),
            "peak_rss_mb_largest_child": round(kids.ru_maxrss / scale / 1e6, 1),
        },
        "documents": results,
    }
    print(
        "\n" + json.dumps({k: report[k] for k in ("split", "mode", "summary", "verdict")}, indent=1)
    )
    print("ALL CRITERIA MET" if report["all_criteria_met"] else "CRITERIA NOT MET")
    if args.output:
        args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
