#!/usr/bin/env python3
"""What extracting fields costs on this host: latency by stage, large schemas, concurrency.

    PYTHONPATH=. .venv/bin/python scripts/benchmark_fields.py --tessdata <dir> --semantic-dir <dir>

Characteristics of *this machine* on *synthetic documents*, not a capacity certificate. The
numbers move with the CPU and with whatever else the host is doing, which is why the load
average is recorded with them.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

URL = "/api/v1/ocr/extract-fields"


def summarise(values: list[float]) -> dict:
    ordered = sorted(values)

    return {
        "n": len(values),
        "median_s": round(statistics.median(values), 2),
        "p95_s": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 2),
        "min_s": round(ordered[0], 2),
        "max_s": round(ordered[-1], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tessdata", required=True)
    parser.add_argument("--semantic-dir", required=True)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--with-face", action="store_true", help="Also measure Face beside it.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    os.environ.update(
        FSA_RUNTIME_ROLE="all" if args.with_face else "ocr",
        FSA_WARM_UP_ON_STARTUP="true" if args.with_face else "false",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSDATA_DIR=args.tessdata,
        FSA_OCR_SEMANTIC_ENABLED="true",
        FSA_OCR_SEMANTIC_MODEL_DIR=args.semantic_dir,
        FSA_API_KEYS="bench:bench-key",
        FSA_RATE_LIMIT_PER_MINUTE="0",
        FSA_OCR_MAX_CONCURRENT="2",
        FSA_OCR_EXTRACT_MAX_CONCURRENT="1",
        FSA_OCR_EXTRACT_MAX_QUEUED="3",
        FSA_OCR_QUEUE_TIMEOUT_SECONDS="60",
    )
    import field_corpus
    from fastapi.testclient import TestClient

    from app.main import create_app

    cases = {c.id: c for c in field_corpus.build_all()}
    small = cases["dev-05-invoice"]
    two_pages = cases["heldout-20-invoice_2p"]
    small_png, _ = field_corpus.render(small)
    two_pdf, _ = field_corpus.render(two_pages)

    # a large dynamic schema: the invoice's own fields among 160 fields the document never names
    big = dict(small.schema)
    for index in range(160):
        big[f"campo_{index:03d}"] = {"type": "string", "description": f"nilai nomor {index}"}
    report: dict = {"scenarios": {}}

    def post(client, data, schema, **options):
        started = time.perf_counter()
        response = client.post(
            URL,
            files={"file": ("d", data, "application/octet-stream")},
            data={"schema": json.dumps(schema), "options": json.dumps(options)},
        )
        return response, time.perf_counter() - started

    with TestClient(create_app(), headers={"X-API-Key": "bench-key"}) as client:
        post(client, small_png, small.schema)  # warm-up: process start, model load

        def run(name: str, data: bytes, schema: dict, **options) -> None:
            times, parts = [], []
            for _ in range(args.repeat):
                response, seconds = post(client, data, schema, **options)
                assert response.status_code == 200, response.text
                times.append(seconds)
                parts.append(response.json()["meta"]["timings"])
            stats = summarise(times)
            stats["ocr_ms_median"] = int(statistics.median(p["ocr_ms"] for p in parts))
            stats["match_ms_median"] = int(statistics.median(p["match_ms"] for p in parts))
            report["scenarios"][name] = stats

        started = []
        for _ in range(args.repeat):
            t = time.perf_counter()
            r = client.post("/api/v1/ocr/extract", files={"file": ("d", small_png, "image/png")})
            assert r.status_code == 200
            started.append(time.perf_counter() - t)
        report["scenarios"]["raw_ocr_png_1_page"] = summarise(started)

        run("fields_1_page_lexicon_only", small_png, small.schema, semantic="off")
        run("fields_1_page_with_model", small_png, small.schema, semantic="auto")
        run("fields_2_page_scanned_pdf", two_pdf, two_pages.schema)
        run("fields_168_field_schema", small_png, big)

        # four at once against two OCR slots and one matching slot, queue of three
        outcomes: list[tuple[int, float]] = []

        def one() -> None:
            response, seconds = post(client, small_png, small.schema)
            outcomes.append((response.status_code, seconds))

        solo = report["scenarios"]["fields_1_page_with_model"]["median_s"]
        started_at = time.perf_counter()
        threads = [threading.Thread(target=one) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        wall = time.perf_counter() - started_at
        report["scenarios"]["four_at_once"] = {
            "wall_s": round(wall, 2),
            "sequential_estimate_s": round(4 * solo, 2),
            "statuses": sorted(s for s, _ in outcomes),
            "each_s": sorted(round(t, 2) for _, t in outcomes),
        }

        # a burst larger than OCR slots + queue: the surplus is refused at once, with Retry-After
        refused: list[tuple[int, float, str | None]] = []

        def burst() -> None:
            t = time.perf_counter()
            response = client.post(
                URL,
                files={"file": ("d", small_png, "application/octet-stream")},
                data={"schema": json.dumps(small.schema)},
            )
            refused.append(
                (response.status_code, time.perf_counter() - t, response.headers.get("retry-after"))
            )

        threads = [threading.Thread(target=burst) for _ in range(12)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        report["scenarios"]["burst_of_twelve"] = {
            "served": sum(1 for s, *_ in refused if s == 200),
            "refused_503": sum(1 for s, *_ in refused if s == 503),
            "refusal_seconds_max": round(max((t for s, t, _ in refused if s == 503), default=0), 2),
            "retry_after": sorted({r for s, _, r in refused if s == 503}),
        }

        if args.with_face:
            from smoke_face import enrolled_person
            from smoke_face import png as encode

            _, enrolment, capture = enrolled_person()
            files = [
                *[
                    ("images", (f"r{i}.png", encode(img), "image/png"))
                    for i, img in enumerate(enrolment)
                ],
                ("image", ("c.png", encode(capture), "image/png")),
            ]

            def face() -> float:
                started = time.perf_counter()
                response = client.post("/api/v1/face/verify-image", files=files)
                assert response.status_code == 200, response.text
                return time.perf_counter() - started

            face()
            alone = [face() for _ in range(4)]
            stop = threading.Event()

            def keep_extracting() -> None:
                while not stop.is_set():
                    post(client, two_pdf, two_pages.schema)

            loaders = [threading.Thread(target=keep_extracting) for _ in range(2)]
            [t.start() for t in loaders]
            time.sleep(1.0)
            busy = [face() for _ in range(4)]
            stop.set()
            [t.join() for t in loaders]
            report["scenarios"]["face_verify_image_beside_two_extract_fields_requests"] = {
                "alone": summarise(alone),
                "with_extraction_running": summarise(busy),
                "slowdown_median": round(statistics.median(busy) / statistics.median(alone), 2),
            }

    mine = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == "darwin" else 1024
    report["host"] = {
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "load_average_at_end": [round(x, 1) for x in os.getloadavg()],
        "peak_rss_mb_service_with_model": round(mine.ru_maxrss / scale / 1e6, 1),
        "peak_rss_mb_largest_child": round(kids.ru_maxrss / scale / 1e6, 1),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
