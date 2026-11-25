#!/usr/bin/env python3
"""What OCR costs on this host: latency, throughput, queueing, memory, and the neighbours.

    PYTHONPATH=. .venv/bin/python scripts/benchmark_ocr.py --tessdata <dir> [--with-face]

Characteristics of *this machine* on *synthetic printed pages*, not a capacity certificate:
sizing a production host from it is a decision for whoever owns that host. The numbers move
with the CPU, the other work on it, and the documents.

Scenarios: one PNG; one scanned PDF page; a native PDF of ten pages; a scanned PDF of five;
two requests at once against a limit of two; a full queue; and - with --with-face - an
attendance check on the real Face model while OCR is busy, against the same check alone.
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--tessdata", required=True)
    parser.add_argument(
        "--with-face",
        action="store_true",
        help="Also measure Face beside OCR. Needs the two photographs of scripts/smoke_face.py "
        "(FSA_SMOKE_IMAGES) and a Face engine that loads (FSA_FACE_MODEL_DIR, "
        "FSA_FACE_MODEL_LICENSE_ACK).",
    )
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.with_face:
        from smoke_face import require_images

        require_images()

    os.environ.update(
        FSA_RUNTIME_ROLE="all" if args.with_face else "ocr",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSDATA_DIR=args.tessdata,
        FSA_API_KEYS="bench:bench-key",
        FSA_RATE_LIMIT_PER_MINUTE="0",
        FSA_OCR_MAX_CONCURRENT="2",
        FSA_OCR_MAX_QUEUED="4",
        FSA_OCR_QUEUE_TIMEOUT_SECONDS="30",
        FSA_WARM_UP_ON_STARTUP="true" if args.with_face else "false",
    )
    from fastapi.testclient import TestClient

    from app.api.deps import get_ocr_gate
    from app.main import create_app
    from app.services.ocr.gate import OcrGate
    from tests import ocr_samples as samples

    def page(lines):
        return samples.render_text(lines, size=(1700, 2200), font_px=46, margin=110, line_gap=1.8)

    invoice = [
        "Faktur Penjualan No: INV/2026/0042",
        "Tanggal: 14 Maret 2026",
        "Barang 12 x Rp 85.000,00 = Rp 1.020.000,00",
        "Total Rp 1.132.200,00 (lunas)",
    ]
    documents = {
        "png_1_page": samples.png(page(invoice)),
        "scanned_pdf_1_page": samples.scanned_pdf(page(invoice)),
        "native_pdf_10_pages": samples.digital_pdf(
            *[
                [f"Halaman {n} berisi teks digital yang cukup panjang untuk dibaca."]
                for n in range(1, 11)
            ]
        ),
        "scanned_pdf_5_pages": samples.scanned_pdf(*[page(invoice)] * 5),
    }
    pages = {
        "png_1_page": 1,
        "scanned_pdf_1_page": 1,
        "native_pdf_10_pages": 10,
        "scanned_pdf_5_pages": 5,
    }
    report: dict = {"scenarios": {}}

    def post(client, data, **form):
        started = time.perf_counter()
        response = client.post(
            "/api/v1/ocr/extract",
            files={"file": ("doc", data, "application/octet-stream")},
            data=form,
        )

        return response, time.perf_counter() - started

    with TestClient(create_app(), headers={"X-API-Key": "bench-key"}) as client:
        post(client, documents["png_1_page"])  # warm-up: first spawn, first import

        for name, data in documents.items():
            times = []
            for _ in range(args.repeat if pages[name] <= 5 else max(3, args.repeat // 2)):
                response, seconds = post(client, data)
                assert response.status_code == 200, response.text
                times.append(seconds)
            stats = summarise(times)
            stats["pages"] = pages[name]
            stats["pages_per_second"] = round(pages[name] / stats["median_s"], 2)
            report["scenarios"][name] = stats

        # two at once, against a limit of two
        data = documents["scanned_pdf_5_pages"]
        solo = report["scenarios"]["scanned_pdf_5_pages"]["median_s"]
        times: list[float] = []

        def one():
            response, seconds = post(client, data)
            assert response.status_code == 200
            times.append(seconds)

        started = time.perf_counter()
        threads = [threading.Thread(target=one) for _ in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        wall = time.perf_counter() - started
        report["scenarios"]["two_concurrent_scanned_5_pages"] = {
            "wall_s": round(wall, 2),
            "each_s": [round(t, 2) for t in times],
            "one_alone_s": solo,
            "throughput_gain_vs_sequential": round(2 * solo / wall, 2),
            "pages_per_second": round(10 / wall, 2),
        }

        # a full queue: one slot, one place to wait, four at once
        small = OcrGate(max_concurrent=1, max_queued=1, queue_timeout=30)
        client.app.dependency_overrides[get_ocr_gate] = lambda: small
        outcomes: list[tuple[int, float, str | None]] = []

        def burst():
            response, seconds = post(client, documents["scanned_pdf_1_page"])
            outcomes.append(
                (response.status_code, round(seconds, 2), response.headers.get("retry-after"))
            )

        threads = [threading.Thread(target=burst) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        client.app.dependency_overrides.pop(get_ocr_gate)
        report["scenarios"]["queue_saturation_1_slot_1_waiting_4_requests"] = {
            "served": sum(1 for s, *_ in outcomes if s == 200),
            "refused_503": sum(1 for s, *_ in outcomes if s == 503),
            "refusal_seconds": sorted(t for s, t, _ in outcomes if s == 503),
            "retry_after": sorted({r for s, _, r in outcomes if s == 503}),
            "served_seconds": sorted(t for s, t, _ in outcomes if s == 200),
        }

        if args.with_face:
            from smoke_face import enrolled_person
            from smoke_face import png as encode

            person, enrolment, capture = enrolled_person()
            references = [
                ("images", (f"r{i}.png", encode(img), "image/png"))
                for i, img in enumerate(enrolment)
            ]
            files = [*references, ("image", ("c.png", encode(capture), "image/png"))]

            def face():
                started = time.perf_counter()
                response = client.post("/api/v1/face/verify-image", files=files)
                assert response.status_code == 200, response.text
                return time.perf_counter() - started

            face()  # warm
            alone = [face() for _ in range(4)]
            busy_times: list[float] = []
            stop = threading.Event()

            def keep_ocr_busy():
                while not stop.is_set():
                    post(client, documents["scanned_pdf_5_pages"])

            loaders = [threading.Thread(target=keep_ocr_busy) for _ in range(2)]
            [t.start() for t in loaders]
            time.sleep(1.0)
            busy_times = [face() for _ in range(4)]
            stop.set()
            [t.join() for t in loaders]
            report["scenarios"]["face_verify_image_beside_two_ocr_requests"] = {
                "alone": summarise(alone),
                "with_ocr_running": summarise(busy_times),
                "slowdown_median": round(
                    statistics.median(busy_times) / statistics.median(alone), 2
                ),
            }

    usage = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == "darwin" else 1024
    report["host"] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "load_average_at_end": [round(x, 1) for x in os.getloadavg()],
        "peak_rss_mb_service_process": round(usage.ru_maxrss / scale / 1e6, 1),
        "peak_rss_mb_largest_tesseract_child": round(kids.ru_maxrss / scale / 1e6, 1),
        "tesseract_cpu_seconds": round(kids.ru_utime + kids.ru_stime, 1),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
