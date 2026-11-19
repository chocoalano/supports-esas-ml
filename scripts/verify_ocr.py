#!/usr/bin/env python3
"""Real OCR, real Tesseract, real PDFium, through the real HTTP route - against ground truth.

    PYTHONPATH=. .venv/bin/python scripts/verify_ocr.py --tessdata <dir> [--output result.json]

Every document is synthetic and made here from text written down in this file *before* anything
was run. Nothing is a real person's document. What is measured is whether the service gives
back the text that was put in, how far off it is, and how long it took - on printed text drawn
with Pillow's bundled font, which is cleaner than a camera or a scanner. A pass here says the
pipeline works; it does not say what accuracy production documents will get.

ACCEPTANCE CRITERIA (fixed before the first run; the expected texts below are not edited to fit
what the engine returns):

  clean   printed text, upright, good contrast:  CER <= 3%  and every number in `numbers`
          present exactly as written.
  hard    rotated a quarter or half turn, tilted 5 degrees, faded, or a scanned PDF page:
          CER <= 10%  and at least 75% of `numbers` present exactly. Reported separately and
          never folded into the clean figure.
  native  a PDF's own text layer: exact (CER 0), method `native`, confidence null, and the OCR
          engine was not used.
  empty   a blank image or page: status `no_text`, empty text, no lines.
  routing each page of a mixed PDF takes the method its content calls for.

CER is Levenshtein distance over characters divided by the length of the expected text, after
collapsing runs of whitespace; WER is the same over whitespace-separated words.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# --- ground truth ------------------------------------------------------------------------------

ID_LETTER = [
    "Surat Keterangan Nomor 045/SK/III/2026",
    "Dengan ini menerangkan bahwa karyawan atas nama Budi Santoso",
    "telah bekerja pada divisi Gudang sejak 14 Maret 2021.",
    "Gaji pokok yang diterima sebesar Rp 7.500.000,00 per bulan.",
    "Surat ini dibuat pada tanggal 02 April 2026 di Jakarta.",
]
EN_LETTER = [
    "Delivery Note No. DN-2026-0187",
    "Please confirm that 24 cartons were received in good condition",
    "on 11 March 2026 at the main warehouse. The total weight is 318.5 kg.",
    "Contact the logistics office if any item is missing or damaged.",
]
INVOICE = [
    "Faktur Penjualan No: INV/2026/0042",
    "Tanggal: 14 Maret 2026",
    "Barang 12 x Rp 85.000,00 = Rp 1.020.000,00",
    "PPN 11% Rp 112.200,00",
    "Total Rp 1.132.200,00 (lunas)",
    "Terima kasih. Thank you for your business.",
]
MIXED = [
    "Laporan Bulanan / Monthly Report - Maret 2026",
    "Jumlah karyawan hadir: 148 of 152 employees present",
    "Keterlambatan / Late arrivals: 7 orang (4,6%)",
    "Catatan: all figures are provisional until 05/04/2026.",
]
NUMBERS = {
    "id_letter": ["045/SK/III/2026", "14 Maret 2021", "7.500.000,00", "02 April 2026"],
    "en_letter": ["DN-2026-0187", "24", "11 March 2026", "318.5"],
    "invoice": [
        "INV/2026/0042",
        "14 Maret 2026",
        "85.000,00",
        "1.020.000,00",
        "112.200,00",
        "1.132.200,00",
        "11%",
    ],
    "mixed": ["148", "152", "4,6%", "05/04/2026", "Maret 2026"],
}
NATIVE_PAGES = [
    ["Nomor: INV/2026/001", "Total Rp 1.250.000,00 (lunas)"],
    ["Halaman kedua berisi rincian pengiriman barang.", "Berat total 318,5 kg untuk 24 karton."],
    ["Halaman ketiga: tanggal jatuh tempo 30 April 2026."],
]
SCAN_PAGES = [INVOICE, ID_LETTER, EN_LETTER]
THRESHOLDS = {"clean": (0.03, 1.0), "hard": (0.10, 0.75)}

# --- measurement -------------------------------------------------------------------------------


def normalise(text: str) -> str:
    return " ".join(text.split())


def edit_distance(a: list, b: list) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, start=1):
        current = [i]
        for j, right in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left != right))
            )
        previous = current

    return previous[-1]


def cer(expected: str, actual: str) -> float:
    expected, actual = normalise(expected), normalise(actual)

    return edit_distance(list(expected), list(actual)) / max(len(expected), 1)


def wer(expected: str, actual: str) -> float:
    words = expected.split()

    return edit_distance(words, actual.split()) / max(len(words), 1)


def exact_numbers(numbers: list[str], actual: str) -> float:
    return sum(number in actual for number in numbers) / len(numbers) if numbers else 1.0


# --- the run -----------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--tessdata", required=True, help="Directory holding ind/eng/osd traineddata."
    )
    parser.add_argument("--output", type=Path, help="Write the full result as JSON here.")
    args = parser.parse_args()

    os.environ.update(
        FSA_RUNTIME_ROLE="ocr",
        FSA_OCR_ENABLED="true",
        FSA_OCR_TESSDATA_DIR=args.tessdata,
        FSA_API_KEYS="verify:verify-key",
        FSA_RATE_LIMIT_PER_MINUTE="0",
    )

    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests import ocr_samples as samples

    def page(lines, **kw):
        return samples.render_text(
            lines, size=(1700, 2200), font_px=46, margin=110, line_gap=1.8, **kw
        )

    pictures = {
        "id_letter": page(ID_LETTER),
        "en_letter": page(EN_LETTER),
        "invoice": page(INVOICE),
        "mixed": page(MIXED),
    }
    results: list[dict] = []

    with TestClient(create_app(), headers={"X-API-Key": "verify-key"}) as client:
        health = client.get("/api/v1/ocr/ready").json()
        if health["status"] != "ready":
            raise SystemExit(f"OCR is not ready: {health}")

        def run(
            name,
            kind,
            data,
            expected_pages,
            *,
            mode="auto",
            numbers=None,
            languages=None,
            expect_methods=None,
            ctype="application/octet-stream",
        ):
            form = {
                "detail": "line",
                "mode": mode,
                **({"languages": languages} if languages else {}),
            }
            started = time.perf_counter()
            response = client.post(
                "/api/v1/ocr/extract", files={"file": (name, data, ctype)}, data=form
            )
            seconds = time.perf_counter() - started
            row = {
                "name": name,
                "class": kind,
                "http": response.status_code,
                "seconds": round(seconds, 2),
                "bytes": len(data),
            }
            if response.status_code != 200:
                row.update(verdict="FAIL", reason=response.json())
                results.append(row)
                return

            body = response.json()
            pages = body["data"]
            actual = "\n".join(p["text"] for p in pages)
            expected = "\n".join("\n".join(lines) for lines in expected_pages)
            row.update(
                methods=[p["method"] for p in pages],
                statuses=[p["status"] for p in pages],
                confidence=[p["confidence"] for p in pages],
                rotation=[p["rotation_applied"] for p in pages],
                warnings=[w for p in pages for w in p["warnings"]],
                expected=expected,
                actual=actual,
                engine=f"{body['meta']['engine']} {body['meta']['engine_version']}",
            )
            ok = True
            if kind in ("clean", "hard"):
                max_cer, min_numbers = THRESHOLDS[kind]
                row["cer"] = round(cer(expected, actual), 4)
                row["wer"] = round(wer(expected, actual), 4)
                row["numbers_exact"] = round(exact_numbers(numbers or [], actual), 3)
                ok = row["cer"] <= max_cer and row["numbers_exact"] >= min_numbers
                row["criterion"] = f"CER<={max_cer:.0%} numbers>={min_numbers:.0%}"
            elif kind == "native":
                row["cer"] = round(cer(expected, actual), 4)
                ok = (
                    row["cer"] == 0
                    and all(m == "native" for m in row["methods"])
                    and all(c is None for c in row["confidence"])
                )
                row["criterion"] = "CER=0, native, confidence null"
            elif kind == "empty":
                ok = all(s == "no_text" for s in row["statuses"]) and actual == ""
                row["criterion"] = "no_text, empty"
            if expect_methods is not None:
                ok = ok and row["methods"] == expect_methods
                row["criterion"] = row.get("criterion", "") + f" methods={expect_methods}"
            row["verdict"] = "PASS" if ok else "FAIL"
            results.append(row)

        # ---- PNG
        for key, languages in (
            ("id_letter", "ind"),
            ("en_letter", "eng"),
            ("invoice", "ind,eng"),
            ("mixed", "ind,eng"),
        ):
            truth = {
                "id_letter": ID_LETTER,
                "en_letter": EN_LETTER,
                "invoice": INVOICE,
                "mixed": MIXED,
            }[key]
            run(
                f"{key}.png",
                "clean",
                samples.png(pictures[key]),
                [truth],
                numbers=NUMBERS[key],
                languages=languages,
            )
        run(
            "invoice_default_languages.png",
            "clean",
            samples.png(pictures["invoice"]),
            [INVOICE],
            numbers=NUMBERS["invoice"],
        )
        for degrees in (90, 180, 270):
            run(
                f"invoice_rot{degrees}.png",
                "hard",
                samples.png(samples.rotated(pictures["invoice"], degrees)),
                [INVOICE],
                numbers=NUMBERS["invoice"],
            )
        run(
            "invoice_skew5.png",
            "hard",
            samples.png(samples.rotated(pictures["invoice"], 5)),
            [INVOICE],
            numbers=NUMBERS["invoice"],
        )
        run(
            "invoice_skew-4.png",
            "hard",
            samples.png(samples.rotated(pictures["invoice"], -4)),
            [INVOICE],
            numbers=NUMBERS["invoice"],
        )
        run(
            "invoice_lowcontrast.png",
            "hard",
            samples.png(samples.low_contrast(pictures["invoice"])),
            [INVOICE],
            numbers=NUMBERS["invoice"],
        )
        run(
            "invoice_transparent.png",
            "clean",
            samples.png_rgba_transparent_text(INVOICE),
            [INVOICE],
            numbers=NUMBERS["invoice"],
        )
        run("blank.png", "empty", samples.png(page([])), [[]])

        # ---- PDF
        run("native_3_pages.pdf", "native", samples.digital_pdf(*NATIVE_PAGES), NATIVE_PAGES)
        run(
            "scanned_1_page.pdf",
            "hard",
            samples.scanned_pdf(pictures["invoice"]),
            [INVOICE],
            numbers=NUMBERS["invoice"],
            expect_methods=["ocr"],
        )
        scans = samples.scanned_pdf(*[page(p) for p in SCAN_PAGES])
        run(
            "scanned_3_pages.pdf",
            "hard",
            scans,
            SCAN_PAGES,
            numbers=NUMBERS["invoice"] + NUMBERS["id_letter"] + NUMBERS["en_letter"],
            expect_methods=["ocr", "ocr", "ocr"],
        )
        mixed_pdf = samples.build_pdf(
            [
                samples.PdfPage(text=NATIVE_PAGES[0]),
                samples.PdfPage(image=page(INVOICE)),
                samples.PdfPage(text=NATIVE_PAGES[2]),
            ]
        )
        run(
            "mixed_digital_scanned.pdf",
            "hard",
            mixed_pdf,
            [NATIVE_PAGES[0], INVOICE, NATIVE_PAGES[2]],
            numbers=NUMBERS["invoice"],
            expect_methods=["native", "ocr", "native"],
        )
        with_blank = samples.build_pdf(
            [
                samples.PdfPage(text=NATIVE_PAGES[0]),
                samples.PdfPage(),
                samples.PdfPage(text=NATIVE_PAGES[2]),
            ]
        )
        run(
            "with_blank_page.pdf",
            "hard",
            with_blank,
            [NATIVE_PAGES[0], [], NATIVE_PAGES[2]],
            expect_methods=["native", "ocr", "native"],
            numbers=[],
        )

        # ---- a page with a text layer AND text in a picture
        picture = samples.render_text(
            ["Catatan gudang: 24 karton diterima", "Berat 318,5 kg"], size=(1600, 900)
        )
        hybrid = samples.build_pdf(
            [samples.PdfPage(text=NATIVE_PAGES[0], image=picture, image_box=(72, 220, 400, 225))]
        )
        run(
            "hybrid_text_and_picture.pdf",
            "hard",
            hybrid,
            [NATIVE_PAGES[0] + ["Catatan gudang: 24 karton diterima", "Berat 318,5 kg"]],
            numbers=["INV/2026/001", "1.250.000,00", "24", "318,5"],
            expect_methods=["hybrid"],
        )

    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss is bytes on macOS, KiB on Linux
    summary = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "engine": next((r["engine"] for r in results if "engine" in r), "?"),
            "tessdata": sorted(p.name for p in Path(args.tessdata).glob("*.traineddata")),
            "peak_rss_mb_service": round(usage.ru_maxrss / scale / 1e6, 1),
            "peak_rss_mb_largest_child": round(children.ru_maxrss / scale / 1e6, 1),
            "cpu_seconds_children": round(children.ru_utime + children.ru_stime, 1),
        },
        "thresholds": {k: {"max_cer": v[0], "min_numbers": v[1]} for k, v in THRESHOLDS.items()},
        "results": results,
    }
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    columns = ("document", "class", "http", "verdict", "CER", "WER", "nums", "secs")
    print(
        f"{columns[0]:32} {columns[1]:6} {columns[2]:>4} {columns[3]:7} "
        f"{columns[4]:>7} {columns[5]:>7} {columns[6]:>5} {columns[7]:>6}  methods / conf"
    )
    for row in results:
        print(
            f"{row['name']:32} {row['class']:6} {row['http']:>4} {row['verdict']:7} "
            f"{row.get('cer', float('nan')):>7.2%} {row.get('wer', float('nan')):>7.2%} "
            f"{row.get('numbers_exact', float('nan')):>5.0%} {row['seconds']:>6}  "
            f"{','.join(row.get('methods', []))} {[c for c in row.get('confidence', [])]}"
        )
    for klass in ("clean", "hard", "native", "empty"):
        group = [r for r in results if r["class"] == klass]
        if group:
            cers = [r["cer"] for r in group if "cer" in r]
            print(
                f"  {klass:6} {sum(r['verdict'] == 'PASS' for r in group)}/{len(group)} pass"
                + (f", mean CER {sum(cers) / len(cers):.2%}, worst {max(cers):.2%}" if cers else "")
            )
    print(json.dumps(summary["environment"]))
    if any(r["verdict"] != "PASS" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
