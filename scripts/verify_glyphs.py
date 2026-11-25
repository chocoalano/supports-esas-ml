#!/usr/bin/env python
"""Measure how well the look-alike characters O/0 and I/l/1 are told apart, font by font.

Random identifiers full of look-alikes are drawn in many fonts, read by the real Tesseract, and
then looked at again by `app.services.ocr.glyphs`. Two things are reported per font:

  * soundness  - whenever the picture names a set of characters, is the true one in it?
                 This does not depend on the engine and must be 100%: a wrong set is a wrong
                 correction waiting to happen;
  * outcome    - for every look-alike the engine misread: fixed, held for a person, or missed;
                 and for every one it read right: left alone, or (never) broken.

Fonts come from the machine this runs on (macOS system fonts here); a font that is not installed
is skipped and said so. Nothing is copied from them. Fonts are split into sets so that the rules
can be developed on one and measured on another (`--set dev|blind|blind2|blind3|blind4|blind5`):

    .venv/bin/python scripts/verify_glyphs.py --tessdata <dir> --set blind
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# The repository, wherever this is run from: it needed `PYTHONPATH=.` and said so only in the
# docstring, so `--help` from any other directory was an ImportError.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import Settings  # noqa: E402
from app.services.ocr import glyphs  # noqa: E402
from app.services.ocr.lifecycle import Deadline  # noqa: E402
from app.services.ocr.tesseract import TesseractEngine  # noqa: E402

SUPP = "/System/Library/Fonts/Supplemental/"
SYS = "/System/Library/Fonts/"
DEV = {
    "pillow-default": None,
    "Arial": (SUPP + "Arial.ttf", 0),
    "Helvetica": (SYS + "Helvetica.ttc", 0),
    "Verdana": (SUPP + "Verdana.ttf", 0),
    "Tahoma": (SUPP + "Tahoma.ttf", 0),
    "Georgia": (SUPP + "Georgia.ttf", 0),
    "Times New Roman": (SUPP + "Times New Roman.ttf", 0),
    "Courier New": (SUPP + "Courier New.ttf", 0),
    "Menlo": (SYS + "Menlo.ttc", 0),
    "Trebuchet MS": (SUPP + "Trebuchet MS.ttf", 0),
}
#: Never looked at while the rules were written.
BLIND = {
    "Charter": (SUPP + "Charter.ttc", 0),
    "Baskerville": (SUPP + "Baskerville.ttc", 0),
    "Gill Sans": (SUPP + "GillSans.ttc", 0),
    "Futura": (SUPP + "Futura.ttc", 0),
    "Avenir": (SYS + "Avenir.ttc", 0),
    "Optima": (SYS + "Optima.ttc", 0),
    "Lucida Grande": (SYS + "LucidaGrande.ttc", 0),
    "Geneva": (SYS + "Geneva.ttf", 0),
    "Monaco": (SYS + "Monaco.ttf", 0),
    "Andale Mono": (SUPP + "Andale Mono.ttf", 0),
    "Rockwell": (SUPP + "Rockwell.ttc", 0),
    "American Typewriter": (SUPP + "AmericanTypewriter.ttc", 0),
    "SF Pro": (SYS + "SFNS.ttf", 0),
    "New York": (SYS + "NewYork.ttf", 0),
    "Comic Sans MS": (SUPP + "Comic Sans MS.ttf", 0),
    "Hoefler Text": (SUPP + "Hoefler Text.ttc", 0),
}
#: A second blind set: fonts none of the rules or thresholds was ever looked at against.
BLIND2 = {
    "Athelas": (SUPP + "Athelas.ttc", 0),
    "Bodoni 72": (SUPP + "Bodoni 72.ttc", 0),
    "Cochin": (SUPP + "Cochin.ttc", 0),
    "Didot": (SUPP + "Didot.ttc", 0),
    "Galvji": (SUPP + "Galvji.ttc", 0),
    "Iowan Old Style": (SUPP + "Iowan Old Style.ttc", 0),
    "Marion": (SUPP + "Marion.ttc", 0),
    "Microsoft Sans Serif": (SUPP + "Microsoft Sans Serif.ttf", 0),
    "Impact": (SUPP + "Impact.ttf", 0),
    "Helvetica Neue": (SYS + "HelveticaNeue.ttc", 0),
    "Avenir Next": (SYS + "Avenir Next.ttc", 0),
    "Courier": (SYS + "Courier.ttc", 0),
    "SF Mono": (SYS + "SFNSMono.ttf", 0),
    "Palatino": (SYS + "Palatino.ttc", 0),
    "Copperplate": (SUPP + "Copperplate.ttc", 0),
}
#: A third blind set, measured on the final code: the bold, italic and narrow cuts that real
#: documents are full of, none of which any rule was ever looked at against.
BLIND3 = {
    "Arial Bold": (SUPP + "Arial Bold.ttf", 0),
    "Arial Italic": (SUPP + "Arial Italic.ttf", 0),
    "Arial Narrow": (SUPP + "Arial Narrow.ttf", 0),
    "Arial Rounded Bold": (SUPP + "Arial Rounded Bold.ttf", 0),
    "Georgia Bold": (SUPP + "Georgia Bold.ttf", 0),
    "Georgia Italic": (SUPP + "Georgia Italic.ttf", 0),
    "Verdana Bold": (SUPP + "Verdana Bold.ttf", 0),
    "Tahoma Bold": (SUPP + "Tahoma Bold.ttf", 0),
    "Times New Roman Bold": (SUPP + "Times New Roman Bold.ttf", 0),
    "Times New Roman Italic": (SUPP + "Times New Roman Italic.ttf", 0),
    "Courier New Bold": (SUPP + "Courier New Bold.ttf", 0),
    "Trebuchet MS Bold": (SUPP + "Trebuchet MS Bold.ttf", 0),
    "Comic Sans MS Bold": (SUPP + "Comic Sans MS Bold.ttf", 0),
}
#: A fourth blind set, measured on the final code: the other faces inside font collections (bold,
#: italic, medium cuts of fonts the earlier sets used only in their regular face).
BLIND4 = {
    "Palatino (2)": (SYS + "Palatino.ttc", 1),
    "Palatino (3)": (SYS + "Palatino.ttc", 2),
    "Avenir Next (2)": (SYS + "Avenir Next.ttc", 1),
    "Helvetica Neue (2)": (SYS + "HelveticaNeue.ttc", 1),
    "Optima (2)": (SYS + "Optima.ttc", 1),
    "Menlo (2)": (SYS + "Menlo.ttc", 1),
    "Gill Sans (2)": (SUPP + "GillSans.ttc", 1),
    "Baskerville (2)": (SUPP + "Baskerville.ttc", 1),
    "Charter (2)": (SUPP + "Charter.ttc", 1),
    "Cochin (2)": (SUPP + "Cochin.ttc", 1),
    "Iowan Old Style (2)": (SUPP + "Iowan Old Style.ttc", 1),
    "Futura (2)": (SUPP + "Futura.ttc", 1),
    "American Typewriter (2)": (SUPP + "AmericanTypewriter.ttc", 1),
    "Rockwell (2)": (SUPP + "Rockwell.ttc", 1),
    "Lucida Grande (2)": (SYS + "LucidaGrande.ttc", 1),
}
#: A fifth blind set, measured on the final code: faces with higher indices inside the font
#: collections, and a few unusual faces as a stress test. A face a collection does not have is
#: skipped, and said so.
BLIND5 = {
    **{
        f"{name} [{i}]": (path, i)
        for name, path, indices in (
            ("Avenir Next", SYS + "Avenir Next.ttc", (2, 3)),
            ("Helvetica Neue", SYS + "HelveticaNeue.ttc", (2, 3)),
            ("Optima", SYS + "Optima.ttc", (2, 3)),
            ("Menlo", SYS + "Menlo.ttc", (2, 3)),
            ("Gill Sans", SUPP + "GillSans.ttc", (2, 3)),
            ("Baskerville", SUPP + "Baskerville.ttc", (2, 3)),
            ("Charter", SUPP + "Charter.ttc", (2, 3)),
            ("Cochin", SUPP + "Cochin.ttc", (2, 3)),
            ("Iowan Old Style", SUPP + "Iowan Old Style.ttc", (2, 3)),
            ("Futura", SUPP + "Futura.ttc", (2,)),
            ("American Typewriter", SUPP + "AmericanTypewriter.ttc", (2,)),
            ("Rockwell", SUPP + "Rockwell.ttc", (2,)),
            ("Palatino", SYS + "Palatino.ttc", (3,)),
        )
        for i in indices
    },
    "Skia": (SUPP + "Skia.ttf", 0),
    "Chalkboard": (SUPP + "Chalkboard.ttc", 0),
    "Papyrus": (SUPP + "Papyrus.ttc", 0),
}
LABEL = "Nomor Referensi : "
#: The rest of the page the code is printed on: ordinary words, in the same font and size, that
#: hold plain zeros, ones, letters O and I, and an l - what any real page has.
PAGE = [
    "NOMOR INVOICE 2026 10 2010",
    "TOTAL PEMBAYARAN 1050100 NOVEMBER",
    "INFORMASI KOTA BOGOR 20260417",
    "tanggal mulai terbit alamat total",
]
#: Words read with less confidence than this teach nothing.
TRUSTED_CONFIDENCE = 0.80
LETTERS = "ABCDEFGHJKMNPRSTUVWXYZ"
DIGITS = "23456789"
HARD = "O0I1l"


def codes(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    while len(out) < n:
        parts = [
            "".join(rng.choice(LETTERS + DIGITS + HARD * 2) for _ in range(rng.randint(3, 5)))
            for _ in range(rng.choice((2, 3)))
        ]
        code = "-".join(parts)
        if sum(c in HARD for c in code) >= 2:
            out.append(code)

    return out


def load(spec, size: int):
    if spec is None:
        return ImageFont.load_default(size=size)
    path, index = spec

    return ImageFont.truetype(path, size, index=index)


def render(text: str, spec, size: int, rng: random.Random, degrade: bool) -> np.ndarray:
    font = load(spec, size)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left + 60, bottom - top + 60), 255)
    ImageDraw.Draw(image).text((30 - left, 30 - top), text, fill=0, font=font)
    if degrade:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 0.9)))
        pixels = np.asarray(image).astype(np.float32)
        pixels = 255 - (255 - pixels) * rng.uniform(0.7, 0.95)  # a paler ink
        pixels += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 9, pixels.shape)
        return np.clip(pixels, 0, 255).astype(np.uint8)

    return np.asarray(image)


def render_page(code: str, spec, size: int, rng: random.Random, degrade: bool) -> np.ndarray:
    font = load(spec, size)
    lines = [*PAGE, LABEL + code]
    pitch = int(size * 1.7)
    width = max(font.getbbox(line)[2] for line in lines) + 80
    image = Image.new("L", (width, pitch * len(lines) + 60), 255)
    canvas = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        canvas.text((30, 30 + i * pitch), line, fill=0, font=font)
    if degrade:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 0.9)))
        pixels = np.asarray(image).astype(np.float32)
        pixels = 255 - (255 - pixels) * rng.uniform(0.7, 0.95)
        pixels += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 9, pixels.shape)
        return np.clip(pixels, 0, 255).astype(np.uint8)

    return np.asarray(image)


def calibrate(page: np.ndarray, words: list, skip) -> glyphs.Calibration:
    calibration = glyphs.Calibration()
    for word in words:
        if word is skip or (word.confidence or 0) < TRUSTED_CONFIDENCE:
            continue
        crop = page[
            max(0, word.top - 4) : word.top + word.height + 4,
            max(0, word.left - 4) : word.left + word.width + 4,
        ]
        calibration.add(crop, word.text)

    return calibration


def measure(fonts: dict, engine: TesseractEngine, count: int, seed: int, degrade: bool) -> dict:
    rng = random.Random(seed)
    samples = codes(seed, count)
    report: dict = {}
    for name, spec in fonts.items():
        try:
            load(spec, 20)
        except OSError:
            report[name] = {"skipped": "font not installed"}
            continue

        sound = unsound = undecided = 0
        outcome: collections.Counter = collections.Counter()
        unsound_cases: list[str] = []
        for truth in samples:
            size = rng.choice((32, 40, 56))
            picture = render_page(truth, spec, size, rng, degrade)
            words = engine.recognize(picture, ("eng",), Deadline(30), psm=6)
            if not words:
                outcome["not_aligned"] += 1
                continue

            # the code is the last word of the last line; its box is where the shapes are measured
            last_line = max(words, key=lambda w: w.top).group
            word = max((w for w in words if w.group == last_line), key=lambda w: w.left)
            crop = picture[
                max(0, word.top - 4) : word.top + word.height + 4,
                max(0, word.left - 4) : word.left + word.width + 4,
            ]
            calibration = calibrate(picture, words, skip=word)

            # soundness: the shapes named from the true text, independent of the engine's reading
            for item in glyphs.inspect(crop, truth, calibration=calibration) or []:
                if item.allows is None:
                    undecided += 1
                elif truth[item.index] in item.allows:
                    sound += 1
                else:
                    unsound += 1
                    unsound_cases.append(
                        f"{truth}[{item.index}]={truth[item.index]} allows {sorted(item.allows)}"
                    )

            # outcome: what the engine read, and what looking again does to it
            read = word.text
            if len(read) != len(truth) or not any(c in HARD for c in truth):
                outcome["not_aligned"] += 1
                continue
            resolution = glyphs.resolve(read, glyphs.inspect(crop, read, calibration=calibration))
            held = {d.index for d in resolution.doubts}
            for i, (want, got, final) in enumerate(zip(truth, read, resolution.text, strict=True)):
                if want not in HARD and got not in HARD:
                    continue
                if got == want:
                    outcome["right_kept" if final == want else "right_BROKEN"] += 1
                    if i in held:
                        outcome["right_but_held"] += 1
                elif final == want:
                    outcome["wrong_FIXED"] += 1
                elif final != got:
                    outcome["wrong_changed_to_another_wrong"] += 1
                elif i in held:
                    outcome["wrong_held"] += 1
                else:
                    outcome["wrong_missed"] += 1

        evidence = sound + unsound
        report[name] = {
            "soundness": f"{sound}/{evidence}" if evidence else "n/a",
            "decided_share": f"{evidence}/{evidence + undecided}",
            "outcome": dict(sorted(outcome.items())),
            "unsound_cases": unsound_cases[:3],
        }

    return report


def totals(report: dict) -> dict:
    sums: collections.Counter = collections.Counter()
    sound = evidence = decided = possible = 0
    for entry in report.values():
        if "skipped" in entry:
            continue
        sums.update(entry["outcome"])
        if entry["soundness"] != "n/a":
            s, e = entry["soundness"].split("/")
            sound, evidence = sound + int(s), evidence + int(e)
        d, p = entry["decided_share"].split("/")
        decided, possible = decided + int(d), possible + int(p)

    wrong = sum(v for k, v in sums.items() if k.startswith("wrong"))
    return {
        "soundness": f"{sound}/{evidence} = {sound / evidence:.2%}" if evidence else "n/a",
        "decided_share": f"{decided}/{possible} = {decided / possible:.1%}" if possible else "n/a",
        "misreads": wrong,
        "fixed": sums["wrong_FIXED"],
        "held": sums["wrong_held"],
        "missed": sums["wrong_missed"],
        "changed_to_another_wrong": sums["wrong_changed_to_another_wrong"],
        "right_but_broken": sums["right_BROKEN"],
        "right_but_held": sums["right_but_held"],
        "right_kept": sums["right_kept"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tessdata", required=True)
    parser.add_argument(
        "--set",
        choices=("dev", "blind", "blind2", "blind3", "blind4", "blind5", "all"),
        default="all",
    )
    parser.add_argument("--codes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--degrade", action="store_true", help="blur, pale ink and noise")
    parser.add_argument("--output")
    args = parser.parse_args()

    fonts = {
        "dev": DEV,
        "blind": BLIND,
        "blind2": BLIND2,
        "blind3": BLIND3,
        "blind4": BLIND4,
        "blind5": BLIND5,
        "all": {**DEV, **BLIND, **BLIND2, **BLIND3, **BLIND4, **BLIND5},
    }[args.set]
    engine = TesseractEngine(
        Settings(
            _env_file=None, runtime_role="ocr", ocr_enabled=True, ocr_tessdata_dir=args.tessdata
        )
    )
    report = measure(fonts, engine, args.codes, args.seed, args.degrade)
    summary = totals(report)
    document = {
        "set": args.set,
        "seed": args.seed,
        "degraded": args.degrade,
        "codes": args.codes,
        "summary": summary,
        "fonts": report,
    }
    print(json.dumps(document, indent=1))
    if args.output:
        Path(args.output).write_text(json.dumps(document, indent=1))

    return 0 if summary["right_but_broken"] == 0 and summary["changed_to_another_wrong"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
