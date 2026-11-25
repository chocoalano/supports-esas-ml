"""PDF pages through PDFium: what a text layer says and where, what a page looks like, and that
nothing is left open or touched by two threads at once.

The PDFs are written by `tests/ocr_samples.py`, so each page holds exactly what its test says.
Positions are worked out from the coordinates the PDF was written with: a line drawn at
(72, 700) points on a 612 x 792 page starts 72/612 of the way across and its top sits a little
above 700, which is (792 - 710) / 792 of the way down.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from app.core.errors import DocumentDecodeError, PdfPasswordProtectedError
from app.services.ocr import pdf as pdf_module
from app.services.ocr.pdf import PdfFile
from tests import ocr_samples as samples
from tests.ocr_samples import PdfPage


def open_pdf(tmp_path: Path, data: bytes) -> PdfFile:
    path = tmp_path / "document"
    path.write_bytes(data)

    return PdfFile(path)


# -- the text layer ------------------------------------------------------------------------------


def test_a_text_layer_gives_its_lines_words_and_where_they_are(tmp_path):
    data = samples.digital_pdf(["Nomor: INV/2026/001", "Total Rp 1.250.000,00 (lunas)"])

    with open_pdf(tmp_path, data) as pdf:
        page = pdf.native(0, with_words=True)

    assert [line.text for line in page.lines] == [
        "Nomor: INV/2026/001",
        "Total Rp 1.250.000,00 (lunas)",
    ]
    assert [word.text for word in page.lines[0].words] == ["Nomor:", "INV/2026/001"]
    assert page.visible_chars == len("Nomor:INV/2026/001") + len("TotalRp1.250.000,00(lunas)")
    first = page.lines[0].box
    assert first.x == pytest.approx(72 / 612, abs=0.004)
    assert first.y == pytest.approx((792 - 710) / 792, abs=0.012)
    second = page.lines[1].box
    assert second.y > first.y  # the second line is lower on the page
    assert second.y - first.y == pytest.approx(22 / 792, abs=0.006)  # 22 points apart


def test_native_text_has_no_confidence_at_all(tmp_path):
    with open_pdf(tmp_path, samples.digital_pdf(["Nomor: INV/2026/001"])) as pdf:
        page = pdf.native(0, with_words=True)

    assert page.lines[0].confidence is None
    assert all(word.confidence is None for word in page.lines[0].words)


def test_a_page_with_nothing_on_it_has_no_text(tmp_path):
    with open_pdf(tmp_path, samples.build_pdf([PdfPage()])) as pdf:
        page = pdf.native(0, with_words=True)

    assert page.lines == [] and page.visible_chars == 0


def test_brackets_and_backslashes_in_a_text_layer_come_back_as_written(tmp_path):
    with open_pdf(tmp_path, samples.digital_pdf(["Selisih (Rp) 50\\50"])) as pdf:
        page = pdf.native(0, with_words=False)

    assert page.lines[0].text == "Selisih (Rp) 50\\50"


# -- characters PDFium counts differently from Python --------------------------------------------
#
# PDFium counts a text layer in UTF-16 units and leaves some control characters out of the text it
# hands back; Python counts code points. One emoji (two units, one code point) or one NUL (a
# character with a box and no text) used to make the two lengths differ, and the page then lost
# every box it had - and, with a picture on it, was read a second time by the engine because
# nothing could be painted out.

PLAIN = ["ab", "Total 1.250.000"]


def boxes_of(tmp_path, data):
    with open_pdf(tmp_path, data) as pdf:
        return pdf.native(0, with_words=True)


def test_a_character_outside_the_basic_plane_does_not_cost_the_page_its_boxes(tmp_path):
    plain = boxes_of(tmp_path, samples.digital_pdf(PLAIN))
    emoji = boxes_of(
        tmp_path,
        samples.build_pdf([PdfPage(text=["a*", PLAIN[1]], to_unicode={"*": "\U0001f600"})]),
    )

    assert emoji.boxes_available
    assert [line.text for line in emoji.lines] == ["a\U0001f600", PLAIN[1]]
    assert emoji.lines[0].words[0].box is not None
    # Everything after the emoji is where it would be without it: nothing slid along by a unit.
    assert emoji.lines[1].box == plain.lines[1].box
    assert [w.box for w in emoji.lines[1].words] == [w.box for w in plain.lines[1].words]
    assert emoji.visible_chars == plain.visible_chars


@pytest.mark.parametrize("dropped", ["\x00", "\x02\x03"], ids=["nul", "two-controls"])
def test_a_control_character_pdfium_leaves_out_does_not_shift_or_cost_the_boxes(tmp_path, dropped):
    plain = boxes_of(tmp_path, samples.digital_pdf(PLAIN))
    control = boxes_of(tmp_path, samples.digital_pdf(["ab" + dropped, PLAIN[1]]))

    assert control.boxes_available
    assert [line.text for line in control.lines] == PLAIN
    assert [w.box for w in control.lines[1].words] == [w.box for w in plain.lines[1].words]
    assert all(w.box is not None for line in control.lines for w in line.words)


def test_half_a_surrogate_pair_is_dropped_and_the_rest_keeps_its_place(tmp_path):
    """A broken /ToUnicode entry: one unit of a pair. It is not text, and it must not make the
    count of what is left differ from the count of its boxes."""
    plain = boxes_of(tmp_path, samples.digital_pdf(PLAIN))
    broken = boxes_of(
        tmp_path,
        samples.build_pdf([PdfPage(text=["ab*", PLAIN[1]], to_unicode={"*": "\ud83d"})]),
    )

    assert broken.boxes_available
    assert [line.text for line in broken.lines] == PLAIN
    assert [w.box for w in broken.lines[1].words] == [w.box for w in plain.lines[1].words]


# -- the page ------------------------------------------------------------------------------------


def test_a_scan_is_all_picture_and_a_text_page_is_none(tmp_path):
    data = samples.build_pdf(
        [
            PdfPage(image=samples.render_text(["Faktur"])),
            PdfPage(text=["Halaman teks biasa"]),
        ]
    )

    with open_pdf(tmp_path, data) as pdf:
        scan, text = pdf.info(0), pdf.info(1)

    assert scan.image_coverage == pytest.approx(1.0, abs=0.01)
    assert text.image_coverage == 0.0
    assert (scan.width_pt, scan.height_pt) == (612, 792)


def test_a_picture_in_part_of_the_page_covers_that_share(tmp_path):
    picture = samples.render_text(["Faktur"])
    data = samples.build_pdf(
        [PdfPage(text=["Halaman campuran"], image=picture, image_box=(72, 200, 400, 225))]
    )

    with open_pdf(tmp_path, data) as pdf:
        coverage = pdf.info(0).image_coverage

    assert coverage == pytest.approx((400 * 225) / (612 * 792), abs=0.005)


def test_a_page_is_reported_and_drawn_as_it_is_displayed(tmp_path):
    """/Rotate 90 makes a 612 x 792 page display as 792 x 612."""
    with open_pdf(tmp_path, samples.digital_pdf(["Putar sembilan puluh"], rotate=90)) as pdf:
        info = pdf.info(0)
        picture = pdf.render_gray(0, 72)

    assert (info.width_pt, info.height_pt) == (792, 612)
    assert picture.shape == (612, 792)  # rows, columns: wider than tall


def test_text_on_a_rotated_page_is_placed_in_the_displayed_page(tmp_path):
    """Written near the top-left of the unrotated page, a quarter turn clockwise puts it at the
    top-right, running down: its box is tall and narrow, and at the right."""
    with open_pdf(tmp_path, samples.digital_pdf(["Putar sembilan puluh"], rotate=90)) as pdf:
        box = pdf.native(0, with_words=False).lines[0].box

    assert box.x > 0.85 and box.x + box.width <= 1.0
    assert box.y < 0.2
    assert box.height > 3 * box.width


@pytest.mark.parametrize(("rotate", "expects_right"), [(0, False), (180, True)])
def test_a_page_turned_half_way_puts_the_text_at_the_opposite_corner(
    tmp_path, rotate, expects_right
):
    with open_pdf(tmp_path, samples.digital_pdf(["Putar balik"], rotate=rotate)) as pdf:
        box = pdf.native(0, with_words=False).lines[0].box

    assert (box.x > 0.5) is expects_right
    assert (box.y > 0.5) is expects_right


def test_a_render_has_the_size_the_resolution_asks_for(tmp_path):
    with open_pdf(tmp_path, samples.digital_pdf(["x"])) as pdf:
        picture = pdf.render_gray(0, 100)

    assert picture.shape == (1100, 850)  # 792 pt and 612 pt at 100/72 pixels per point
    assert picture.dtype.name == "uint8"


def test_whiting_out_a_box_removes_the_ink_under_it_and_only_there(tmp_path):
    with open_pdf(tmp_path, samples.digital_pdf(["Nomor: INV/2026/001"])) as pdf:
        box = pdf.native(0, with_words=False).lines[0].box
        plain = pdf.render_gray(0, 150)
        masked = pdf.render_gray(0, 150, white_out=[box])

    height, width = plain.shape
    x0, y0 = int(box.x * width), int(box.y * height)
    x1, y1 = int((box.x + box.width) * width), int((box.y + box.height) * height)
    assert plain[y0:y1, x0:x1].min() < 100  # there was text there
    assert masked[y0:y1, x0:x1].min() == 255  # and now it is paper
    assert (masked < 128).sum() == 0  # it was the only text on the page
    assert (plain < 128).sum() > 0


# -- what is refused -----------------------------------------------------------------------------


def test_a_password_protected_pdf_is_named_as_such(tmp_path):
    with pytest.raises(PdfPasswordProtectedError):
        open_pdf(tmp_path, samples.PASSWORD_PROTECTED_PDF)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(samples.digital_pdf(["x"])[:60], id="truncated"),
        pytest.param(b"%PDF-1.4\nthis is not a pdf at all\n", id="signature-and-junk"),
        pytest.param(b"%PDF-1.7\n" + bytes(range(256)) * 8, id="signature-and-binary"),
    ],
)
def test_a_pdf_that_cannot_be_read_is_a_controlled_refusal(tmp_path, data):
    with pytest.raises(DocumentDecodeError):
        open_pdf(tmp_path, data)


# -- not left open, not used by two threads at once -----------------------------------------------


def test_every_page_and_the_document_are_closed_however_reading_ends(tmp_path, monkeypatch):
    closed = {"page": 0, "document": 0, "text": 0, "bitmap": 0}

    def spy(cls, name):
        original = cls.close

        def close(self):
            closed[name] += 1
            return original(self)

        monkeypatch.setattr(cls, "close", close)

    spy(pdfium.PdfPage, "page")
    spy(pdfium.PdfDocument, "document")
    spy(pdfium.PdfTextPage, "text")
    spy(pdfium.PdfBitmap, "bitmap")

    with open_pdf(tmp_path, samples.digital_pdf(["Satu"], ["Dua"])) as pdf:
        pdf.info(0)
        pdf.native(0, with_words=True)
        pdf.render_gray(1, 72)

    assert closed["page"] == 3 and closed["text"] == 1 and closed["bitmap"] == 1
    assert closed["document"] == 1

    with pytest.raises(RuntimeError), open_pdf(tmp_path, samples.digital_pdf(["Satu"])) as pdf:
        pdf.info(0)
        raise RuntimeError("the work failed half-way")

    assert closed["document"] == 2  # closed on the way out of the failure as well


def test_closing_twice_is_harmless(tmp_path):
    pdf = open_pdf(tmp_path, samples.digital_pdf(["Satu"]))

    pdf.close()
    pdf.close()


def test_pdfium_is_never_entered_by_two_threads_at_once(tmp_path, monkeypatch):
    """PDFium is not thread-safe. A lock held for every call is what makes eight workers safe."""
    inside = {"now": 0, "most": 0}
    guard = threading.Lock()
    real = threading.RLock()

    class Watched:
        def __enter__(self):
            real.acquire()
            with guard:
                inside["now"] += 1
                inside["most"] = max(inside["most"], inside["now"])
            time.sleep(0.002)  # long enough for an unguarded second thread to arrive
            return self

        def __exit__(self, *exc):
            with guard:
                inside["now"] -= 1
            real.release()

    monkeypatch.setattr(pdf_module, "_PDFIUM", Watched())
    path = tmp_path / "document"
    path.write_bytes(samples.digital_pdf(["Nomor: INV/2026/001"], ["Halaman dua"]))
    seen: list[str] = []
    failures: list[BaseException] = []

    def work() -> None:
        try:
            with PdfFile(path) as pdf:
                for index in range(2):
                    seen.append(pdf.native(index, with_words=True).lines[0].text)
                    pdf.render_gray(index, 50)
        except BaseException as exc:  # noqa: BLE001 - reported below
            failures.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    [thread.start() for thread in threads]
    [thread.join(timeout=60) for thread in threads]

    assert not failures
    assert sorted(seen) == sorted(["Nomor: INV/2026/001", "Halaman dua"] * 8)
    assert inside["most"] == 1
