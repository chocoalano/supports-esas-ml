"""Pictures: what a PNG becomes before the engine sees it, and where its words are afterwards.

Every expectation is worked out from geometry or from a hand-built input, not from running the
code under test and copying what came out.
"""

from __future__ import annotations

import io
import struct
import zlib

import cv2
import numpy as np
import pytest
from PIL import Image

from app.core.errors import (
    DocumentDecodeError,
    InvalidUploadError,
    PayloadTooLargeError,
    UnsupportedMediaError,
)
from app.services.ocr import imaging
from app.services.ocr.types import Box, RawWord
from tests import ocr_samples as samples

LINES = ["Faktur Penjualan No: INV/2026/0042", "Tanggal: 14 Maret 2026", "Total Rp 1.250.000,00"]


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png_header_only(width: int, height: int) -> bytes:
    """A well-formed PNG that declares `width` x `height` and carries no pixels to speak of."""
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)

    return (
        imaging.PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(b"\x00"))
        + _chunk(b"IEND", b"")
    )


# -- what a file is ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("head", "kind"),
    [
        (imaging.PNG_SIGNATURE + b"rest", "png"),
        (b"%PDF-1.7\n...", "pdf"),
        (b"\n\n   junk before it\n%PDF-1.4", "pdf"),  # PDF readers accept leading junk
    ],
)
def test_the_signature_decides_what_a_file_is(head, kind):
    assert imaging.sniff(head) == kind


@pytest.mark.parametrize(
    "head",
    [b"\xff\xd8\xff\xe0JFIF", b"GIF89a....", b"BM......", b"RIFF\x00\x00\x00\x00WEBPVP8 "],
)
def test_another_image_format_is_named_as_unsupported(head):
    with pytest.raises(UnsupportedMediaError):
        imaging.sniff(head)


@pytest.mark.parametrize("head", [b"hello, this is text", b"\x00" * 64, b"PK\x03\x04zip"])
def test_anything_else_is_not_a_document(head):
    with pytest.raises(InvalidUploadError):
        imaging.sniff(head)


# -- decoding a PNG ------------------------------------------------------------------------------


def test_a_png_decodes_to_the_same_pixels_it_was_written_from():
    original = samples.render_text(LINES)

    decoded = imaging.decode_png(samples.png(original), max_pixels=10**8)

    assert decoded.dtype == np.uint8 and np.array_equal(decoded, original)


def test_transparent_text_is_flattened_onto_white_not_onto_black():
    """Black ink on a transparent ground: read naively it is a black square."""
    decoded = imaging.decode_png(samples.png_rgba_transparent_text(LINES), max_pixels=10**8)

    assert decoded.mean() > 200  # a white page with dark text
    assert decoded.min() < 50  # and the ink is still there


def test_a_palette_png_and_a_16_bit_png_are_read():
    base = samples.render_text(["Total 100"])
    palette = io.BytesIO()
    Image.fromarray(base).convert("P").save(palette, format="PNG")
    sixteen = io.BytesIO()
    Image.fromarray(base.astype(np.uint16) * 257).save(sixteen, format="PNG")

    for payload in (palette.getvalue(), sixteen.getvalue()):
        decoded = imaging.decode_png(payload, max_pixels=10**8)
        assert decoded.shape == base.shape and decoded.dtype == np.uint8
        assert abs(int(decoded.mean()) - int(base.mean())) <= 2  # not clipped to white or black


def test_a_picture_declaring_too_many_pixels_is_refused_before_it_is_decoded(monkeypatch):
    """65535 x 65535 in a few dozen bytes: only the header can be read, and it is enough."""

    def never(*args, **kwargs):
        raise AssertionError("the decoder was asked to allocate a picture the header refused")

    monkeypatch.setattr(Image.Image, "load", never)

    with pytest.raises(PayloadTooLargeError) as refusal:
        imaging.decode_png(png_header_only(65535, 65535), max_pixels=40_000_000)

    assert refusal.value.details == {
        "limit": "image_pixels",
        "width": 65535,
        "height": 65535,
        "max": 40_000_000,
    }


def test_a_picture_exactly_at_the_limit_is_read():
    decoded = imaging.decode_png(samples.png(np.full((20, 30), 255, np.uint8)), max_pixels=600)

    assert decoded.shape == (20, 30)


def test_a_picture_one_pixel_over_is_refused():
    with pytest.raises(PayloadTooLargeError):
        imaging.decode_png(samples.png(np.full((20, 30), 255, np.uint8)), max_pixels=599)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(imaging.PNG_SIGNATURE + b"not a png", id="signature-then-junk"),
        pytest.param(samples.png(samples.render_text(LINES))[:400], id="truncated"),
        pytest.param(imaging.PNG_SIGNATURE, id="signature-only"),
    ],
)
def test_a_png_that_cannot_be_decoded_is_a_controlled_refusal(payload):
    with pytest.raises(DocumentDecodeError):
        imaging.decode_png(payload, max_pixels=10**8)


# -- preparing a picture -------------------------------------------------------------------------


def test_a_faded_page_is_stretched_to_the_full_range():
    faded = samples.low_contrast(samples.render_text(LINES), ink=150, paper=190)

    prepared = imaging.prepare(faded)

    assert faded.max() - faded.min() == 40
    assert prepared.min() <= 5 and prepared.max() >= 250


def test_a_page_with_normal_contrast_is_not_touched():
    page = samples.render_text(LINES)

    assert np.array_equal(imaging.prepare(page), page)


def test_preparing_is_deterministic_and_leaves_a_flat_page_alone():
    faded = samples.low_contrast(samples.render_text(LINES))
    flat = np.full((50, 50), 200, np.uint8)

    assert np.array_equal(imaging.prepare(faded), imaging.prepare(faded.copy()))
    assert np.array_equal(imaging.prepare(flat), flat)


def test_preparing_keeps_every_mark_of_the_text():
    """A stretch must not drop a full stop or a comma: ink pixels stay ink, in the same places."""
    faded = samples.low_contrast(samples.render_text(["1.250.000,00"]))

    prepared = imaging.prepare(faded)

    # Ink is the darker part of the faded band (150-165 of 150-190); the stretch maps 165 to 96,
    # so "ink after" is anything under 100. Nothing that was ink may stop being ink.
    ink_before = faded <= 165
    ink_after = prepared < 100
    assert ink_before.any() and not (ink_before & ~ink_after).any()


def test_a_quarter_turn_moves_pixels_exactly_and_four_turns_come_home():
    marker = np.zeros((4, 6), np.uint8)
    marker[0, 0] = 255  # top-left

    clockwise = imaging.rotate_clockwise(marker, 90)

    assert clockwise.shape == (6, 4) and clockwise[0, 3] == 255  # now top-right
    assert imaging.rotate_clockwise(marker, 180)[3, 5] == 255  # bottom-right
    assert imaging.rotate_clockwise(marker, 270)[5, 0] == 255  # bottom-left
    turned = marker
    for _ in range(4):
        turned = imaging.rotate_clockwise(turned, 90)
    assert np.array_equal(turned, marker)
    assert imaging.rotate_clockwise(marker, 0) is marker


# -- skew ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("tilt", [1.0, -3.0, 5.0, -7.0, 9.0])
def test_a_tilted_page_is_measured_to_within_a_fifth_of_a_degree(tilt):
    tilted = samples.rotated(samples.render_text(LINES + ["Terima kasih."]), tilt)

    # Turned counter-clockwise by `tilt`, so it takes the opposite turn to come level.
    assert imaging.estimate_skew(tilted) == pytest.approx(-tilt, abs=0.2)


@pytest.mark.parametrize(
    "name",
    ["level", "blank", "noise", "salt_and_pepper", "gradient", "grid", "out_of_range"],
)
def test_a_page_with_nothing_to_measure_is_left_alone(name):
    rng = np.random.default_rng(1)
    pages = {
        "level": samples.render_text(LINES),
        "blank": samples.render_text([]),
        "noise": (rng.random((900, 1600)) * 255).astype(np.uint8),
        "salt_and_pepper": np.where(rng.random((900, 1600)) < 0.02, 0, 255).astype(np.uint8),
        "gradient": np.tile(np.linspace(0, 255, 1600, dtype=np.uint8), (900, 1)),
        "grid": cv2.rectangle(np.full((900, 1600), 255, np.uint8), (100, 100), (1500, 800), 0, 3),
        "out_of_range": samples.rotated(samples.render_text(LINES), 14),
    }

    assert imaging.estimate_skew(pages[name]) == 0.0


@pytest.mark.parametrize("shape", [(2000, 1), (1, 2000), (1700, 1), (20000, 10), (9000, 5)])
def test_a_strip_far_longer_than_it_is_wide_is_left_alone_and_never_crashes(shape):
    """Shrinking the long side to 800 pixels used to round the short side to zero - a 1 x 2000
    PNG of 101 bytes, or a PDF page one point wide - and OpenCV's assertion was a 500."""
    strip = np.full(shape, 255, np.uint8)
    strip[::7] = 0  # some ink, so the measuring is not skipped for want of any

    assert imaging.estimate_skew(strip) == 0.0
    level, inverse = imaging.deskew(strip)
    assert level is strip and inverse is None


def test_a_picture_with_no_pixels_is_not_measured_or_stretched():
    nothing = np.zeros((0, 40), np.uint8)

    assert imaging.estimate_skew(nothing) == 0.0
    assert imaging.prepare(nothing) is nothing


def test_a_second_look_shrunk_to_nothing_is_no_crop_rather_than_a_crash():
    page = np.full((400, 400), 255, np.uint8)

    assert imaging.crop_for_reread(page, Box(0.1, 0.1, 0.01, 0.01), 0.05) is None


def test_deskewing_a_level_page_returns_it_unchanged():
    page = samples.render_text(LINES)

    level, inverse = imaging.deskew(page)

    assert level is page and inverse is None


def test_a_word_found_on_the_straightened_page_is_placed_where_it_was_on_the_tilted_one():
    """Geometry, not a comparison with the code: a dot is drawn at a known place on a tilted page;
    after straightening it is somewhere else, and `map_back` must bring a box around it home."""
    tilted = np.array(samples.rotated(samples.render_text(LINES + ["Terima kasih."]), 5.0))
    height, width = tilted.shape
    dot = (int(width * 0.25), int(height * 0.55))
    cv2.circle(tilted, dot, 6, 0, -1)

    level, inverse = imaging.deskew(tilted)

    assert inverse is not None and level.shape != tilted.shape  # the canvas grew to keep corners
    # Where the dot went: the same turn, applied forward.
    forward = cv2.invertAffineTransform(inverse)
    x, y = forward @ np.array([dot[0], dot[1], 1.0])
    word = RawWord("x", 0.9, int(x) - 12, int(y) - 12, 24, 24, (1, 1, 1))

    (mapped,) = imaging.map_back([word], inverse, width, height)

    assert mapped.left <= dot[0] <= mapped.left + mapped.width
    assert mapped.top <= dot[1] <= mapped.top + mapped.height
    assert mapped.width < 60 and mapped.height < 60  # a box around a dot, not around the page


def test_mapped_boxes_never_leave_the_page():
    inverse = cv2.invertAffineTransform(cv2.getRotationMatrix2D((50.0, 50.0), 7.0, 1.0))
    word = RawWord("x", 0.9, 0, 0, 100, 100, (1, 1, 1))

    (mapped,) = imaging.map_back([word], inverse, 100, 100)

    assert mapped.left >= 0 and mapped.left + mapped.width <= 100
    assert mapped.top >= 0 and mapped.top + mapped.height <= 100


# -- boxes ---------------------------------------------------------------------------------------


def test_a_box_in_pixels_becomes_fractions_of_the_page_with_the_origin_at_the_top_left():
    box = Box.from_pixels(160, 90, 880, 45, 1600, 900)

    assert box == Box(0.1, 0.1, 0.55, 0.05)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((-0.1, 0.2, 0.3, 0.2), Box(0.0, 0.2, 0.2, 0.2)),  # clipped at the left edge
        ((0.9, 0.9, 0.5, 0.5), Box(0.9, 0.9, 0.1, 0.1)),  # clipped at the corner
        ((0.5, 0.5, 0.0, 0.1), None),  # no width: not a rectangle
        ((float("nan"), 0.0, 0.1, 0.1), None),  # never a NaN in an answer
        ((0.0, float("inf"), 0.1, 0.1), None),
        ((2.0, 0.0, 0.1, 0.1), None),  # wholly outside the page
    ],
)
def test_a_box_is_kept_inside_the_page_or_dropped(args, expected):
    assert Box.clamped(*args) == expected


# --- a piece of the page, for reading it again -------------------------------------------------


def test_a_crop_for_a_second_reading_is_the_boxed_region_with_margin_scaled_and_framed():
    from app.services.ocr.imaging import crop_for_reread
    from app.services.ocr.types import Box

    page = np.full((500, 1000), 255, dtype=np.uint8)
    page[190:230, 295:505] = 0  # exactly the region the box plus its margin will cut out
    box = Box(0.30, 0.40, 0.20, 0.04)  # x 300-500, y 200-220 on a 1000x500 page

    crop = crop_for_reread(page, box, 2.0)

    # margin: half a line above and below (10 px), 0.5% of the width either side (5 px);
    # that is 210 x 40 px, doubled to 420 x 80 and framed by 12 px of paper on every side
    assert crop.shape == (104, 444)
    assert crop[12:-12, 12:-12].max() == 0  # all of it is the black region
    assert (crop[:12] == 255).all() and (crop[:, :12] == 255).all()


def test_a_box_at_the_edge_of_the_page_is_clamped_not_refused():
    from app.services.ocr.imaging import crop_for_reread
    from app.services.ocr.types import Box

    page = np.full((500, 1000), 255, dtype=np.uint8)
    crop = crop_for_reread(page, Box(0.0, 0.0, 0.1, 0.02), 2.0)

    assert crop is not None and crop.shape[0] > 24 and crop.shape[1] > 24


def test_a_box_with_nothing_in_it_has_no_crop():
    from app.services.ocr.imaging import crop_for_reread
    from app.services.ocr.types import Box

    page = np.full((500, 1000), 255, dtype=np.uint8)

    assert crop_for_reread(page, Box(1.0, 1.0, 0.0, 0.0), 2.0) is None
