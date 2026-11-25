"""A small file can describe an enormous picture.

`max_image_bytes` bounds what is uploaded, not what it decodes to: a PNG of 240 KB
declared as 16000 x 16000 took ~590 MB to decode, and the format allows far more.
The size is therefore read from the header and refused *before* the decoder is
asked to allocate anything.

The pictures here are tiny and the cap is turned down to match, or - for the
bomb itself - just a header: the behaviour under test is "refused before it is
decoded", which a header with nothing behind it shows without spending the memory
it is about.
"""

from __future__ import annotations

import struct

import cv2
import numpy as np
import pytest

from app.core.errors import InvalidUploadError, PayloadTooLargeError
from app.services import media
from tests.conftest import build_image_files

ENDPOINT = "/api/v1/face/verify-image"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def encoded(extension: str, width: int, height: int, channels: int = 3, *params: int) -> bytes:
    ok, buffer = cv2.imencode(
        extension, np.zeros((height, width, channels), dtype=np.uint8), list(params)
    )
    assert ok
    return buffer.tobytes()


def png_header_only(width: int, height: int) -> bytes:
    """The signature and IHDR of a PNG, and nothing a decoder could allocate from."""
    return (
        PNG_SIGNATURE
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", width, height)
        + b"\x08\x02\x00\x00\x00"
    )


@pytest.fixture
def decoder_must_not_run(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("asked the decoder to allocate a picture the header had disqualified")

    monkeypatch.setattr(cv2, "imdecode", refuse)


# -- reading the size ------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(encoded(".png", 37, 23), id="png"),
        pytest.param(encoded(".jpg", 37, 23), id="jpeg"),
        pytest.param(
            encoded(".jpg", 37, 23, 3, cv2.IMWRITE_JPEG_PROGRESSIVE, 1), id="jpeg-progressive"
        ),
        pytest.param(encoded(".bmp", 37, 23), id="bmp"),
        pytest.param(encoded(".webp", 37, 23), id="webp-lossy"),
        pytest.param(
            encoded(".webp", 37, 23, 3, cv2.IMWRITE_WEBP_QUALITY, 101), id="webp-lossless"
        ),
        pytest.param(encoded(".webp", 37, 23, 4), id="webp-with-alpha"),
        pytest.param(b"GIF89a" + struct.pack("<HH", 37, 23) + b"\x00\x00\x00", id="gif"),
    ],
)
def test_the_size_is_read_from_the_header_of_every_format_we_accept(payload):
    """Width first, then height - 37 x 23 is not square, so a swap shows."""
    assert media.image_dimensions(payload) == (37, 23)


def test_a_jpegs_own_size_is_not_its_embedded_thumbnails():
    """Camera JPEGs carry a whole second JPEG inside an APP1 segment, thumbnail first.

    Reading the first size marker found anywhere in the bytes would report 5 x 3.
    """
    picture = encoded(".jpg", 37, 23)
    thumbnail = encoded(".jpg", 5, 3)
    app1 = b"\xff\xe1" + struct.pack(">H", 2 + len(thumbnail)) + thumbnail

    assert media.image_dimensions(picture[:2] + app1 + picture[2:]) == (37, 23)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(PNG_SIGNATURE + b"junk", id="png-cut-short"),
        pytest.param(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00", id="jpeg-ends-before-any-size"),
        pytest.param(b"BM" + b"\x00" * 10, id="bmp-cut-short"),
        pytest.param(b"RIFF\x00\x00\x00\x00WEBPVP8 ", id="webp-cut-short"),
        pytest.param(png_header_only(0, 10), id="png-claiming-no-width"),
    ],
)
def test_a_header_that_cannot_be_read_gives_no_size(payload):
    assert media.image_dimensions(payload) is None


# -- refusing before decoding --------------------------------------------------------------


def test_a_picture_over_the_cap_is_refused_before_it_is_decoded(decoder_must_not_run):
    """A few dozen bytes that claim 65535 x 65535: 4.3 gigapixels."""
    with pytest.raises(PayloadTooLargeError) as refusal:
        media.decode_image(
            png_header_only(65535, 65535), max_side=1600, max_pixels=100_000_000, label="Capture"
        )

    assert refusal.value.details == {"width": 65535, "height": 65535, "max_pixels": 100_000_000}
    assert "Capture" in refusal.value.message


def test_a_picture_exactly_at_the_cap_is_accepted():
    image = media.decode_image(
        encoded(".png", 40, 25), max_side=1600, max_pixels=1000, label="Capture"
    )

    assert image.shape == (25, 40, 3)


def test_one_pixel_row_over_the_cap_is_refused():
    with pytest.raises(PayloadTooLargeError):
        media.decode_image(encoded(".png", 40, 26), max_side=1600, max_pixels=1000, label="Capture")


def test_a_header_that_cannot_be_read_is_refused_without_decoding(decoder_must_not_run):
    """Not waved through: a size nobody could read is a size nobody checked."""
    with pytest.raises(InvalidUploadError, match="could not be decoded"):
        media.decode_image(
            PNG_SIGNATURE + b"junk", max_side=1600, max_pixels=100_000_000, label="Capture"
        )


def test_a_cap_of_zero_turns_the_check_off(monkeypatch):
    """The convention `max_side` already has, so a deployment can opt out."""
    seen = []
    monkeypatch.setattr(cv2, "imdecode", lambda *args: seen.append(args) or None)

    with pytest.raises(InvalidUploadError, match="could not be decoded"):
        media.decode_image(
            png_header_only(65535, 65535), max_side=1600, max_pixels=0, label="Capture"
        )

    assert len(seen) == 1


# -- through the endpoint ---------------------------------------------------------------------


def test_verify_image_refuses_a_photo_over_the_pixel_cap(client, settings):
    """The fixtures are 256 x 256 = 65,536 pixels; the cap is lowered under that."""
    settings.image_max_pixels = 1000

    response = client.post(ENDPOINT, files=build_image_files())

    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "payload_too_large"
    assert "Reference image #1" in error["message"]
    assert error["details"]["max_pixels"] == 1000


# -- a picture the decoder refuses on its own terms -----------------------------------------
#
# OpenCV will not decode a picture with a side over 2^20 pixels, and says so by raising
# rather than by returning nothing. 2,000,000 x 4 is 8 megapixels - far under the cap, so
# the header check lets it through - and a megabyte as a 1-bit BMP.


def wide_bmp(width: int, height: int) -> bytes:
    """A 1-bit BMP of that size, all zeros: valid, and small."""
    row = ((width + 31) // 32) * 4
    offset = 14 + 40 + 8
    data = bytes(row * height)

    return (
        b"BM"
        + struct.pack("<IHHI", offset + len(data), 0, 0, offset)
        + struct.pack("<IiiHHIIiiII", 40, width, height, 1, 1, 0, len(data), 2835, 2835, 0, 0)
        + b"\x00\x00\x00\x00\xff\xff\xff\x00"
        + data
    )


@pytest.mark.parametrize(
    ("width", "height"), [(2_000_000, 4), (4, 1_200_000)], ids=["too-wide", "too-tall"]
)
def test_a_picture_the_decoder_raises_on_is_an_undecodable_picture(width: int, height: int):
    """It was an unhandled `cv2.error`: a 500, where every other bad picture is a 422."""
    with pytest.raises(InvalidUploadError, match="could not be decoded"):
        media.decode_image(
            wide_bmp(width, height), max_side=1600, max_pixels=100_000_000, label="Capture"
        )


def test_verify_image_answers_422_for_a_picture_the_decoder_raises_on(client):
    files = build_image_files()
    files[0] = ("images", ("wide.bmp", wide_bmp(2_000_000, 4), "image/bmp"))

    response = client.post(ENDPOINT, files=files)

    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "invalid_upload"
