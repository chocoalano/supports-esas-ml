"""What a picture is, is decided by its bytes - and held to the same list as what it claims.

`FSA_ALLOWED_IMAGE_TYPES` was checked against the Content-Type a caller *declared*, and only
when one was declared. What was then decoded was whatever the bytes turned out to be, from a
list of its own that did not match: GIF was sniffed and decoded though the allow-list has
never had it, and an operator who narrowed the list to JPEG and PNG still had BMP and WebP
decoded for any caller who labelled them `image/png`.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import UnsupportedMediaError
from app.services import media
from tests.conftest import build_files, build_image_files, solid_image

VERIFY = "/api/v1/face/verify"
VERIFY_IMAGE = "/api/v1/face/verify-image"


def picture(extension: str, person: int = 1, variant: int = 1) -> bytes:
    """One of the suite's solid pictures, in another format. PNG and BMP keep every pixel;
    the others are lossy and are only used where the picture is refused or the list is open."""
    ok, buffer = cv2.imencode(extension, solid_image(person, variant=variant))
    assert ok, f"OpenCV was built without a {extension} encoder"
    return buffer.tobytes()


def with_reference(payload: bytes, declared: str = "image/png") -> list:
    files = build_image_files()
    files[0] = ("images", ("reference", payload, declared))
    return files


# -- telling what the bytes are --------------------------------------------------------------


@pytest.mark.parametrize(
    ("extension", "kind"),
    [
        (".jpg", "image/jpeg"),
        (".png", "image/png"),
        (".bmp", "image/bmp"),
        (".webp", "image/webp"),
        (".gif", "image/gif"),
    ],
)
def test_each_format_is_known_by_its_first_bytes(extension: str, kind: str):
    assert media.sniffed_image_type(picture(extension)) == kind


@pytest.mark.parametrize("payload", [b"", b"plain text", b"RIFF\x00\x00\x00\x00WAVE", b"\x00" * 16])
def test_what_is_not_a_picture_has_no_type(payload: bytes):
    assert media.sniffed_image_type(payload) is None
    assert media.looks_like_image(payload) is False


# -- held to the allow-list -----------------------------------------------------------------


def test_a_gif_labelled_as_a_png_is_refused_for_what_it_is(client):
    """GIF has never been in the list. Declared as `image/png` it was decoded all the same."""
    response = client.post(VERIFY_IMAGE, files=with_reference(picture(".gif")))

    assert response.status_code == 415, response.text
    error = response.json()["error"]
    assert error["code"] == "unsupported_media_type"
    assert "Reference image #1" in error["message"] and "image/gif" in error["message"]
    assert error["details"]["content_type"] == "image/gif"


def test_the_capture_is_held_to_it_as_the_references_are(client):
    files = build_image_files()
    files[-1] = ("image", ("capture", picture(".gif"), "image/png"))

    response = client.post(VERIFY_IMAGE, files=files)

    assert response.status_code == 415
    assert "Capture" in response.json()["error"]["message"]


def test_the_references_of_a_clip_are_held_to_it_too(client):
    files = build_files()
    files[0] = ("images", ("reference", picture(".gif"), "image/png"))

    assert client.post(VERIFY, files=files).status_code == 415


def test_a_list_an_operator_narrowed_cannot_be_widened_by_a_label(client, settings: Settings):
    """BMP is allowed by default. Here it is not, and calling it a PNG does not make it one."""
    settings.allowed_image_types = ["image/jpeg", "image/png"]

    response = client.post(VERIFY_IMAGE, files=with_reference(picture(".bmp")))

    assert response.status_code == 415
    assert response.json()["error"]["details"]["content_type"] == "image/bmp"


def test_a_format_the_operator_added_is_decoded(client, settings: Settings):
    settings.allowed_image_types = ["image/png", "image/gif"]

    response = client.post(VERIFY_IMAGE, files=with_reference(picture(".gif"), "image/gif"))

    assert response.status_code != 415, response.text


def test_a_star_in_the_list_still_means_any_format_that_decodes(client, settings: Settings):
    settings.allowed_image_types = ["*"]

    response = client.post(VERIFY_IMAGE, files=with_reference(picture(".gif"), "image/gif"))

    assert response.status_code != 415, response.text


def test_the_label_does_not_have_to_be_right_only_the_content_allowed(client):
    """A PNG labelled `image/jpeg`: both are allowed, and it is the bytes that are decoded."""
    response = client.post(VERIFY_IMAGE, files=with_reference(picture(".png"), "image/jpeg"))

    assert response.status_code == 200, response.text


def test_every_format_in_the_default_list_is_still_decoded(client):
    for extension in (".png", ".bmp"):  # lossless: the fake engine reads pixel values
        response = client.post(VERIFY_IMAGE, files=with_reference(picture(extension)))
        assert response.status_code == 200, (extension, response.text)

    for extension in (".jpg", ".webp"):
        image = media.decode_image(
            picture(extension),
            max_side=1600,
            max_pixels=100_000_000,
            label="Capture",
            allowed_types=Settings(_env_file=None).allowed_image_types,
        )
        assert image.shape == (256, 256, 3)


def test_without_a_list_nothing_is_checked_as_before():
    image = media.decode_image(
        picture(".gif"), max_side=1600, max_pixels=100_000_000, label="Capture"
    )

    assert isinstance(image, np.ndarray)


def test_types_are_compared_without_regard_to_case():
    with pytest.raises(UnsupportedMediaError):
        media.decode_image(
            picture(".gif"),
            max_side=1600,
            max_pixels=100_000_000,
            label="Capture",
            allowed_types=["IMAGE/PNG"],
        )

    media.decode_image(
        picture(".png"),
        max_side=1600,
        max_pixels=100_000_000,
        label="Capture",
        allowed_types=["IMAGE/PNG"],
    )
