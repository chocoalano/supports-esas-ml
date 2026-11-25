"""Upload handling: size-guarded reads, image decoding, temp files."""

from __future__ import annotations

import base64
import struct
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import UploadFile

from app.core.errors import InvalidUploadError, PayloadTooLargeError, UnsupportedMediaError

CHUNK_SIZE = 1024 * 1024

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: What every upload's temp file is called after the random part. Nothing of the
#: upload's own name: see `temp_file`.
TEMP_SUFFIX = ".bin"

IMAGE_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (PNG_SIGNATURE, "image/png"),
    (b"BM", "image/bmp"),
    (b"GIF8", "image/gif"),
)


async def read_upload(upload: UploadFile, *, max_bytes: int, label: str) -> bytes:
    """Read an upload into memory, aborting as soon as it exceeds `max_bytes`."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"{label} exceeds the maximum size of {max_bytes} bytes.",
                details={"filename": upload.filename, "max_bytes": max_bytes},
            )
        chunks.append(chunk)
    await upload.close()

    if total == 0:
        raise InvalidUploadError(
            f"{label} is empty.", details={"filename": upload.filename}
        )
    return b"".join(chunks)


@asynccontextmanager
async def temp_file(upload: UploadFile, *, max_bytes: int, label: str) -> AsyncIterator[Path]:
    """Stream an upload to a temp file that is removed on exit."""
    # The name is the caller's, and none of it is used. A suffix of 300 characters or
    # one holding a NUL byte used to raise out of `tempfile` as an unhandled 500, so
    # only a plain extension was kept - and that was still too much: the decoder
    # weighs a file's extension when deciding what it is, and `x.m3u8` made it read
    # the upload as a playlist and decode whatever file on this server it named.
    # What a clip is gets decided from its content (`video.container_of`).
    #
    # Not a `with` block: the file must outlive the write loop and be handed to
    # OpenCV by path, so cleanup is done in the `finally` below instead.
    handle = tempfile.NamedTemporaryFile(suffix=TEMP_SUFFIX, delete=False)  # noqa: SIM115
    path = Path(handle.name)
    total = 0
    try:
        while True:
            chunk = await upload.read(CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise PayloadTooLargeError(
                    f"{label} exceeds the maximum size of {max_bytes} bytes.",
                    details={"filename": upload.filename, "max_bytes": max_bytes},
                )
            handle.write(chunk)
        handle.close()
        await upload.close()

        if total == 0:
            raise InvalidUploadError(
                f"{label} is empty.", details={"filename": upload.filename}
            )
        yield path
    finally:
        if not handle.closed:
            handle.close()
        path.unlink(missing_ok=True)


def ensure_content_type(upload: UploadFile, allowed: list[str], *, label: str) -> None:
    """Reject obviously wrong content types; `*` in `allowed` disables the check."""
    if "*" in allowed:
        return
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type not in [item.lower() for item in allowed]:
        raise UnsupportedMediaError(
            f"{label} has unsupported content type '{content_type}'.",
            details={"filename": upload.filename, "allowed": allowed},
        )


def sniffed_image_type(payload: bytes) -> str | None:
    """The media type these bytes start like, or None when it is no picture format we read."""
    if payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return "image/webp"

    return next((kind for magic, kind in IMAGE_MAGIC if payload.startswith(magic)), None)


def looks_like_image(payload: bytes) -> bool:
    return sniffed_image_type(payload) is not None


def image_dimensions(payload: bytes) -> tuple[int, int] | None:
    """Width and height as the file's header declares them, or None if it cannot be read.

    The header and nothing else: no pixel is decoded and none allocated, which is
    what lets `decode_image` refuse a picture it would not survive decoding. Only
    the formats `looks_like_image` accepts are understood.
    """
    for read in (_png_size, _jpeg_size, _gif_size, _bmp_size, _webp_size):
        if (size := read(payload)) is not None:
            width, height = size
            return (width, height) if width > 0 and height > 0 else None

    return None


def _png_size(payload: bytes) -> tuple[int, int] | None:
    if payload[:8] != PNG_SIGNATURE or payload[12:16] != b"IHDR" or len(payload) < 24:
        return None

    return struct.unpack(">II", payload[16:24])


def _gif_size(payload: bytes) -> tuple[int, int] | None:
    if payload[:4] != b"GIF8" or len(payload) < 10:
        return None

    return struct.unpack("<HH", payload[6:10])


def _bmp_size(payload: bytes) -> tuple[int, int] | None:
    if payload[:2] != b"BM" or len(payload) < 26:
        return None

    (header_size,) = struct.unpack("<I", payload[14:18])
    if header_size == 12:  # the old OS/2 header: 16-bit fields
        return struct.unpack("<HH", payload[18:22])

    # A negative height only says the rows are stored top-down.
    width, height = struct.unpack("<ii", payload[18:26])
    return abs(width), abs(height)


def _webp_size(payload: bytes) -> tuple[int, int] | None:
    if payload[:4] != b"RIFF" or payload[8:12] != b"WEBP" or len(payload) < 30:
        return None

    kind = payload[12:16]
    if kind == b"VP8 ":  # lossy
        if payload[23:26] != b"\x9d\x01\x2a":
            return None
        width, height = struct.unpack("<HH", payload[26:30])
        return width & 0x3FFF, height & 0x3FFF

    if kind == b"VP8L":  # lossless: two 14-bit fields, each stored minus one
        if payload[20] != 0x2F:
            return None
        (bits,) = struct.unpack("<I", payload[21:25])
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1

    if kind == b"VP8X":  # extended: 24-bit canvas size, each stored minus one
        width = int.from_bytes(payload[24:27], "little") + 1
        height = int.from_bytes(payload[27:30], "little") + 1
        return width, height

    return None


#: Markers that carry a frame size: SOF0-SOF15, less the three that are not frames.
_JPEG_NOT_A_FRAME = (0xC4, 0xC8, 0xCC)  # DHT, the JPG extension, DAC


def _jpeg_size(payload: bytes) -> tuple[int, int] | None:
    if payload[:3] != b"\xff\xd8\xff":
        return None

    # Walked segment by segment, never searched for: a camera's APP1 holds a whole
    # second JPEG, thumbnail first, and its size marker is not the picture's.
    position, end = 2, len(payload)
    while position + 4 <= end:
        if payload[position] != 0xFF:
            position += 1  # libjpeg skips stray bytes between segments, so this does
            continue

        marker = payload[position + 1]
        if marker == 0xFF:  # a fill byte in front of a marker
            position += 1
            continue
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD8:  # no length follows
            position += 2
            continue
        if marker in (0xD9, 0xDA):  # EOI, SOS: the picture's size had to come first
            return None

        (length,) = struct.unpack(">H", payload[position + 2 : position + 4])
        if 0xC0 <= marker <= 0xCF and marker not in _JPEG_NOT_A_FRAME:
            if position + 9 > end:
                return None
            height, width = struct.unpack(">HH", payload[position + 5 : position + 9])
            return width, height

        position += 2 + length

    return None


def decode_image(
    payload: bytes,
    *,
    max_side: int,
    max_pixels: int,
    label: str,
    allowed_types: list[str] | None = None,
) -> np.ndarray:
    """Decode image bytes into a BGR ndarray, downscaled to `max_side`.

    `max_pixels` is checked against the header first, so a picture that would take
    gigabytes to decode is refused without being decoded. 0 turns that off.

    `allowed_types` holds what the bytes *are* to the list a declared Content-Type is
    held to (`ensure_content_type`). That check alone reads a label, and only when one
    is sent: GIF - never in the list - was decoded for anybody who called it a PNG, and
    a list narrowed to JPEG and PNG still had BMP and WebP decoded the same way. `*`
    in the list, or no list, checks nothing.
    """
    import cv2

    kind = sniffed_image_type(payload)
    if kind is None:
        raise InvalidUploadError(f"{label} is not a recognisable image file.")

    if (
        allowed_types is not None
        and "*" not in allowed_types
        and kind not in [item.lower() for item in allowed_types]
    ):
        raise UnsupportedMediaError(
            f"{label} is an {kind} file, which is not an accepted image type.",
            details={"content_type": kind, "allowed": allowed_types},
        )

    if max_pixels > 0:
        size = image_dimensions(payload)
        if size is None:
            # Not waved through: a size nobody could read is a size nobody checked.
            raise InvalidUploadError(f"{label} could not be decoded as an image.")

        width, height = size
        if width * height > max_pixels:
            raise PayloadTooLargeError(
                f"{label} is {width} x {height} pixels; the maximum is {max_pixels} pixels.",
                details={"width": width, "height": height, "max_pixels": max_pixels},
            )

    buffer = np.frombuffer(payload, dtype=np.uint8)
    try:
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error:
        # Most pictures it cannot read come back as None. One whose side is over 2^20
        # pixels does not: OpenCV raises on it, and 2,000,000 x 4 - a megabyte as a
        # 1-bit BMP, 8 megapixels and so under `max_pixels` - was an unhandled error
        # and a 500 where every other unreadable picture is a 422.
        image = None
    if image is None:
        raise InvalidUploadError(f"{label} could not be decoded as an image.")
    return downscale(image, max_side=max_side)


def downscale(image: np.ndarray, *, max_side: int) -> np.ndarray:
    """Shrink an image so its longest side is at most `max_side`."""
    import cv2

    height, width = image.shape[:2]
    longest = max(height, width)
    if max_side <= 0 or longest <= max_side:
        return image
    scale = max_side / float(longest)
    return cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def encode_jpeg(image: np.ndarray, *, max_side: int, quality: int) -> str | None:
    """Encode a frame as base64 JPEG, or None when it cannot be encoded.

    Downscaled first, because this travels inline in a JSON response: the caller
    wants a picture of the person the score was measured on, not the frame at
    detection resolution.
    """
    import cv2

    shrunk = downscale(image, max_side=max_side)
    ok, buffer = cv2.imencode(".jpg", shrunk, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])

    if not ok:
        return None

    return base64.b64encode(buffer.tobytes()).decode()
