"""Pictures: a PNG into a grayscale array, made as readable as it can be made without changing it.

Everything here is a pure function of its input. There is no random state and nothing adaptive
across requests, so the same bytes always give the same pixels - which is what lets the
preprocessing have regression tests and not just a look at the output.

What it deliberately does not do: binarise (Tesseract does that, better, knowing the layout),
denoise (a filter strong enough to matter eats full stops and the dots of an i), or sharpen.
Every one of those was weighed against what it can remove from a number on an invoice.
"""

from __future__ import annotations

import numpy as np

from app.core.errors import (
    DocumentDecodeError,
    InvalidUploadError,
    OcrEngineUnavailableError,
    PayloadTooLargeError,
    UnsupportedMediaError,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: A page whose darkest and lightest pixels are closer than this is stretched to the full range.
LOW_CONTRAST_RANGE = 160


def sniff(head: bytes) -> str:
    """`png` or `pdf` from the first bytes, or the refusal that says why not.

    The signature is the authority; neither the file name nor the declared Content-Type is
    read for this.
    """
    if head.startswith(PNG_SIGNATURE):
        return "png"
    if b"%PDF-" in head[:1024]:
        return "pdf"
    if head.startswith((b"\xff\xd8\xff", b"GIF8", b"BM", b"II*\x00", b"MM\x00*")) or (
        head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    ):
        raise UnsupportedMediaError(
            "Only PNG and PDF documents are accepted.",
            details={"supported": ["png", "pdf"]},
        )

    raise InvalidUploadError(
        "The upload is not a PNG or a PDF document.", details={"supported": ["png", "pdf"]}
    )


def decode_png(data: bytes, *, max_pixels: int) -> np.ndarray:
    """A PNG as 8-bit grayscale, transparency flattened onto white.

    The size is read from the header and checked before a pixel is decoded: a 240 KB PNG can
    declare gigapixels, and it is the decoder that would pay for it.
    """
    import io

    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise OcrEngineUnavailableError(
            "The image library is not installed on this server.",
            details={"reason": "image_library_not_installed"},
        ) from exc

    try:
        # Pillow's own guard is off because it is replaced here by one that says which limit.
        Image.MAX_IMAGE_PIXELS = None
        image = Image.open(io.BytesIO(data))
        width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise DocumentDecodeError("The PNG could not be read.") from exc

    if width * height > max_pixels:
        raise PayloadTooLargeError(
            f"The image is {width} x {height} pixels; the maximum is {max_pixels} pixels.",
            details={"limit": "image_pixels", "width": width, "height": height, "max": max_pixels},
        )

    try:
        image.load()
        return _flatten(image)
    except (OSError, ValueError, SyntaxError, MemoryError) as exc:
        raise DocumentDecodeError("The PNG could not be read.") from exc
    finally:
        image.close()


def _flatten(image) -> np.ndarray:  # noqa: ANN001 - a PIL image
    from PIL import Image

    if image.mode in ("I;16", "I;16B", "I;16L", "I"):
        # 16-bit grayscale: keep the high byte rather than letting a clip to 255 turn it white.
        array = np.asarray(image, dtype=np.uint32)
        return (array >> 8).astype(np.uint8) if array.max() > 255 else array.astype(np.uint8)

    if "A" in image.getbands() or image.info.get("transparency") is not None:
        rgba = image.convert("RGBA")
        paper = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return np.asarray(Image.alpha_composite(paper, rgba).convert("L"))

    return np.asarray(image.convert("L"))


def prepare(gray: np.ndarray) -> np.ndarray:
    """Stretch a faded picture to the full range; leave a normal one exactly as it is.

    Measured from the darkest and the lightest pixel, not from percentiles: on a page that is
    mostly paper, ink and its antialiased edge are a few percent of the pixels, and a percentile
    reads the grey of that edge as "the darkest" - which made ordinary pages look faded. A
    single stray dark speck makes a faded page look normal, and the page is then left as it
    is: the safe way to be wrong.
    """
    if gray.size == 0:
        return gray

    low, high = int(gray.min()), int(gray.max())
    if high - low >= LOW_CONTRAST_RANGE or high <= low:
        return gray

    stretched = (gray.astype(np.float32) - low) * (255.0 / (high - low))

    return np.clip(np.rint(stretched), 0, 255).astype(np.uint8)


def rotate_clockwise(gray: np.ndarray, degrees: int) -> np.ndarray:
    """Turn a picture a quarter at a time. Exact: no interpolation, so no pixel is invented."""
    if degrees % 360 == 0:
        return gray

    return np.ascontiguousarray(np.rot90(gray, k=-(degrees // 90)))


# --- skew --------------------------------------------------------------------------------------

#: The range searched, in degrees. A page tilted further than this was not scanned crooked, it
#: was photographed at an angle, and turning it would only make something else of it.
MAX_SKEW = 10.0
#: Smaller than this is not worth a resampling, which softens every edge it touches.
MIN_SKEW = 0.4
#: How much sharper the straightened page's rows of text must be than the page as it is, and how
#: far its best angle must stand out from the rest of the angles searched. Both were chosen
#: from measurements, not by feel - tilted text scored a gain of at least 4.2 and a peak 16.8
#: times the median, while white noise, salt-and-pepper, a gradient and text tilted beyond the
#: range scored at most 1.9 and 1.6 - and both must hold, so that a page with no lines of text
#: to measure is left exactly as it is.
MIN_SKEW_GAIN = 2.0
MIN_SKEW_PEAK = 8.0
#: The short side of the shrunken copy the angle is searched on must be at least this many
#: pixels. Shrinking keeps the proportions, so a strip far longer than it is wide - a 1 x 2000
#: PNG, a PDF page one point across - would be left with a short side of no pixels at all, which
#: OpenCV answers with an assertion (and the request with a 500). A few pixels hold no rows of
#: text to measure a tilt from either, so such a picture is level by definition.
MIN_SKEW_SIDE = 8


def estimate_skew(gray: np.ndarray) -> float:
    """Degrees to turn the page counter-clockwise to make its lines of text level, or 0.0.

    Text in rows leaves a projection of its ink onto the vertical axis with sharp ridges and
    clean gaps; tilt smears them. The angle that makes the ridges sharpest is the page's. It is
    searched on a shrunken copy and in two passes, and it is a pure function of the pixels.
    """
    import cv2

    if gray.size == 0:
        return 0.0

    scale = 800.0 / max(gray.shape)
    if scale < 1 and min(gray.shape) * scale < MIN_SKEW_SIDE:
        return 0.0

    small = (
        cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else gray
    )
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() / 255.0 < 0.001:  # next to no ink: nothing to measure a line from
        return 0.0

    height, width = ink.shape

    def sharpness(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        turned = cv2.warpAffine(ink, matrix, (width, height), flags=cv2.INTER_NEAREST)
        rows = turned.sum(axis=1, dtype=np.float64)

        return float(np.sum(np.diff(rows) ** 2))

    grid = np.arange(-MAX_SKEW, MAX_SKEW + 0.01, 0.5)
    scores = np.array([sharpness(angle) for angle in grid])
    coarse = float(grid[int(scores.argmax())])
    level = sharpness(0.0)
    median = float(np.median(scores))
    if (
        level <= 0
        or median <= 0
        or abs(coarse) >= MAX_SKEW - 0.5  # best at the edge: the real tilt is out of range
        or scores.max() / level < MIN_SKEW_GAIN
        or scores.max() / median < MIN_SKEW_PEAK
    ):
        return 0.0

    fine = max(
        np.arange(coarse - 0.5, coarse + 0.51, 0.1),
        key=lambda angle: (sharpness(angle), -abs(angle)),
    )

    return round(float(fine), 2) if abs(fine) >= MIN_SKEW else 0.0


def deskew(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """The page with its text level, and the matrix that takes its pixels back to the original.

    The canvas grows to hold every corner - nothing is cut off - and new area is paper white.
    Returns the page unchanged and `None` when it is level or cannot be measured.
    """
    import cv2

    angle = estimate_skew(gray)
    if angle == 0.0:
        return gray, None

    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = (
        int(np.ceil(height * sin + width * cos)),
        int(np.ceil(height * cos + width * sin)),
    )
    matrix[0, 2] += new_w / 2.0 - width / 2.0
    matrix[1, 2] += new_h / 2.0 - height / 2.0
    level = cv2.warpAffine(gray, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=255)

    return level, cv2.invertAffineTransform(matrix)


def map_back(words, inverse: np.ndarray, width: int, height: int):  # noqa: ANN001, ANN201
    """Words read on the straightened page, re-placed on the page as it was.

    Each box's four corners go through the inverse of the turn and the box becomes the
    rectangle that holds them, so a box on a tilted line is a little taller than the text.
    That is the cost of an axis-aligned answer; the text is not changed.
    """
    from dataclasses import replace

    mapped = []
    for word in words:
        corners = np.array(
            [
                [word.left, word.top, 1.0],
                [word.left + word.width, word.top, 1.0],
                [word.left, word.top + word.height, 1.0],
                [word.left + word.width, word.top + word.height, 1.0],
            ]
        )
        points = corners @ inverse.T
        left, top = (
            max(int(np.floor(points[:, 0].min())), 0),
            max(int(np.floor(points[:, 1].min())), 0),
        )
        right = min(int(np.ceil(points[:, 0].max())), width)
        bottom = min(int(np.ceil(points[:, 1].max())), height)
        mapped.append(
            replace(
                word, left=left, top=top, width=max(right - left, 0), height=max(bottom - top, 0)
            )
        )

    return mapped


# --- a piece of the page, for reading it again ---------------------------------------------------

#: Margin around a box: half a line above and below, a little to each side.
REREAD_PAD_X = 0.005
REREAD_PAD_Y = 0.5
REREAD_BORDER = 12


def configure_vision(threads: int) -> None:
    """OpenCV on `threads` threads and without OpenCL, for this process.

    Its default is a thread per core and whatever accelerator it finds. On a host of one vCPU the
    first buys nothing and costs context switches, and the second would load a GPU runtime the
    service has no use for - so both are decided here, once, rather than left to the machine.

    Platform note, measured: on macOS the OpenCV wheel does its parallel work through Apple's GCD
    and ignores `setNumThreads` (`getNumThreads()` stays at the core count) and the
    `OPENCV_FOR_THREADS_NUM` variable alike, so the thread cap is a request there, not a fact.
    The wheel for Linux uses its own pthreads backend, which honours it; that has not been
    verified on a Linux host. Turning OpenCL off takes effect on both.
    """
    import cv2

    if cv2.getNumThreads() != threads:
        cv2.setNumThreads(threads)
    if cv2.ocl.useOpenCL():
        cv2.ocl.setUseOpenCL(False)


def crop_word(gray: np.ndarray, box, margin: int = 4) -> np.ndarray | None:  # noqa: ANN001
    """A word's own pixels with a few pixels of paper around them; None when the box is empty."""
    height, width = gray.shape
    x0 = max(0, int(box.x * width) - margin)
    x1 = min(width, round((box.x + box.width) * width) + margin)
    y0 = max(0, int(box.y * height) - margin)
    y1 = min(height, round((box.y + box.height) * height) + margin)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    return np.ascontiguousarray(gray[y0:y1, x0:x1])


def crop_for_reread(
    gray: np.ndarray,
    box,
    scale: float,
    *,
    border: int = REREAD_BORDER,  # noqa: ANN001
) -> np.ndarray | None:
    """The boxed region of an upright page, with a margin, enlarged and set in a paper frame.

    Reading one value alone, larger and with room around it, is a different question to the
    engine than reading the page it was on - which is what makes a second reading worth
    having. `None` when the box holds no pixels.
    """
    import cv2

    height, width = gray.shape
    pad_y = box.height * REREAD_PAD_Y
    x0 = max(0, round((box.x - REREAD_PAD_X) * width))
    x1 = min(width, round((box.x + box.width + REREAD_PAD_X) * width))
    y0 = max(0, round((box.y - pad_y) * height))
    y1 = min(height, round((box.y + box.height + pad_y) * height))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    piece = np.ascontiguousarray(gray[y0:y1, x0:x1])
    size = (round(piece.shape[1] * scale), round(piece.shape[0] * scale))
    if min(size) < 1:  # a scale that leaves no pixel: nothing to read, and OpenCV would assert
        return None

    enlarged = cv2.resize(piece, size, interpolation=cv2.INTER_CUBIC)

    return cv2.copyMakeBorder(
        enlarged, border, border, border, border, cv2.BORDER_CONSTANT, value=255
    )
