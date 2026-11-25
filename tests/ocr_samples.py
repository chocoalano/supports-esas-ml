"""Synthetic documents with known ground truth, built while the suite runs.

Nothing here is a real document and nothing is checked in as a binary. Text is drawn with
Pillow's bundled font (the same on every platform), and PDFs are written by hand so that a
page can hold exactly what a test says it holds: a text layer, a picture, both, or neither.
"""

from __future__ import annotations

import base64
import io
import zlib
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE_W, PAGE_H = 612, 792  # US Letter, in PDF points
PNG_SIGNATURE_FOR_TESTS = b"\x89PNG\r\n\x1a\n"


def render_text(
    lines: list[str],
    *,
    size: tuple[int, int] = (1600, 900),
    font_px: int = 44,
    ink: int = 0,
    paper: int = 255,
    margin: int = 60,
    line_gap: float = 1.9,
) -> np.ndarray:
    """Black text on white as a grayscale array. Deterministic: no antialiasing choices."""
    image = Image.new("L", size, paper)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=font_px)

    for index, line in enumerate(lines):
        draw.text((margin, margin + index * font_px * line_gap), line, fill=ink, font=font)

    return np.asarray(image)


def low_contrast(array: np.ndarray, *, ink: int = 150, paper: int = 190) -> np.ndarray:
    """The same picture squeezed into a narrow grey band, as a faded photocopy is."""
    scaled = ink + (array.astype(np.float32) / 255.0) * (paper - ink)
    return scaled.astype(np.uint8)


def rotated(array: np.ndarray, degrees: float) -> np.ndarray:
    """Counter-clockwise by `degrees`, on a white canvas big enough to keep every corner."""
    turned = Image.fromarray(array).rotate(
        degrees, expand=True, fillcolor=255, resample=Image.BICUBIC
    )

    return np.asarray(turned)


def png(array: np.ndarray, *, mode: str | None = None) -> bytes:
    image = Image.fromarray(array)
    if mode:
        image = image.convert(mode)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def png_rgba_transparent_text(lines: list[str]) -> bytes:
    """Black text on a *transparent* background. Read naively it is a black square."""
    base = render_text(lines)
    rgba = np.zeros((*base.shape, 4), dtype=np.uint8)
    rgba[..., 3] = 255 - base  # ink is opaque, paper is transparent; colour channels stay black
    return png(rgba)


# --- PDF ----------------------------------------------------------------------------------------


@dataclass
class PdfPage:
    text: list[str] = field(default_factory=list)
    #: A grayscale picture, drawn over `image_box` (x, y, width, height in points), or the
    #: whole page.
    image: np.ndarray | None = None
    image_box: tuple[float, float, float, float] | None = None
    rotate: int = 0
    #: Where the first text line starts, in points from the bottom-left.
    text_origin: tuple[float, float] = (72, 700)
    #: Size of the text and the distance between its lines, in points.
    font_size: float = 14
    leading: float = 22
    #: What a character of `text` *means*, when it is not itself: {"*": "\U0001F600"} makes
    #: every `*` on the page a character whose text is that emoji (a /ToUnicode map on the font),
    #: which is how a PDF carries text outside Latin-1.
    to_unicode: dict[str, str] | None = None


def _escape(text: str) -> bytes:
    raw = text.encode("latin-1", errors="replace")
    raw = raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    # A control character is written as an octal escape, so that a NUL in a line is a NUL in the
    # PDF's string and not an end of line some reader normalised.
    return b"".join(b"\\%03o" % byte if byte < 0x20 else bytes([byte]) for byte in raw)


def _to_unicode_cmap(mapping: dict[str, str]) -> bytes:
    rows = b" ".join(
        # `surrogatepass`: a test may map a character to half a pair, as a broken PDF does.
        b"<%02X> <%s>"
        % (ord(code), meaning.encode("utf-16-be", "surrogatepass").hex().upper().encode())
        for code, meaning in mapping.items()
    )

    return (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /Suite def "
        b"/CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange "
        b"%d beginbfchar " % len(mapping) + rows + b" endbfchar endcmap end end"
    )


def build_pdf(pages: list[PdfPage]) -> bytes:
    """A valid PDF with Helvetica text and/or a flate-compressed grayscale picture per page."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # patched below, once the page tree exists
    tree = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids: list[int] = []

    for page in pages:
        content = b""
        page_font = font
        if page.to_unicode:
            cmap = _to_unicode_cmap(page.to_unicode)
            table = add(f"<< /Length {len(cmap)} >>\nstream\n".encode() + cmap + b"\nendstream")
            page_font = add(
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
                + f"/ToUnicode {table} 0 R >>".encode()
            )
        resources = f"/Font << /F1 {page_font} 0 R >>"

        if page.image is not None:
            height, width = page.image.shape
            stream = zlib.compress(page.image.tobytes())
            picture = add(
                (
                    f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                    f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
                    f"/Length {len(stream)} >>\nstream\n"
                ).encode()
                + stream
                + b"\nendstream"
            )
            x, y, w, h = page.image_box or (0, 0, PAGE_W, PAGE_H)
            content += f"q {w} 0 0 {h} {x} {y} cm /Im1 Do Q\n".encode()
            resources += f" /XObject << /Im1 {picture} 0 R >>"

        for index, line in enumerate(page.text):
            x, y = page.text_origin
            content += (
                f"BT /F1 {page.font_size:g} Tf {x:g} {y - index * page.leading:g} Td (".encode()
                + _escape(line)
                + b") Tj ET\n"
            )

        body = add(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"endstream")
        rotate = f" /Rotate {page.rotate}" if page.rotate else ""
        kids.append(
            add(
                (
                    f"<< /Type /Page /Parent {tree} 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}]{rotate} "
                    f"/Resources << {resources} >> /Contents {body} 0 R >>"
                ).encode()
            )
        )

    objects[catalog - 1] = f"<< /Type /Catalog /Pages {tree} 0 R >>".encode()
    refs = " ".join(f"{k} 0 R" for k in kids)
    objects[tree - 1] = f"<< /Type /Pages /Kids [{refs}] /Count {len(kids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    trailer = f"<< /Size {len(objects) + 1} /Root {catalog} 0 R >>"
    out += f"trailer\n{trailer}\nstartxref\n{xref}\n%%EOF\n".encode()

    return bytes(out)


def digital_pdf(*pages: list[str], rotate: int = 0) -> bytes:
    return build_pdf([PdfPage(text=list(lines), rotate=rotate) for lines in pages])


def scanned_pdf(*pictures: np.ndarray) -> bytes:
    """Each page is one picture and no text layer at all: what a scanner produces."""
    return build_pdf([PdfPage(image=picture) for picture in pictures])


#: A one-page PDF encrypted with AES-256 under the user password "userpw" (owner "ownerpw"), made
#: once with . Its only content is the synthetic sentence
#: "Dokumen rahasia sintetis". Kept as bytes here because no library the suite depends on can
#: write an encrypted PDF.
PASSWORD_PROTECTED_PDF = base64.b64decode(
    "JVBERi0xLjcKJb/3ov4KMSAwIG9iago8PCAvRXh0ZW5zaW9ucyA8PCAvQURCRSA8PCAvQmFzZVZlcnNpb24g"
    "LzEuNyAvRXh0ZW5zaW9uTGV2ZWwgOCA+PiA+PiAvUGFnZXMgMiAwIFIgL1R5cGUgL0NhdGFsb2cgPj4KZW5k"
    "b2JqCjIgMCBvYmoKPDwgL0NvdW50IDEgL0tpZHMgWyAzIDAgUiBdIC9UeXBlIC9QYWdlcyA+PgplbmRvYmoK"
    "MyAwIG9iago8PCAvQ29udGVudHMgNCAwIFIgL01lZGlhQm94IFsgMCAwIDYxMiA3OTIgXSAvUGFyZW50IDIg"
    "MCBSIC9SZXNvdXJjZXMgPDwgL0ZvbnQgPDwgL0YxIDUgMCBSID4+ID4+IC9UeXBlIC9QYWdlID4+CmVuZG9i"
    "ago0IDAgb2JqCjw8IC9MZW5ndGggOTYgL0ZpbHRlciAvRmxhdGVEZWNvZGUgPj4Kc3RyZWFtCj+D0JKZwL3/"
    "bllHGnDm2vVdY/4QEqMTFlfEK2x8dLnG0UmmM1i4WFP0neGEVYNYgo3uIVQ4fOX6xag1hSenQM1nHMbF87sX"
    "OD/GGJzd6WYvsHGW001E5JkjywifBmbqxmVuZHN0cmVhbQplbmRvYmoKNSAwIG9iago8PCAvQmFzZUZvbnQg"
    "L0hlbHZldGljYSAvU3VidHlwZSAvVHlwZTEgL1R5cGUgL0ZvbnQgPj4KZW5kb2JqCjYgMCBvYmoKPDwgL0NG"
    "IDw8IC9TdGRDRiA8PCAvQXV0aEV2ZW50IC9Eb2NPcGVuIC9DRk0gL0FFU1YzIC9MZW5ndGggMzIgPj4gPj4g"
    "L0ZpbHRlciAvU3RhbmRhcmQgL0xlbmd0aCAyNTYgL08gPDExYjYwNjJkM2E3YmJmY2RmMzI3ZWIwMzI0ZGM1"
    "MDA2N2YyZDhiNjU4YzM5MDQxOTE5NTAxOTNiNzllMjJkOTI5NmM3YmEwN2I4Y2M0M2ZkMjM4MmEwM2M4MDU3"
    "NzBkOD4gL09FIDw5NjY3MjJiMTU3NjkwZDhjODcxZGU3OWQzOTE0MGQ2OWMyOTAyOTIxZjdkZTNlMmU4YjBk"
    "NGJiOGEyNzc3YzAwPiAvUCAtNCAvUGVybXMgPDk4ODBmNmI0ODdjNmYxZTU4MmU1ZDljNzI2Y2Q1MTI3PiAv"
    "UiA2IC9TdG1GIC9TdGRDRiAvU3RyRiAvU3RkQ0YgL1UgPGZmNDQ0YmY0MDE5YWRhNGJjMDA3NTg3MTA1YTU4"
    "ZTNjMWNiYTY5ZjYwMjc3NzNjYTlmNDNkZTIyM2ExMjdmNDlmZGM3NWNkMTFmOGUzY2NkMGEzODE4ZjQ1M2Ri"
    "YmIwZT4gL1VFIDw4YThjN2FkYTY5Y2U5NmMxNDRjZmE0NWE4MWVjYzFlYTFmODE5ZTgwZWEyMzUwNWQyNjI1"
    "Y2JjYTJkYjEyMDEwPiAvViA1ID4+CmVuZG9iagp4cmVmCjAgNwowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAw"
    "MDAwMTUgMDAwMDAgbiAKMDAwMDAwMDEzMCAwMDAwMCBuIAowMDAwMDAwMTg5IDAwMDAwIG4gCjAwMDAwMDAz"
    "MTcgMDAwMDAgbiAKMDAwMDAwMDQ4MyAwMDAwMCBuIAowMDAwMDAwNTUzIDAwMDAwIG4gCnRyYWlsZXIgPDwg"
    "L1Jvb3QgMSAwIFIgL1NpemUgNyAvSUQgWzxmNzRlOGU3ZjRkMTdiYmY1ZDllODNlODAxZjJlZTU4NT48Zjc0"
    "ZThlN2Y0ZDE3YmJmNWQ5ZTgzZTgwMWYyZWU1ODU+XSAvRW5jcnlwdCA2IDAgUiA+PgpzdGFydHhyZWYKMTEw"
    "MAolJUVPRgo="
)
