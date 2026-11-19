"""What an upload's own name may do to the temp file it is written to.

The video is handed to OpenCV by path, and the extension is kept because the
decoder weighs it. The name comes off the wire, though, so only a plain extension
survives: anything else must not decide whether the request is a 4xx or a 500.
"""

from __future__ import annotations

import asyncio
import io

import pytest
from starlette.datastructures import UploadFile

from app.services.media import temp_file


async def suffix_used_for(filename: str | None) -> tuple[str, bool, bool]:
    """(suffix of the temp file, whether it held the upload, whether it is gone after)."""
    upload = UploadFile(file=io.BytesIO(b"payload"), filename=filename)

    async with temp_file(upload, max_bytes=100, label="Video") as path:
        held = path.read_bytes() == b"payload"
        suffix = path.suffix

    return suffix, held, not path.exists()


@pytest.mark.parametrize(
    ("filename", "suffix"),
    [
        ("clip.webm", ".webm"),
        ("CLIP.MP4", ".MP4"),
        ("archive.tar.gz", ".gz"),
        (None, ".bin"),
        ("no-extension", ".bin"),
    ],
)
def test_a_plain_extension_is_kept_and_anything_else_is_not_needed(filename, suffix):
    assert asyncio.run(suffix_used_for(filename)) == (suffix, True, True)


@pytest.mark.parametrize(
    "filename",
    [
        pytest.param("a." + "b" * 300, id="longer-than-a-file-name-may-be"),
        pytest.param("a.mp4\x00", id="a-nul-byte"),
        pytest.param("a.mp4 ; rm -rf", id="spaces-and-shell"),
        pytest.param("a.‮mp4", id="a-direction-override"),
    ],
)
def test_a_hostile_extension_falls_back_to_bin_instead_of_failing(filename):
    """The first two used to raise from `tempfile` - an unhandled exception, a 500.

    The other two never raised, but they put a string of the caller's choosing into
    a file name, which only a plain extension has any business doing.
    """
    assert asyncio.run(suffix_used_for(filename)) == (".bin", True, True)
