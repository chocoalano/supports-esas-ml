"""What the decoder is allowed to take a clip for.

FFmpeg decides what a file is from its content and from its name, and some of the things it
can decide are not video at all but a list of *other* files to play: an HLS playlist, a
concat script. The upload's own extension used to be kept on the temp file, so a clip named
`x.m3u8` holding a playlist that named a path on this server was read as that playlist and
the sampler decoded the server's file. A concat script needed no extension at all.

A clip is now one of the containers this service says it supports - told by its first bytes,
before OpenCV is handed the path - and its temp file never carries a name the caller chose.
"""

from __future__ import annotations

import asyncio
import io
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from starlette.datastructures import UploadFile

from app.core.config import Settings
from app.core.errors import VideoDecodeError
from app.services.media import temp_file
from app.services.video import OpenCVFrameSampler


def write_clip(path: Path, fourcc: str = "mp4v", frames: int = 12) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 30, (64, 48))
    assert writer.isOpened(), f"OpenCV was built without a {fourcc} writer for {path.suffix}"
    for index in range(frames):
        writer.write(np.full((48, 64, 3), index * 10, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every path OpenCV is asked to open."""
    paths: list[str] = []
    real = cv2.VideoCapture

    def recording(path, *args):  # noqa: ANN001 - standing in for an OpenCV class
        paths.append(str(path))
        return real(path, *args)

    monkeypatch.setattr(cv2, "VideoCapture", recording)
    return paths


# -- things that are a list of other files -----------------------------------------------------


def hls_playlist_naming(target: Path) -> bytes:
    return (
        "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXT-X-MEDIA-SEQUENCE:0\n"
        f"#EXTINF:10.0,\n{target}\n#EXT-X-ENDLIST\n"
    ).encode()


@pytest.mark.parametrize("suffix", [".m3u8", ".m3u", ".mp4", ".bin"])
def test_a_playlist_naming_a_file_on_this_server_is_not_played(
    tmp_path: Path, settings: Settings, opened: list[str], suffix: str
):
    """As `.m3u8` it was: the sampler returned the frames of the file the playlist named."""
    somebody_elses = write_clip(tmp_path / "somebody-elses.avi", "MJPG")
    upload = tmp_path / f"upload{suffix}"
    upload.write_bytes(hls_playlist_naming(somebody_elses))

    with pytest.raises(VideoDecodeError):
        OpenCVFrameSampler(settings).sample(upload)

    assert opened == []  # refused on its first bytes; the decoder never saw the path


@pytest.mark.parametrize("suffix", [".mp4", ".ffconcat", ".bin"])
def test_a_concat_script_naming_the_file_beside_it_is_not_played(
    tmp_path: Path, settings: Settings, opened: list[str], suffix: str
):
    """This one needed no extension: FFmpeg knows a concat script by its first line."""
    write_clip(tmp_path / "neighbour.avi", "MJPG")
    upload = tmp_path / f"upload{suffix}"
    upload.write_bytes(b"ffconcat version 1.0\nfile 'neighbour.avi'\n")

    with pytest.raises(VideoDecodeError):
        OpenCVFrameSampler(settings).sample(upload)

    assert opened == []


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(b"v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\nm=video 5004 RTP/AVP 96\r\n", id="sdp"),
        pytest.param(b"\xff\xd8\xff\xe0" + bytes(64), id="a-still-picture"),
        pytest.param(b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(32), id="riff-that-is-not-avi"),
        pytest.param(b"\x00\x00\x00\x18ftyp", id="too-short-to-be-anything"),
        pytest.param(b"", id="empty"),
    ],
)
def test_what_is_not_one_of_the_supported_containers_is_never_opened(
    tmp_path: Path, settings: Settings, opened: list[str], payload: bytes
):
    upload = tmp_path / "upload.bin"
    upload.write_bytes(payload)

    with pytest.raises(VideoDecodeError) as refusal:
        OpenCVFrameSampler(settings).sample(upload)

    assert opened == []
    assert refusal.value.details == {"reason": "unrecognised_container"}


# -- the containers the service says it supports ---------------------------------------------


@pytest.mark.parametrize(
    ("extension", "fourcc"),
    [
        ("mp4", "mp4v"),
        ("mp4", "avc1"),
        ("mov", "mp4v"),
        ("3gp", "mp4v"),
        ("mkv", "mp4v"),
        ("webm", "VP80"),
        ("webm", "VP90"),
        ("avi", "MJPG"),
    ],
)
def test_each_supported_container_is_read_whatever_its_file_is_called(
    tmp_path: Path, settings: Settings, extension: str, fourcc: str
):
    """The temp file is `.bin` now, so the decoder has the content to go on and nothing else."""
    clip = write_clip(tmp_path / f"clip.{extension}", fourcc)
    renamed = Path(shutil.copy(clip, tmp_path / "upload.bin"))

    for path in (clip, renamed):
        assert len(OpenCVFrameSampler(settings).sample(path).frames) == 12


@pytest.mark.parametrize("atom", [b"moov", b"mdat", b"wide", b"free", b"skip"])
def test_a_quicktime_file_that_does_not_start_with_ftyp_is_still_handed_to_the_decoder(
    tmp_path: Path, settings: Settings, opened: list[str], atom: bytes
):
    """Older cameras write `.mov` with no `ftyp` box. Recognised, and the decoder's to judge."""
    upload = tmp_path / "upload.bin"
    upload.write_bytes(b"\x00\x00\x00\x10" + atom + bytes(64))

    with pytest.raises(VideoDecodeError):  # these 72 bytes are not a film
        OpenCVFrameSampler(settings).sample(upload)

    assert opened == [str(upload)]


# -- the name the upload came with ---------------------------------------------------------------


async def suffix_of_temp_file_for(filename: str | None) -> str:
    upload = UploadFile(file=io.BytesIO(b"payload"), filename=filename)

    async with temp_file(upload, max_bytes=100, label="Video") as path:
        return path.suffix


@pytest.mark.parametrize(
    "filename",
    ["clip.m3u8", "clip.M3U8", "list.ffconcat", "clip.webm", "clip.mp4", "stream.sdp", None],
)
def test_no_part_of_the_uploads_name_reaches_the_temp_file(filename: str | None):
    assert asyncio.run(suffix_of_temp_file_for(filename)) == ".bin"
