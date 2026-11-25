"""Real audio files, encoded with PyAV while the suite runs.

Generated rather than checked in: the validator under test is the FFmpeg
decoder's judgement, so the files have to be what an encoder really produces -
including the WebM a browser's MediaRecorder writes, which declares no duration
at all (the muxer's `live` mode reproduces exactly that).
"""

from __future__ import annotations

import io
import math
from fractions import Fraction
from functools import lru_cache

import av
import numpy as np


def _tone(seconds: float, rate: int) -> np.ndarray:
    samples = int(seconds * rate)
    t = np.arange(samples) / rate
    return (0.3 * np.sin(2 * math.pi * 440.0 * t) * 32767).astype(np.int16)


@lru_cache
def encode(
    container: str, codec: str, *, seconds: float, rate: int = 48000, live: bool = False
) -> bytes:
    """A mono 440 Hz tone of `seconds`, in `container` with `codec`."""
    buffer = io.BytesIO()
    options = {"live": "1"} if live else {}

    with av.open(buffer, "w", format=container, container_options=options) as output:
        stream = output.add_stream(codec, rate=rate)
        stream.layout = "mono"
        pcm = _tone(seconds, rate)
        step = stream.codec_context.frame_size or 1024

        for start in range(0, len(pcm), step):
            frame = av.AudioFrame.from_ndarray(
                pcm[start : start + step].reshape(1, -1), format="s16", layout="mono"
            )
            frame.sample_rate = rate
            frame.pts = start
            frame.time_base = Fraction(1, rate)
            for packet in stream.encode(frame):
                output.mux(packet)

        for packet in stream.encode(None):
            output.mux(packet)

    return buffer.getvalue()


def wav(seconds: float = 2.0) -> bytes:
    return encode("wav", "pcm_s16le", seconds=seconds, rate=16000)


def mp3(seconds: float = 2.0) -> bytes:
    return encode("mp3", "libmp3lame", seconds=seconds, rate=44100)


def m4a(seconds: float = 2.0) -> bytes:
    return encode("mp4", "aac", seconds=seconds, rate=44100)


def ogg_opus(seconds: float = 2.0) -> bytes:
    return encode("ogg", "libopus", seconds=seconds)


def flac(seconds: float = 2.0) -> bytes:
    return encode("flac", "flac", seconds=seconds, rate=16000)


def webm_opus(seconds: float = 2.0) -> bytes:
    return encode("webm", "libopus", seconds=seconds)


def recorder_webm(seconds: float = 2.0) -> bytes:
    """WebM/Opus with no duration anywhere, as a browser's MediaRecorder writes it."""
    return encode("webm", "libopus", seconds=seconds, live=True)


@lru_cache
def mp3_with_estimated_duration() -> bytes:
    """22 seconds of MP3 that FFmpeg believes is ~200: two encodings joined, no Xing tag.

    Without a Xing/Info header an MP3 has no length, so FFmpeg divides the file
    size by the bit rate of the first frames. Two seconds at 32 kbps followed by
    twenty at 320 kbps - what a recording stitched together from different
    encodings looks like - makes that division wrong by a factor of nine.
    """

    def encode_part(seconds: float, bit_rate: int) -> bytes:
        buffer = io.BytesIO()
        options = {"write_xing": "0", "id3v2_version": "0"}
        rng = np.random.default_rng(1)

        with av.open(buffer, "w", format="mp3", container_options=options) as output:
            stream = output.add_stream("libmp3lame", rate=44100)
            stream.layout = "mono"
            stream.bit_rate = bit_rate
            for _ in range(int(seconds * 44100 / 1152)):
                frame = av.AudioFrame.from_ndarray(
                    rng.uniform(-0.3, 0.3, (1, 1152)).astype("float32"),
                    format="fltp",
                    layout="mono",
                )
                frame.sample_rate = 44100
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode(None):
                output.mux(packet)

        return buffer.getvalue()

    return encode_part(2, 32_000) + encode_part(20, 320_000)


def webm_with_undecodable_codec(seconds: float = 1.0) -> bytes:
    """A WebM whose audio track names a codec FFmpeg has no decoder for.

    Only the codec id is changed, to one of the same length, so every EBML size
    stays valid: the container opens, the demuxer finds an audio stream, and
    that stream has no codec context to decode with.
    """
    payload = webm_opus(seconds)
    assert b"A_OPUS" in payload, "the encoder no longer writes the codec id this relies on"

    return payload.replace(b"A_OPUS", b"A_XXXX")


@lru_cache
def mp4_video_only(frames: int = 10) -> bytes:
    """A perfectly valid MP4 with a picture and no sound."""
    buffer = io.BytesIO()

    with av.open(buffer, "w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(frames):
            image = np.full((48, 64, 3), index * 20 % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)

    return buffer.getvalue()


PNG_HEADER = b"\x89PNG\r\n\x1a\n"


@lru_cache
def mp3_without_tags(seconds: float = 2.0, rate: int = 44100) -> bytes:
    """Bare MPEG audio frames: no ID3 tag in front and no Xing frame, so two of them joined
    are one unbroken run of frames - whose sample rate may change half-way."""
    buffer = io.BytesIO()
    options = {"write_xing": "0", "id3v2_version": "0"}

    with av.open(buffer, "w", format="mp3", container_options=options) as output:
        stream = output.add_stream("libmp3lame", rate=rate)
        stream.layout = "mono"
        for index in range(int(seconds * rate / 1152)):
            t = (np.arange(1152) + index * 1152) / rate
            frame = av.AudioFrame.from_ndarray(
                (0.3 * np.sin(2 * math.pi * 440.0 * t)).astype("float32").reshape(1, -1),
                format="fltp",
                layout="mono",
            )
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)

    return buffer.getvalue()


def with_a_damaged_middle(payload: bytes, length: int = 400) -> bytes:
    """`payload` with `length` bytes in its middle zeroed: a few packets nobody can decode,
    and good audio on both sides of them."""
    middle = len(payload) // 2

    return payload[:middle] + bytes(length) + payload[middle + length :]
