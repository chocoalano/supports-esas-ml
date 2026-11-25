"""Audio uploads: receiving them, and deciding whether they are audio at all.

The layers, and which of them is an authority:

    bytes on disk ........ `receive_audio`   authority: absolute, content-blind
    declared type ........ route             authority: none - skipped when absent
    signature ............ `container_family` authority: none - early rejection only
    decoder opens it ..... `decode_audio`    authority: "a readable container"
    audio stream exists .. `decode_audio`    authority: "there is sound in it"
    decoded length ....... `decode_audio`    authority: the only honest duration

"The decoder opened it" is not proof of audio: FFmpeg has demuxers for images
and video too, and a video-only MP4 is a perfectly good container. Each layer
exists because the one before it lets something through.

The upload is decoded once, here, and what comes out - mono float32 samples at
`SAMPLE_RATE` - is both what is measured and what the engine is handed. It used
to be decoded twice, here to measure and again inside the engine's library, and
the two did not agree about a damaged file: we skipped a packet nobody could
decode and counted on, the library stopped at it for good, so a response
reported six seconds and transcribed three. One decode has one answer.

`av` (PyAV) is imported lazily, like every heavy dependency here, so a Face
runtime never loads it. It ships its own FFmpeg build, and so does OpenCV.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import UploadFile

from app.core.errors import (
    AudioDecodeError,
    AudioTooLongError,
    InvalidUploadError,
    NoAudioStreamError,
    PayloadTooLargeError,
    SpeechEngineUnavailableError,
)

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024
HEAD_BYTES = 64

#: The rate every upload is resampled to, and the rate engines are handed. Whisper's own
#: input rate, so the local engine takes the samples as they are; an engine that wants
#: another rate is told this one (`AudioSamples.sample_rate`) and converts for itself.
SAMPLE_RATE = 16_000


def _adts(head: bytes) -> bool:
    # 12-bit sync, then ID, then a 2-bit layer that is always 00 for AAC.
    return len(head) >= 2 and head[0] == 0xFF and head[1] & 0xF6 == 0xF0


def _mpeg_audio(head: bytes) -> bool:
    # 11-bit frame sync. Checked after ADTS, which shares the first 11 bits.
    return len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0


#: Container signatures, in the order they are tried. `supported_containers` in
#: `/speech/capabilities` is derived from this table rather than from a setting,
#: so it cannot claim a format the code does not recognise.
SIGNATURES: tuple[tuple[str, Callable[[bytes], bool]], ...] = (
    ("wav", lambda head: head[:4] == b"RIFF" and head[8:12] == b"WAVE"),
    ("flac", lambda head: head[:4] == b"fLaC"),
    ("ogg", lambda head: head[:4] == b"OggS"),
    ("webm", lambda head: head[:4] == b"\x1a\x45\xdf\xa3"),
    ("mp4", lambda head: head[4:8] == b"ftyp"),
    # An ID3v2 tag says "tagged audio follows", usually MP3; the decoder decides.
    ("mp3", lambda head: head[:3] == b"ID3"),
    ("aac", _adts),
    ("mp3", _mpeg_audio),
)

SUPPORTED_CONTAINERS: tuple[str, ...] = tuple(dict.fromkeys(name for name, _ in SIGNATURES))

#: FFmpeg demuxers a file may be read with, as `container.format.name` reports
#: them. Anything else is refused even when it opens.
#:
#: This is the line that matters for what faster-whisper does next. It opens the
#: same path with the same `av` build, and FFmpeg probing is a function of the
#: bytes and the file name - both identical here, the name carrying no suffix -
#: so the demuxer allowed here is the demuxer it gets. None of these follow a
#: reference out of the file: no playlist, no concat list, no image sequence.
AUDIO_DEMUXERS = frozenset(
    {
        "wav",
        "mp3",
        "aac",
        "ogg",
        "flac",
        "matroska,webm",
        "mov,mp4,m4a,3gp,3g2,mj2",
    }
)


#: Demuxers whose reported length can be a guess rather than a length.
#:
#: An MP3 or a raw AAC stream with no Xing/Info header has none, so FFmpeg
#: divides the file size by the bit rate of its first frames - and a recording
#: that changes bit rate, or was cut or joined, is off by a multiple. Metadata
#: may refuse a file early only where it is a length; for these the decoded
#: count, which is the authority anyway, decides.
ESTIMATED_DURATION_DEMUXERS = frozenset({"mp3", "aac"})


@dataclass(frozen=True)
class AudioInfo:
    """What the decoder found. `duration_seconds` is decoded, never declared.

    `sample_rate` and `channels` describe the file as it was uploaded; the
    samples an engine gets are always mono at `SAMPLE_RATE`.
    """

    container: str
    codec: str
    duration_seconds: float
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class AudioSamples:
    """Decoded sound, as an engine receives it: one channel of float32 in -1..1.

    Samples and a rate, and nothing of the decoder: any engine can take this - a
    local model as an array, a remote API as the WAV it writes from it.
    """

    samples: np.ndarray
    sample_rate: int


@dataclass(frozen=True)
class DecodedAudio:
    info: AudioInfo
    audio: AudioSamples


def container_family(head: bytes) -> str | None:
    """The container a file claims to be by its first bytes, or None.

    Early rejection, not a verdict: `ID3` followed by text passes here and is
    caught by the decoder. What it buys is not paying for a decoder on a file
    that is plainly a PDF.
    """
    for name, matches in SIGNATURES:
        if matches(head):
            return name

    return None


@asynccontextmanager
async def receive_audio(upload: UploadFile, *, max_bytes: int) -> AsyncIterator[Path]:
    """Stream an upload to a temp file that is removed on exit, success or not.

    Not `media.temp_file`, which keeps the caller's file extension. FFmpeg's
    probe weighs the file name, so a suffix chosen by the caller could steer
    which demuxer reads the bytes - here and again inside faster-whisper. The
    file is written without one, and the name the caller sent decides nothing.
    """
    # Not a `with` block: the file must outlive the write loop and be handed to
    # the decoder by path, so cleanup is done in the `finally` below instead.
    handle = tempfile.NamedTemporaryFile(prefix="fsa-audio-", suffix="", delete=False)  # noqa: SIM115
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
                    f"Audio exceeds the maximum size of {max_bytes} bytes.",
                    details={"filename": upload.filename, "max_bytes": max_bytes},
                )
            handle.write(chunk)
        handle.close()
        await upload.close()

        if total == 0:
            raise InvalidUploadError("Audio is empty.", details={"filename": upload.filename})
        yield path
    finally:
        if not handle.closed:
            handle.close()
        path.unlink(missing_ok=True)


def inspect_audio(path: Path, *, max_seconds: float) -> AudioInfo:
    """Validate an audio file and measure it, without keeping the sound.

    For callers that only want to know what a file is. It decodes exactly as
    `decode_audio` does - there is no second, cheaper way to measure a file.
    """
    return decode_audio(path, max_seconds=max_seconds).info


def decode_audio(path: Path, *, max_seconds: float) -> DecodedAudio:
    """Validate an audio file and decode it, or raise the error that says why not.

    Blocking and CPU-bound: call it from a worker thread. What it returns holds
    at most `max_seconds` of samples (plus one packet), so memory is bounded by
    the cap and not by the upload.

    Raises:
        InvalidUploadError: the first bytes match no audio container.
        AudioDecodeError: the decoder cannot read it, reads it as something
            other than audio, or finds no decodable sound in it.
        NoAudioStreamError: a readable container with no audio stream.
        AudioTooLongError: longer than `max_seconds`, by metadata or by decoding.
        SpeechEngineUnavailableError: PyAV is not installed.
    """
    with path.open("rb") as handle:
        head = handle.read(HEAD_BYTES)

    family = container_family(head)
    if family is None:
        raise InvalidUploadError(
            "Audio is not a recognisable audio file.",
            details={"supported_containers": list(SUPPORTED_CONTAINERS)},
        )

    av = _import_av()

    try:
        container = av.open(
            str(path),
            # A local file may only ever read local files. Belt and braces: no
            # allowed demuxer below opens anything, but this holds even for the
            # ones that are refused after opening.
            container_options={"protocol_whitelist": "file"},
            # As faster-whisper opens it: a tag in a legacy encoding is not a
            # reason to refuse the sound.
            metadata_errors="ignore",
        )
    except av.error.FFmpegError as exc:
        raise AudioDecodeError(
            "The audio could not be read.", details={"container": family}
        ) from exc

    with container:
        if container.format.name not in AUDIO_DEMUXERS:
            raise AudioDecodeError(
                "The file is not an audio container.",
                details={"supported_containers": list(SUPPORTED_CONTAINERS)},
            )

        if not container.streams.audio:
            raise NoAudioStreamError("The file contains no audio stream.")

        stream = container.streams.audio[0]

        if stream.codec_context is None:
            # FFmpeg has no decoder for this codec. PyAV does not raise for it:
            # decoding the stream's packets dereferences the missing context and
            # kills the process - every transcription in flight with it - so the
            # refusal has to come before the first `packet.decode()`.
            raise AudioDecodeError(
                "The audio uses a codec this server cannot decode.",
                details={"container": family, "reason": "codec_not_supported"},
            )

        declared = _declared_seconds(av, container, stream)
        if (
            declared is not None
            and declared > max_seconds
            and container.format.name not in ESTIMATED_DURATION_DEMUXERS
        ):
            # The cheap refusal: nothing has been decoded yet. Metadata is only
            # ever trusted in this direction - to say no early, never to say
            # yes, because it is sometimes absent and sometimes wrong.
            raise _too_long(declared, max_seconds, measured="metadata")

        samples = _decode_samples(av, container, stream, max_seconds)
        if not len(samples):
            raise AudioDecodeError("The file contains no decodable audio.")

        return DecodedAudio(
            info=AudioInfo(
                container=family,
                codec=stream.codec_context.name,
                # Of the samples themselves, so what a response reports is what was heard.
                duration_seconds=round(len(samples) / SAMPLE_RATE, 3),
                sample_rate=int(stream.codec_context.sample_rate or 0),
                channels=int(stream.codec_context.channels or 0),
            ),
            audio=AudioSamples(samples=samples, sample_rate=SAMPLE_RATE),
        )


def _declared_seconds(av, container, stream) -> float | None:  # noqa: ANN001 - lazy `av` types
    """Length according to the file itself, when it says. Browsers' WebM often does not."""
    if stream.duration is not None and stream.time_base:
        seconds = float(stream.duration * stream.time_base)
    elif container.duration is not None:
        seconds = container.duration / av.time_base
    else:
        return None

    return seconds if seconds > 0 else None


def _decode_samples(av, container, stream, max_seconds: float) -> np.ndarray:  # noqa: ANN001
    """Decode the audio stream to mono float32 at `SAMPLE_RATE`, stopping at the cap.

    The authority on length, and the only decode there is. It never decodes a
    long clip to the end in order to refuse it: the overshoot is at most one
    packet, and so is the memory held beyond the cap.

    One policy for a damaged file, applied once: a packet that cannot be decoded
    is skipped and the packets after it are still heard; a container that breaks
    is heard up to where it broke. Nothing else decodes the file afterwards, so
    there is no second opinion to disagree with this one.

    Every frame is resampled from *its own* format. Recordings are cut and joined
    - two files end to end, a recorder that changed its settings - and the frames
    after the join may have another sample rate or channel layout. A resampler is
    built for one input format, so a change of format flushes it and starts the
    next: a join is then just the next frame, not an error.
    """
    import numpy as np

    limit = max_seconds * SAMPLE_RATE
    chunks: list[np.ndarray] = []
    total = 0
    resampler = None
    shape: tuple[str, str, int] | None = None

    def convert(frame) -> None:  # noqa: ANN001 - lazy `av` types; None flushes
        nonlocal total
        try:
            converted = resampler.resample(frame)
        except (av.error.FFmpegError, ValueError) as exc:
            # A frame the resampler cannot take. Raised as a refusal of ours, so the
            # handler below - which is for a container that broke - does not mistake it
            # for the end of the file and answer with half a recording.
            raise AudioDecodeError(
                "The audio could not be converted for transcription.",
                details={"reason": "resample_failed"},
            ) from exc

        for piece in converted:
            chunk = piece.to_ndarray().reshape(-1)
            chunks.append(chunk)
            total += len(chunk)

    try:
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue

            for frame in frames:
                if not frame.sample_rate or not frame.samples:
                    continue

                found = (frame.format.name, frame.layout.name, frame.sample_rate)
                if found != shape:
                    if resampler is not None:
                        convert(None)
                    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
                    shape = found

                # Timestamps in a damaged or joined file jump and repeat; the samples are
                # in the order they were decoded, which is the order that matters.
                frame.pts = None
                convert(frame)

            if total > limit:
                raise _too_long(total / SAMPLE_RATE, max_seconds, measured="decoded")
    except av.error.FFmpegError:
        # The container itself broke mid-file. What was decoded before it is the
        # recording; if that is nothing, the caller says so.
        pass

    if resampler is not None:
        convert(None)

    if total > limit:
        # What the resampler was still holding can be what crosses the line.
        raise _too_long(total / SAMPLE_RATE, max_seconds, measured="decoded")

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    # 16-bit out of the resampler, float32 for engines: Whisper's own convention.
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _too_long(seconds: float, max_seconds: float, *, measured: str) -> AudioTooLongError:
    return AudioTooLongError(
        f"Audio is longer than the maximum of {max_seconds:g} seconds.",
        details={
            "max_seconds": max_seconds,
            # "At least" when measured by decoding: decoding stopped here.
            "duration_seconds": round(seconds, 3),
            "measured": measured,
        },
    )


def _import_av():  # noqa: ANN202 - the module itself
    try:
        import av
    except ImportError as exc:
        logger.error("PyAV is not installed (%s). Run `pip install -r requirements.txt`.", exc)
        raise SpeechEngineUnavailableError(
            "The audio decoder is not installed on this server.",
            details={"reason": "decoder_not_installed"},
        ) from exc

    return av
