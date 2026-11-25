"""The audio that is measured is the audio the engine hears - all of it, and nothing else.

The service used to decode an upload twice: once to validate and measure it, and once more
inside the engine's own library, which read the same file by its own rules. The rules were
not the same. Measured with faster-whisper 1.2.1 on files this suite builds:

* a damaged packet in the middle of a recording: we skipped it and counted on, the library
  stopped at it for good - `200`, `duration_seconds: 5.93`, and a transcript of the first
  2.98 seconds with nothing to say the rest was missing;
* two tagged MP3 files joined end to end (`cat a.mp3 b.mp3`): the second file's tag is such
  a packet, so only the first recording was transcribed;
* a recording whose sample rate changes half-way: a `ValueError` from the library's FIFO,
  which is not a decoder error, so the caller got a 500.

So the upload is decoded once, here, into the samples every engine takes, and the length a
response reports is the length of those samples.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from app.core.errors import AudioDecodeError
from app.services.speech.audio import SAMPLE_RATE, AudioSamples, decode_audio
from app.services.speech.providers.faster_whisper import FasterWhisperEngine
from app.services.speech.stt import TranscribeOptions
from tests import audio_samples
from tests.speech_stubs import install_faster_whisper

TRANSCRIBE = "/api/v1/speech/transcribe"


def post(client, data: bytes):
    return client.post(TRANSCRIBE, files={"audio": ("clip", data, "application/octet-stream")})


def dominant_hz(samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples))

    return float(np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)[spectrum.argmax()])


def heard_seconds(stt_engine) -> float:
    (audio,) = stt_engine.heard

    return len(audio.samples) / audio.sample_rate


# -- through the route: what is reported is what was heard -------------------------------------


def test_a_damaged_packet_costs_that_packet_not_the_rest_of_the_recording(
    speech_client, stt_engine
):
    response = post(speech_client, audio_samples.with_a_damaged_middle(audio_samples.mp3(6.0)))

    assert response.status_code == 200, response.text
    # Six seconds less the packets that were destroyed - not the three seconds before them.
    assert heard_seconds(stt_engine) > 5.5
    assert response.json()["duration_seconds"] == pytest.approx(heard_seconds(stt_engine), abs=1e-3)


def test_two_recordings_joined_end_to_end_are_heard_to_the_end(speech_client, stt_engine):
    """`cat a.mp3 b.mp3`: the second file's ID3 tag sits in the middle of the stream."""
    response = post(speech_client, audio_samples.mp3(2.0) + audio_samples.mp3(2.0))

    assert response.status_code == 200, response.text
    assert heard_seconds(stt_engine) == pytest.approx(4.0, abs=0.15)
    assert response.json()["duration_seconds"] == pytest.approx(heard_seconds(stt_engine), abs=1e-3)


def test_a_sample_rate_that_changes_half_way_is_one_recording_not_a_500(speech_client, stt_engine):
    joined = audio_samples.mp3_without_tags(2.0, 44100) + audio_samples.mp3_without_tags(2.0, 22050)

    response = post(speech_client, joined)

    assert response.status_code == 200, response.text
    assert heard_seconds(stt_engine) == pytest.approx(4.0, abs=0.15)
    assert response.json()["duration_seconds"] == pytest.approx(heard_seconds(stt_engine), abs=1e-3)
    # Each half was resampled from its own rate: the tone is still the tone in both. Read at
    # the wrong rate, the second half would be an octave away.
    (audio,) = stt_engine.heard
    half = len(audio.samples) // 2
    assert dominant_hz(audio.samples[:half]) == pytest.approx(440.0, abs=5.0)
    assert dominant_hz(audio.samples[half:]) == pytest.approx(440.0, abs=5.0)


# -- the samples themselves -------------------------------------------------------------------


@pytest.mark.parametrize(
    "maker",
    [
        audio_samples.wav,
        audio_samples.mp3,
        audio_samples.m4a,
        audio_samples.ogg_opus,
        audio_samples.flac,
        audio_samples.webm_opus,
        audio_samples.recorder_webm,
    ],
)
def test_every_container_becomes_the_same_kind_of_samples(tmp_path, maker):
    """Mono float32 at one rate, whatever was uploaded: an engine never sees a codec."""
    path = tmp_path / "clip"
    path.write_bytes(maker())

    decoded = decode_audio(path, max_seconds=10)

    samples = decoded.audio.samples
    assert decoded.audio.sample_rate == SAMPLE_RATE
    assert samples.dtype == np.float32 and samples.ndim == 1
    assert float(np.abs(samples).max()) <= 1.0
    assert dominant_hz(samples) == pytest.approx(440.0, abs=5.0)
    # The length that is reported is the length of what the engine gets - to the sample.
    assert decoded.info.duration_seconds == round(len(samples) / SAMPLE_RATE, 3)
    assert decoded.info.duration_seconds == pytest.approx(2.0, abs=0.05)


def test_a_file_with_nothing_an_engine_could_hear_is_refused(tmp_path):
    """A header and no sound after it: measured as the samples are, there is nothing there."""
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        0,
    )
    path = tmp_path / "clip"
    path.write_bytes(header)

    with pytest.raises(AudioDecodeError, match="no decodable audio"):
        decode_audio(path, max_seconds=10)


# -- the real provider is handed samples, and decodes nothing ----------------------------------


def test_faster_whisper_is_given_the_samples_not_a_file_to_decode_again(monkeypatch, settings):
    whisper = install_faster_whisper(monkeypatch)
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)

    FasterWhisperEngine(settings).transcribe(
        AudioSamples(samples=samples, sample_rate=SAMPLE_RATE), TranscribeOptions(language=None)
    )

    assert whisper.transcribed[0]["audio"] is samples


def test_faster_whisper_refuses_samples_at_a_rate_it_would_misread(monkeypatch, settings):
    """The model takes 16 kHz and has no way to be told otherwise: anything else would be
    transcribed at the wrong speed, silently. A bug in the caller, so it is loud."""
    install_faster_whisper(monkeypatch)
    audio = AudioSamples(samples=np.zeros(8000, dtype=np.float32), sample_rate=8000)

    with pytest.raises(ValueError, match="16000"):
        FasterWhisperEngine(settings).transcribe(audio, TranscribeOptions(language=None))
