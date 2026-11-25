"""`SpeechToTextEngine` backed by faster-whisper (CTranslate2).

`faster_whisper` is imported on first use - the first transcription, or warm-up
when it is turned on - so the application, its OpenAPI schema and the test
suite run without it installed, and a Face runtime never loads it.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings
from app.core.errors import LanguageNotSupportedError, SpeechEngineUnavailableError
from app.services.speech import model_manifest
from app.services.speech.audio import AudioSamples
from app.services.speech.stt import TranscribeOptions, Transcript, TranscriptSegment

logger = logging.getLogger(__name__)

#: The only rate Whisper's feature extractor reads. An array handed to the library is
#: taken to be at this rate - there is no parameter to say otherwise.
WHISPER_SAMPLE_RATE = 16_000


#: Files without which the library cannot load a model offline. `tokenizer.json` is here
#: because its absence is not an error to the library: it fetches a tokenizer from the hub
#: instead - a network call, made by a request.
REQUIRED_FILES = ("model.bin", "tokenizer.json")
#: The vocabulary comes as either, depending on what converted the model.
VOCABULARY_FILES = ("vocabulary.json", "vocabulary.txt")

#: What a caller is told for each reason. The reason is the contract (`details.reason`);
#: the path, the library and the file that was wrong are in the log.
MESSAGES = {
    "model_not_provisioned": "The speech-to-text model is not provisioned on this server.",
    "model_not_verified": "The speech-to-text model on this server could not be verified.",
}


@dataclass(frozen=True)
class Problem:
    """Why the model cannot be served: a reason code for callers, the detail for the log."""

    reason: str
    detail: str


#: Model directories whose contents were hashed against their manifest in this process,
#: as (directory, manifest fingerprint). Hashing half a gigabyte takes seconds, so it is
#: done once - by the boot check - and a load that finds its directory here compares sizes
#: only. A directory that failed is not remembered: it is read again when it is next tried.
_VERIFIED: set[tuple[str, str]] = set()
_VERIFIED_LOCK = threading.Lock()


class FasterWhisperEngine:
    name = "faster_whisper"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        self._lock = threading.Lock()
        #: When the last load failed, and how. See `_refuse_if_it_just_failed`.
        self._failure: tuple[float, SpeechEngineUnavailableError] | None = None

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        # Double-checked, as `InsightFaceEngine.load`: requests pass the
        # semaphore one after another, but warm-up and the first request can
        # still race, and loading twice is hundreds of megabytes twice.
        if self._model is not None:
            return
        self._refuse_if_it_just_failed()
        with self._lock:
            if self._model is not None:
                return
            self._refuse_if_it_just_failed()
            try:
                self._load()
            except SpeechEngineUnavailableError as exc:
                self._failure = (time.monotonic(), exc)
                raise

    def problem(self) -> str | None:
        if self._model is not None:
            return None

        # What only a load can find out - a model the library refuses, a compute type
        # that passes the check and fails in use - once a request has found it out.
        if (failure := self._failure) is not None:
            failed_at, error = failure
            if time.monotonic() - failed_at < self._settings.stt_load_retry_seconds:
                return str(error.details.get("reason", "engine_failed_to_load"))

        status = provisioning_status(self._settings)

        return None if status is None else status.reason

    def _refuse_if_it_just_failed(self) -> None:
        """Answer with the last failure instead of loading again, for a short while.

        A request loads the model while it holds the STT slot, and a load is the
        most expensive thing this runtime does. A model that cannot load - a
        truncated copy, a compute type the host lacks - used to be loaded again by
        every request that arrived: a broken deployment under traffic spent its
        one slot reading the same broken file. The failure is remembered for
        FSA_STT_LOAD_RETRY_SECONDS and answered at once until then; after that the
        next request tries again, so fixing the model still fixes a running
        service without a restart.
        """
        if self._failure is None:
            return

        failed_at, failure = self._failure
        if time.monotonic() - failed_at >= self._settings.stt_load_retry_seconds:
            self._failure = None
            return

        # A new error each time: the remembered one is not raised twice, so its
        # traceback does not grow and its details are nobody else's to change.
        raise SpeechEngineUnavailableError(failure.message, details=dict(failure.details))

    def _load(self) -> None:
        try:
            from faster_whisper import WhisperModel
            from faster_whisper.utils import download_model
        except ImportError as exc:
            logger.error(
                "faster-whisper is not installed (%s). Run `pip install -r requirements.txt`.",
                exc,
            )
            raise SpeechEngineUnavailableError(
                "The speech-to-text engine is not installed on this server.",
                details={"reason": "engine_not_installed"},
            ) from exc

        settings = self._settings
        found = _located_model(settings, download_model, verify_contents=True)
        if isinstance(found, Problem):
            # Before the library sees the directory: handed one without a tokenizer it
            # does not fail, it downloads one. The operator needs the detail; the caller
            # does not.
            logger.error(
                "Speech-to-text model '%s' cannot be used: %s. Provision it with "
                "scripts/provision_stt_model.py before starting the Speech runtime.",
                settings.stt_model,
                found.detail,
            )
            raise SpeechEngineUnavailableError(
                MESSAGES[found.reason], details={"reason": found.reason}
            )
        model_path = str(found)

        logger.info(
            "Loading faster-whisper model '%s' (device=%s, compute_type=%s)...",
            settings.stt_model,
            settings.stt_device,
            settings.stt_compute_type,
        )
        try:
            model = WhisperModel(
                model_path,
                device=settings.stt_device,
                compute_type=settings.stt_compute_type,
                cpu_threads=settings.stt_cpu_threads,
                # One CTranslate2 worker per allowed concurrent transcription.
                # With the library's default of 1, concurrent calls queue
                # inside the model and FSA_STT_MAX_CONCURRENT > 1 would add
                # waiting, not throughput. Threads in use are therefore
                # FSA_STT_MAX_CONCURRENT x FSA_STT_CPU_THREADS.
                num_workers=max(1, settings.stt_max_concurrent),
            )
        except Exception as exc:
            # Device, compute type, a corrupt model: the operator's to fix,
            # and the library's words are for the log, not the caller.
            logger.error(
                "Speech-to-text engine failed to load model '%s' (device=%s, compute_type=%s): %r",
                settings.stt_model,
                settings.stt_device,
                settings.stt_compute_type,
                exc,
            )
            raise SpeechEngineUnavailableError(
                "The speech-to-text engine could not be started.",
                details={"reason": "engine_failed_to_load"},
            ) from exc

        self._model = model
        logger.info("Speech-to-text engine ready.")

    def transcribe(self, audio: AudioSamples, options: TranscribeOptions) -> Transcript:
        if audio.sample_rate != WHISPER_SAMPLE_RATE:
            # Not a refusal of the caller's file: the service resamples every upload to
            # this rate. Anything else here is a bug in what called us, and transcribing
            # it anyway would be speech at the wrong speed with a 200 on it.
            raise ValueError(
                f"faster-whisper takes {WHISPER_SAMPLE_RATE} Hz samples, got {audio.sample_rate}"
            )

        self.load()
        model = self._model
        assert model is not None

        if options.language is not None and options.language not in model.supported_languages:
            raise LanguageNotSupportedError(
                f"Language '{options.language}' is not supported by the speech engine.",
                details={"language": options.language},
            )

        # The samples, not a file: the library decodes nothing, so it cannot read the
        # recording differently from the validator that measured it. The segments are a
        # generator - the inference happens while it is consumed.
        segments, info = model.transcribe(
            audio.samples,
            language=options.language,
            beam_size=self._settings.stt_beam_size,
            vad_filter=self._settings.stt_vad_filter,
        )
        collected = [
            TranscriptSegment(
                start=round(segment.start, 3),
                end=round(segment.end, 3),
                text=segment.text.strip(),
            )
            for segment in segments
        ]

        return Transcript(
            text=" ".join(segment.text for segment in collected if segment.text),
            language=info.language,
            # Reported as 1.0 when the language was given, which is a statement
            # about the request rather than a measurement: say nothing instead.
            language_probability=(
                None if options.language else round(float(info.language_probability), 4)
            ),
            segments=tuple(collected),
        )


def _model_path(settings: Settings, download_model) -> str:  # noqa: ANN001
    """The directory holding the model's files, found on disk by name - never fetched.

    Resolved here rather than handed to `WhisperModel` as a name, because
    `WhisperModel` first tries the name as a path relative to the working
    directory: `FSA_STT_MODEL=small` with a directory called `small` wherever
    the service was started loads that directory instead. Only an absolute
    path is taken as a local model; anything else is a model name.

    `local_files_only` is not a parameter. This used to ask for a download when
    a request loaded the model and rely on HF_HUB_OFFLINE=1 to refuse it - which
    holds in the one systemd unit that sets it, and nowhere else: under any other
    launcher the first transcription fetched the model (measured: 80 seconds for
    `small`, holding the only STT slot). The library's name for the function is
    all that is left of downloading; `scripts/provision_stt_model.py` is the one
    place that passes it anything else.
    """
    if Path(settings.stt_model).is_absolute():
        return settings.stt_model

    return download_model(
        settings.stt_model,
        local_files_only=True,
        cache_dir=settings.stt_model_root,
        # The snapshot that was pinned, when one is: without it the lookup follows the
        # cache's `main`, which is whatever was provisioned last.
        revision=settings.stt_model_revision,
    )


def _located_model(
    settings: Settings,
    download_model,  # noqa: ANN001 - the library's function, imported lazily by the caller
    *,
    verify_contents: bool,
) -> Path | Problem:
    """The model directory, if it is one this service may load - else why not.

    On disk; holding the files a load needs; and matching the manifest written when it
    was provisioned. Names and sizes are compared every time. Contents are read only
    with `verify_contents`, and then only for a directory this process has not already
    verified: the boot check pays for it, the first transcription does not.
    """
    try:
        directory = Path(_model_path(settings, download_model))
    except Exception as exc:
        # A filesystem lookup that fails in milliseconds - never a download, and never
        # a network timeout.
        return Problem(
            "model_not_provisioned",
            f"model '{settings.stt_model}' is not in "
            f"{settings.stt_model_root or 'the HuggingFace cache'} ({type(exc).__name__})",
        )

    if problem := _files_problem(directory):
        return Problem("model_not_provisioned", problem)

    manifest = model_manifest.read(directory)
    if isinstance(manifest, str):
        return Problem(
            "model_not_verified",
            f"model directory {directory} has no usable {model_manifest.MANIFEST_FILE} "
            f"({manifest}): run scripts/provision_stt_model.py, with --write-manifest for a "
            "model that is already on disk and trusted",
        )

    pinned = settings.stt_model_revision
    if pinned and manifest.revision != pinned:
        return Problem(
            "model_not_verified",
            f"model directory {directory} was provisioned at revision "
            f"{manifest.revision or 'unknown'}, but FSA_STT_MODEL_REVISION={pinned}",
        )

    if problem := model_manifest.size_problem(directory, manifest):
        return Problem("model_not_verified", f"model directory {directory}: {problem}")

    if verify_contents:
        key = (str(directory), manifest.fingerprint)
        with _VERIFIED_LOCK:
            verified = key in _VERIFIED
        if not verified:
            if problem := model_manifest.content_problem(directory, manifest):
                return Problem("model_not_verified", f"model directory {directory}: {problem}")
            with _VERIFIED_LOCK:
                _VERIFIED.add(key)

    return directory


def provisioning_status(settings: Settings, *, verify_contents: bool = False) -> Problem | None:
    """Why the configured model could not be loaded right now, as configured, or None.

    Whether the library is there, whether the device and compute type exist here, and
    whether the model on disk is the one that was provisioned - never a download and
    never a model load. Without `verify_contents` it costs a few `stat` calls: that is
    what a readiness probe asks. With it, every file is read once per process: that is
    what boot asks, and it turns a damaged model into a line in the boot log instead of
    a transcript nobody can explain.
    """
    try:
        import ctranslate2
        from faster_whisper.utils import download_model
    except ImportError as exc:
        return Problem("engine_not_installed", f"faster-whisper is not installed ({exc})")

    if problem := _compute_problem(settings, ctranslate2):
        return Problem("device_unavailable", problem)

    found = _located_model(settings, download_model, verify_contents=verify_contents)

    return found if isinstance(found, Problem) else None


def provisioning_problem(settings: Settings, *, verify_contents: bool = False) -> str | None:
    """`provisioning_status`, as the sentence for the boot log."""
    status = provisioning_status(settings, verify_contents=verify_contents)

    return None if status is None else status.detail


def _files_problem(directory: Path) -> str | None:
    """Why this directory is not a model the library can load offline, or None.

    Names and sizes only - cheap enough for every load and every readiness probe.
    An empty file counts as absent: it is what an interrupted copy leaves behind.
    """
    for name in REQUIRED_FILES:
        if not _has(directory / name):
            return f"model directory {directory} has no {name}"

    if not any(_has(directory / name) for name in VOCABULARY_FILES):
        return f"model directory {directory} has no {' or '.join(VOCABULARY_FILES)}"

    return None


def _has(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _compute_problem(settings: Settings, ctranslate2) -> str | None:  # noqa: ANN001 - lazy module
    device = settings.stt_device
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    if device == "cuda" and ctranslate2.get_cuda_device_count() == 0:
        return "FSA_STT_DEVICE=cuda, but no CUDA device is visible to this process"

    try:
        supported = ctranslate2.get_supported_compute_types(device)
    except Exception as exc:
        return f"FSA_STT_DEVICE={settings.stt_device} cannot be used here ({exc})"

    compute = settings.stt_compute_type
    if compute not in ("default", "auto") and compute not in supported:
        return (
            f"FSA_STT_COMPUTE_TYPE={compute} is not supported on {device} "
            f"(supported: {', '.join(sorted(supported))})"
        )
    return None
