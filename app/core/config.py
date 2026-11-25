"""Application settings, loaded from environment / .env file."""

from __future__ import annotations

import json
import math
import os
import re
from enum import Enum
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class RuntimeRole(str, Enum):
    """Which workloads this process serves.

    One enum rather than a boolean per workload: two booleans have a state that
    means nothing (both off) and a state nobody meant (face on in the speech
    runtime), and neither says so. Three named values cover the only three
    deployments there are.
    """

    #: Face + Liveness only. The default, so an existing deployment that has
    #: never heard of this setting keeps doing exactly what it did.
    FACE = "face"
    #: Speech only. Face and Liveness are not mounted at all, so a request
    #: routed here by mistake is a 404 - not the face engine and OpenCV loading
    #: into the process that already holds PyAV (two FFmpeg builds, one
    #: address space).
    SPEECH = "speech"
    #: OCR only: one HTTP endpoint that reads PNG and PDF documents. Nothing of Face or
    #: Speech is mounted, and no model of theirs is loaded - the OCR engine is a separate
    #: native program (Tesseract) and PDFium is its own library.
    OCR = "ocr"
    #: Everything in one process. Development and tests only.
    ALL = "all"


#: The public contract for TTS `rate` and `volume`: a sign, one to three
#: digits, a percent sign. The value is spliced into an SSML attribute by the
#: Edge provider, so it is parsed into an integer here and only that integer
#: travels further - nothing a caller typed ever reaches a provider verbatim.
PROSODY_PATTERN = re.compile(r"[+-]\d{1,3}%")
#: Narrower than what providers accept, on purpose. The contract is what every
#: future provider has to honour, and "three times faster" is not a feature
#: anybody asked for.
PROSODY_RANGE = (-100, 100)

#: Every Speech and OCR setting starts with one of these - on purpose, see the sections of
#: `Settings`. It is also how a runtime recognises the values it does not read: a value whose
#: workload this role does not serve may be wrong without that stopping the boot.
WORKLOAD_FIELD_PREFIXES: dict[str, frozenset[RuntimeRole]] = {
    "stt_": frozenset({RuntimeRole.SPEECH, RuntimeRole.ALL}),
    "tts_": frozenset({RuntimeRole.SPEECH, RuntimeRole.ALL}),
    "ocr_": frozenset({RuntimeRole.OCR, RuntimeRole.ALL}),
}

#: What `FSA_OCR_PROFILE=low_resource` fills in: a server of 1 vCPU, 1 GB of RAM and no GPU, the
#: OCR service in a budget of 512 MiB. Starting limits, to be moved only with a measurement:
#: README, "Perfil low_resource". Only settings the operator did not give are filled.
OCR_LOW_RESOURCE: dict[str, object] = {
    "ocr_max_concurrent": 1,
    "ocr_max_queued": 2,
    "ocr_extract_max_concurrent": 1,
    "ocr_extract_max_queued": 2,
    "ocr_single_slot": True,
    "ocr_queue_timeout_seconds": 15.0,
    "ocr_processing_deadline_seconds": 120.0,
    "ocr_extract_deadline_seconds": 60.0,
    "ocr_engine_threads": 1,
    "ocr_semantic_threads": 1,
    "ocr_max_upload_bytes": 8 * 1024 * 1024,
    "ocr_max_pdf_pages": 20,
    "ocr_max_ocr_pages": 5,
    "ocr_max_image_pixels": 12_000_000,
    "ocr_max_rendered_page_pixels": 9_000_000,
    "ocr_max_cumulative_rendered_pixels": 30_000_000,
    "ocr_max_response_bytes": 2 * 1024 * 1024,
    "ocr_render_dpi": 200,
    "ocr_min_render_dpi": 150,
    "ocr_verify_max_scale": 1.5,
    "ocr_schema_max_fields": 100,
    "ocr_schema_max_depth": 5,
    "ocr_schema_max_bytes": 64 * 1024,
    "ocr_schema_max_array_items": 100,
    "ocr_semantic_enabled": False,
    "ocr_glyph_check": "suggest",
    "ocr_pdf_worker_memory_mb": 1024,
    "ocr_pdf_max_frame_mb": 32,
}

#: `stt_device` values faster-whisper understands.
STT_DEVICES = ("cpu", "cuda", "auto")
#: Every `stt_compute_type` CTranslate2 has a name for. Which of them *this host* can run is
#: a question for the boot check (`provisioning_problem`), which asks the library; this list
#: is what tells a typo from a type the hardware lacks, without importing anything.
STT_COMPUTE_TYPES = (
    "default",
    "auto",
    "int8",
    "int8_float32",
    "int8_float16",
    "int8_bfloat16",
    "int16",
    "float16",
    "bfloat16",
    "float32",
)
#: The languages Whisper transcribes - every size and every conversion of it shares this
#: list (`yue` from large-v3 on). A code outside it is shaped like a language and is one no
#: model here knows: as a default it made every request that named no language a 422.
# fmt: off
WHISPER_LANGUAGES = frozenset(
    {
        "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs",
        "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu",
        "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka",
        "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml",
        "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt",
        "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw",
        "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo",
        "zh", "yue",
    }
)
# fmt: on
#: What `/speech/voices` may say about a voice. Closed, so a client can switch on it.
VOICE_GENDERS = ("male", "female", "neutral")

# Always used with `fullmatch`: `$` also matches before a trailing newline, so
# `re.match("^...$")` accepts "+0%\n" - which then reaches `int()`, or a header.
_VOICE_ALIAS_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
LANGUAGE_CODE = re.compile(r"[a-z]{2,3}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
#: What a provider's name for a voice may be made of, whichever provider it is. The name
#: goes into the request the provider's library builds - for Edge, an SSML attribute it
#: does not escape - so a quote or an angle bracket in it is markup, not a name. It only
#: ever comes from configuration, and this is where configuration is read.
_PROVIDER_VOICE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.,()-]{0,127}")
#: The two forms the Edge library takes: `id-ID-ArdiNeural`, and the long form it turns that
#: into. Anything else it refuses when a request arrives, which the caller is then told was
#: the provider failing.
_EDGE_VOICE = re.compile(
    r"[a-z]{2,}-[A-Z]{2,}-[A-Za-z0-9-]*Neural"
    r"|Microsoft Server Speech Text to Speech Voice \([A-Za-z0-9-]+, ?[A-Za-z0-9-]+\)"
)


class SpeechConfigError(RuntimeError):
    """The Speech settings of a Speech runtime cannot be served. Raised at boot.

    Deliberately not a `ValueError`. pydantic wraps a `ValueError` from a model
    validator in a `ValidationError` whose message repeats the whole settings
    input, truncated in the middle - and which keys land at either end of that
    repr depends on field order and on pydantic's truncation width. That input
    holds `FSA_API_KEYS` and `FSA_CHALLENGE_SECRET`, and this message goes to
    the boot log. Any other exception type propagates untouched, carrying only
    the text below, which names env vars and never their neighbours' values.
    """


class OcrConfigError(RuntimeError):
    """The OCR settings of an OCR runtime cannot be served. Raised at boot.

    Not a `ValueError`, for the reason `SpeechConfigError` is not: pydantic would repeat the
    whole settings input - API keys included - in its own message.
    """


class FaceConfigError(RuntimeError):
    """The Face settings of a Face runtime cannot be served. Raised at boot.

    Not a `ValueError`, for the reason `SpeechConfigError` is not.
    """


#: What the OpenCV provider (YuNet + SFace) changes about the numbers that decide a verdict, for
#: every setting the operator did not give. The cosine scale of SFace is not the scale of the model
#: this service started with, so the thresholds are not carried over: they come from
#: `scripts/evaluate_face_lfw.py` (see README, "Kalibrasi"). Only defaults - an explicit value wins.
#:
#: `challenge_actions` is the four head-pose actions: YuNet gives five keypoints and no 68-point
#: landmarks, and `open_mouth`/`blink` are measured on those. A pool that asked for them could never
#: be satisfied (`landmarks_unavailable`), so it is refused at boot instead of failing every clip.
FACE_OPENCV_DEFAULTS: dict[str, object] = {
    #: YuNet's confidence cut-off - `min_det_score` is the setting the response reports back when no
    #: face is found, so it is the one that has to hold the number that was used. Not tuned: at this
    #: value the detector found a face in 13,232 of the 13,233 LFW pictures, and a stricter one was
    #: not tried.
    "min_det_score": 0.85,
    #: The next four are what the rule frozen in `scripts/evaluate_face_lfw.py` produced on its
    #: first run over LFW (311 identities with six or more pictures; the selection used the 145 of
    #: them that fall in `dev` and nothing else): the accept level A = 0.37 is the smallest score
    #: above which at most 0.1% of impostor trials reach, the genuine side was far enough above it
    #: that the band took its minimum of 0.02, and `match_threshold = A - band`. On the 166 held-out
    #: `test` identities that gave 0.032% false accepts (79 of 249,000 trials, 95% upper bound
    #: 0.038%) and 99.4% of genuine trials accepted. The floor is the level that would let 1% of
    #: impostor trials through (measured 0.47% on `test`), less the band: no caller may ask for
    #: more leniency than that. The frame threshold follows the match threshold, as it always did.
    #:
    #: What this is not: LFW is press photographs of public figures, not a workforce, and has no
    #: video - nothing calibrates the clip rule (`min_match_ratio`, top-K frames) or liveness. A
    #: development calibration, to be redone on the deployment's own captures before it is trusted.
    "match_threshold": 0.35,
    "frame_match_threshold": 0.35,
    "inconclusive_band": 0.02,
    "min_match_threshold": 0.285,
    "challenge_actions": ["turn_left", "turn_right", "look_up", "look_down"],
}

#: Actions measured on landmarks only the 68-point model provides.
LANDMARK_ACTIONS = frozenset({"open_mouth", "blink"})


def parse_prosody_percent(value: str) -> int | None:
    """`"+10%"` -> 10, or None when it is not a contract-conforming value.

    Syntax and range are both checked: the pattern alone accepts `+999%`.
    """
    if not PROSODY_PATTERN.fullmatch(value):
        return None

    number = int(value[:-1])
    low, high = PROSODY_RANGE

    return number if low <= number <= high else None


class VoiceAlias(BaseModel):
    """One voice a caller may ask for, by a name that belongs to this service.

    `provider_voice` is the only provider-specific thing in it and it never
    leaves the service: not in `/speech/voices`, not in a response header, not
    in an error. Changing providers is then a change to this list, and the
    callers - which only ever held `id` - do not notice.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    provider_voice: str
    label: str
    language: str
    gender: str


def _default_voice_aliases() -> list[VoiceAlias]:
    return [
        VoiceAlias(
            id="default",
            provider_voice="id-ID-ArdiNeural",
            label="Bahasa Indonesia - Default",
            language="id-ID",
            gender="male",
        ),
        VoiceAlias(
            id="id_male",
            provider_voice="id-ID-ArdiNeural",
            label="Bahasa Indonesia - Pria",
            language="id-ID",
            gender="male",
        ),
        VoiceAlias(
            id="id_female",
            provider_voice="id-ID-GadisNeural",
            label="Bahasa Indonesia - Wanita",
            language="id-ID",
            gender="female",
        ),
    ]


class AccessConfigError(RuntimeError):
    """`FSA_API_KEYS` cannot mean what was written. Raised at boot.

    Deliberately not a `ValueError`. pydantic wraps a `ValueError` from a validator in
    a `ValidationError` whose message repeats the input it was given - here the keys
    themselves - and that message goes to the boot log. Any other exception type
    propagates untouched, carrying only the text it was raised with, which names
    labels and never keys.
    """


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="FSA_",
        extra="ignore",
    )

    # --- App -----------------------------------------------------------------
    app_name: str = "Face Similarity API"
    app_version: str = "0.1.0"
    debug: bool = False
    api_prefix: str = "/api/v1"
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])
    log_level: str = "INFO"
    #: Which routers this process mounts. See `RuntimeRole`. An unknown value
    #: fails the boot rather than falling back to anything: a runtime that
    #: guessed its own role is worse than one that did not start.
    runtime_role: RuntimeRole = RuntimeRole.FACE

    # --- Access ---------------------------------------------------------------
    #: Shared keys, as `label:key` pairs — the label appears in log lines so a
    #: request can be attributed without the key itself ever being written down.
    #: A bare `key` is accepted and labelled `default`.
    #:
    #: Empty means the service refuses everything, unless `debug` is on. CORS is
    #: not a substitute: it is a rule browsers apply to themselves, and this
    #: service is called by servers.
    api_keys: Annotated[list[str], NoDecode] = Field(default_factory=list)
    #: Requests allowed per key per minute, counted in this process. Set to 0 to
    #: turn it off. See `app/api/throttle.py` for what a multi-worker
    #: deployment has to do instead.
    rate_limit_per_minute: int = 60

    # --- Face engine ---------------------------------------------------------
    #: The next three are read by the legacy provider (`face_provider=insightface`) and by
    #: nothing else; the default provider's files are `face_model_dir`. Present in a
    #: configuration that names no provider, they say it was written for the old engine
    #: (`face_readiness`).
    #:
    #: InsightFace model pack. `buffalo_l` = ArcFace R100 (best), `buffalo_s` = lighter.
    model_pack: str = "buffalo_l"
    #: Root dir for downloaded ONNX models (~/.insightface by default).
    model_root: str | None = None
    #: -1 = CPU, >= 0 = CUDA device id.
    ctx_id: int = -1
    #: Detector input size: the longest side a picture is shrunk to for YuNet, a square of
    #: this size for the legacy provider. Lower = faster, misses small faces.
    det_size: int = 640
    #: Minimum detector confidence for a face to be used at all.
    min_det_score: float = 0.55
    #: Faces smaller than this (in pixels, shortest bbox side) are ignored.
    min_face_pixels: int = 40
    #: Max concurrent inference calls (protects CPU / memory).
    max_concurrent_inferences: int = 2
    #: How long a request may wait for one of those slots before it is refused with
    #: a 503 `busy` (and a Retry-After). Without a bound, under a burst - everyone
    #: clocking in at 08:00 - requests queued until the caller's own timeout gave up
    #: on them, and were then run anyway, for nobody. Keep it well under that
    #: timeout (Laravel's is 45s), so a request is refused while its caller is still
    #: listening. 0 waits for as long as it takes.
    inference_queue_timeout_seconds: float = Field(default=20.0, ge=0, allow_inf_nan=False)
    #: Load the model at startup instead of on first request.
    warm_up_on_startup: bool = True
    #: Legacy provider only: load its 68-point landmark model, which `blink` and
    #: `open_mouth` are measured on (head turns and nods need only the five keypoints
    #: every detection has). The default provider has no such model and never reads this.
    enable_landmarks: bool = True
    #: Which engine detects and embeds faces. `opencv_sface` is OpenCV's YuNet + SFace (the default,
    #: and the only one with a pinned, verified model set); `insightface` is the engine this service
    #: shipped with, kept only to be chosen *explicitly* during a migration. There is no fallback
    #: from one to the other: embeddings of different models are not comparable.
    face_provider: Literal["opencv_sface", "insightface"] = "opencv_sface"
    #: Directory holding the YuNet and SFace files (see `scripts/provision_face_models.py`).
    face_model_dir: str | None = None
    #: The operator's acknowledgement that the weights' commercial terms are unverified; the engine
    #: refuses to load without it. The exact sentence is `face_models.LICENSE_ACK`.
    face_model_license_ack: str = ""
    #: Overlap above which YuNet merges two boxes into one face.
    yunet_nms_threshold: float = Field(default=0.3, gt=0.0, le=1.0, allow_inf_nan=False)
    #: Candidate boxes kept before suppression. OpenCV's default is 5000; a check wants one face.
    yunet_top_k: int = Field(default=50, ge=1, le=5000)
    #: Threads OpenCV may use (0 = its own default). The low resource profile of a 1 vCPU host is 1.
    face_engine_threads: int = Field(default=0, ge=0, le=64)
    #: No caller may ask for a similarity cut-off below this. The threshold travels with every
    #: request (one deployment, several workspaces); a figure tuned for another model, or a lenient
    #: one meant for a different camera, would otherwise lower the bar silently. Applied upward and
    #: reported back in `thresholds`, never refused. None = no floor.
    min_match_threshold: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)

    # --- Reference images ----------------------------------------------------
    min_reference_images: int = 5
    max_reference_images: int = 5
    max_image_bytes: int = 8 * 1024 * 1024
    #: Downscale reference photos whose longest side exceeds this before detection.
    image_max_side: int = 1600
    #: Refuse a photo whose header declares more pixels than this, before it is
    #: decoded. `image_max_side` shrinks a picture only *after* decoding it, and
    #: `max_image_bytes` counts the file, not the picture: a 240 KB PNG declared as
    #: 16000 x 16000 took ~590 MB to decode, and the format allows far more. 100
    #: megapixels is above any phone or camera photo anyone enrols with. 0 turns
    #: the check off.
    image_max_pixels: int = 100_000_000
    allowed_image_types: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["image/jpeg", "image/png", "image/webp", "image/bmp"]
    )
    #: Reference photos below this mutual cosine similarity are flagged as
    #: "probably not the same person" (warning only, does not block).
    reference_cohesion_threshold: float = 0.35

    # --- Video ---------------------------------------------------------------
    max_video_bytes: int = 64 * 1024 * 1024
    allowed_video_types: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "video/mp4",
            "video/webm",
            "video/quicktime",
            "video/x-matroska",
            "video/x-msvideo",
            "video/3gpp",
        ]
    )
    #: Number of frames actually fed to the face engine.
    max_sampled_frames: int = 24
    #: Hard cap on frames decoded from the container (protects against long clips).
    #:
    #: This and `max_video_seconds` bound the same clip and only agree at 30 fps -
    #: 60 s x 30 fps is the 1800 here. A 60 fps clip of 40 s passes the length check
    #: and is read only as far as this, so what is actually examined is the first
    #: `max_decoded_frames / fps` seconds. The sample is spread over that part, and a
    #: clip cut off this way says so in `warnings` instead of being scored as if it
    #: had been read to the end. Raise this to read more of faster clips, at a
    #: decode cost that grows with it.
    max_decoded_frames: int = 1800
    #: Reject clips longer than this (0 disables the check).
    max_video_seconds: float = 60.0
    #: Downscale frames whose longest side exceeds this before detection.
    frame_max_side: int = 1280
    #: Refuse a clip whose frames hold more pixels than this, from the size its
    #: container declares and before a frame is decoded. `frame_max_side` shrinks a
    #: frame only *after* decoding it and `max_video_bytes` counts the file: an 813 KB
    #: mp4 of five 8000 x 8000 frames took the sampler from 92 MB to 1047 MB. 10
    #: megapixels admits 4K (4096 x 2160) and refuses 8K; 0 turns the check off.
    frame_max_pixels: int = 10_000_000
    #: How long reading one clip's frames may take before the request is refused
    #: with a 504 `processing_timeout`. `max_decoded_frames` bounds the number of
    #: frames, not what each costs: the clip above decoded at 0.16 s a frame, so 1800
    #: of them would have held an inference slot for almost five minutes. Measured on
    #: the same machine, 1800 frames of 1280 x 720 take about 2 s. A liveness check
    #: then needs ~15 s of inference (60 frames at ~154 ms on top of ~5.6 s, see
    #: `liveness_max_sampled_frames`) and a caller gives up at 45 s, so a clip still
    #: being read after 20 s has spent the time its own answer needed. 0 = no limit.
    video_decode_budget_seconds: float = Field(default=20.0, ge=0, allow_inf_nan=False)
    #: Longest side of the scored frame returned to the caller, when asked for.
    #: Small on purpose: it travels inline, base64-encoded, in a JSON response.
    best_frame_max_side: int = 640
    #: JPEG quality of that frame.
    best_frame_quality: int = 85

    # --- Matching ------------------------------------------------------------
    #: Cosine similarity above which a single frame counts as "matched".
    frame_match_threshold: float = 0.38
    #: Cosine similarity the aggregated score must reach to return match=true.
    match_threshold: float = 0.38
    #: Fraction of face-bearing frames that must match.
    min_match_ratio: float = 0.6
    #: Aggregated score is the mean of the best `top_k_ratio` share of frames.
    top_k_ratio: float = 0.3
    top_k_min_frames: int = 3
    #: Scores within +/- this band of `match_threshold` are reported inconclusive.
    inconclusive_band: float = 0.03
    #: Minimum frames containing a face before a verdict is trustworthy.
    min_frames_with_face: int = 3

    # --- Single-image matching ------------------------------------------------
    #: A still has no frames to average over, so the robustness that `top_k_ratio`
    #: buys across a clip has to come from the reference set instead: the score is
    #: the mean of the best `image_top_k_references` of the accepted photos.
    #:
    #: Averaging over all five punishes an enrolment that holds one bad angle;
    #: taking the single best lets one lucky photograph carry a stranger. Three of
    #: five asks a majority to agree and lets the two worst references go.
    image_top_k_references: int = 3
    #: How many individual reference photos must clear `frame_match_threshold` on
    #: their own. The still-image analogue of `min_match_ratio`.
    #:
    #: Equal to `image_top_k_references` on purpose: the score is the mean of the
    #: best three, so requiring three to clear the bar individually means the
    #: same three photos both carry the mean and pass the gate. At two, a
    #: minority carried the majority - similarities of
    #: [0.62, 0.60, 0.05, 0.05, 0.05] score 0.42 against a 0.38 threshold with
    #: two matches, so two photographs of the wrong person in an enrolment set
    #: were enough to clock in as its owner.
    min_reference_matches: int = 3

    # --- Liveness challenge --------------------------------------------------
    #: HMAC key for challenge tokens. MUST be set in production, and must be the
    #: same across every worker/instance, otherwise tokens fail to verify.
    challenge_secret: str | None = None
    #: How long a challenge stays valid. Short is good: it is the window in which
    #: a recording could be replayed.
    challenge_ttl_seconds: int = 120
    #: How many actions a challenge asks for.
    challenge_action_count: int = 2
    #: Pool the actions are drawn from, in order of the catalogue in
    #: `app/services/challenge.py`.
    challenge_actions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "turn_left",
            "turn_right",
            "look_up",
            "look_down",
            "open_mouth",
        ]
    )
    #: Liveness needs a denser sample than similarity: a blink lasts ~0.2s.
    #:
    #: This is the single biggest cost in a verification, and it is close to the
    #: only one. Measured on CPU (buffalo_l, ctx_id=-1) with a real 720x480 clip
    #: and five reference photos:
    #:
    #:     60 frames -> 14.9s      36 frames -> 11.2s
    #:
    #: Clip *length* does not matter at all - a 5s clip and an 11s clip both
    #: sample this many frames and both took 14.9s - so a shorter recording buys
    #: nothing here. Neither does reference photo size: downscaling them from
    #: 1280px to 640px changed nothing measurable. It is ~154ms per frame on top
    #: of a fixed ~5.6s.
    #:
    #: The default stays at 60 because `blink` needs it: a blink is over in
    #: ~0.2s and a sparser sample walks straight past one. A deployment whose
    #: `challenge_actions` leave blink out - head turns and an open mouth are
    #: all held far longer - can safely lower this and get the seconds back.
    #: See FSA_LIVENESS_MAX_SAMPLED_FRAMES in .env.example.
    liveness_max_sampled_frames: int = 60
    liveness_min_frames_with_face: int = 8
    #: Deviation from the person's own neutral pose that counts as a head turn.
    liveness_yaw_delta: float = 0.30
    liveness_pitch_delta: float = 0.22
    #: Eye aspect ratio must fall to this share of its baseline to count as a blink.
    liveness_blink_ratio: float = 0.7
    #: Mouth aspect ratio must rise this much above baseline to count as open.
    liveness_mouth_delta: float = 0.12
    #: In `/face/verify`, measure the challenge only on frames whose face matched the
    #: reference photos - the same per-frame test `match_ratio` counts.
    #:
    #: A frame's face used to be measured whether or not it matched anybody, while the
    #: verdict asks only that `min_match_ratio` of the frames match. So a photograph of
    #: the victim held still for two thirds of a clip carried the match and the
    #: attacker's own face, shown for the rest, carried the challenge: `passed: true`
    #: with no warning. With this on, frames of a face that is not the person being
    #: verified say nothing about whether that person moved.
    #:
    #: The trade-off, and why it is a setting: nothing here was measured on real video.
    #: A head turned far enough can score below `frame_match_threshold` on some cameras,
    #: and then the very frames that show the action are the ones left out and a genuine
    #: person fails the challenge (the response says how many frames were left out).
    #: Turn it off only for such a deployment, knowing what that reopens.
    liveness_require_matching_frames: bool = True

    # --- Speech: speech-to-text ------------------------------------------------
    #
    # Namespaced STT_/TTS_ on purpose, unlike the Face settings above: nothing
    # here may ever be read as widening what a Face setting means.
    # `FSA_MAX_CONCURRENT_INFERENCES` stays Face's alone.

    #: Off by default: upgrading a deployment must not start a new workload.
    #: Only consulted when `runtime_role` mounts Speech at all.
    stt_enabled: bool = False
    stt_provider: Literal["faster_whisper"] = "faster_whisper"
    #: A benchmark baseline, not a production decision. The production value is
    #: the smallest model whose Indonesian transcripts are good enough, chosen
    #: from peak RSS, latency and real-time factor measured on the target host.
    stt_model: str = "small"
    #: Where model weights are cached (HuggingFace cache when unset). Set it in
    #: systemd, or `PrivateTmp`/a home-less service user loses the download.
    stt_model_root: str | None = None
    #: The revision of `stt_model` this deployment runs: a full commit hash of the
    #: model's repository, as `scripts/provision_stt_model.py` prints it. Unset, the
    #: script fetches the publisher's latest and the service loads whatever was
    #: provisioned last; set, both use this snapshot and a model directory provisioned at
    #: another revision is refused. A branch or a tag is not accepted: it can move.
    stt_model_revision: str | None = None
    stt_device: str = "cpu"
    #: int8 is the smallest footprint on CPU.
    stt_compute_type: str = "int8"
    #: 0 = the library default. Multiplies with `stt_max_concurrent`:
    #: `stt_max_concurrent * max(1, stt_cpu_threads)` must fit the cores the
    #: Speech runtime is given.
    stt_cpu_threads: int = 0
    #: 1 = greedy: fastest and smallest. Not exposed to callers.
    stt_beam_size: int = 1
    #: Skip silence before inference. Not exposed to callers.
    stt_vad_filter: bool = True
    #: Empty = detect. Whisper regularly hears Indonesian as Malay, so a
    #: deployment that knows its language should say so.
    stt_default_language: str | None = None
    #: Empty = any language. When set, a requested language outside it is
    #: refused before any work, and a detected one after.
    stt_allowed_languages: Annotated[list[str], NoDecode] = Field(default_factory=list)
    #: Off: upgrading must not add memory at boot. The model loads on the first
    #: transcription instead.
    stt_warm_up_on_startup: bool = False
    #: How long a failed model load is remembered. A request loads the model while it
    #: holds the STT slot, so a model that cannot load is not loaded again by every
    #: request: until this has passed they are answered 503 at once. Also how long a
    #: fixed model takes to be noticed by a running service. 0 tries again every time.
    stt_load_retry_seconds: float = 30.0
    #: Its own semaphore, never Face's. CPU-bound, so 1 until measured.
    stt_max_concurrent: int = 1
    #: How long a request may wait for that slot before it is refused with a 503
    #: `busy`. One slot and a long clip make a queue: it has to give up before the
    #: gateway does (nginx 120s, Laravel 130s). 0 waits for as long as it takes.
    stt_queue_timeout_seconds: float = 60.0
    #: The largest upload this process will *write to disk and decode*. Not the
    #: first line of defence: the framework has already parsed - and spooled - the
    #: whole multipart body before any dependency, this service's API-key check
    #: included, runs, so what actually bounds an unauthenticated upload is the
    #: reverse proxy's `client_max_body_size` (deploy/nginx/fsa.conf).
    stt_max_audio_bytes: int = 25 * 1024 * 1024
    #: Second, different bound. Bytes do not bound CPU - 25 MB of Opus is hours
    #: of speech - so length is measured by decoding and the decode stops the
    #: moment it passes this. It is also what keeps a synchronous request under
    #: the gateway timeout: when a clip this long does not finish in time on
    #: the target host, lower this, do not raise the timeout.
    stt_max_audio_seconds: float = 300.0
    #: Declared Content-Type, checked only when the caller sends one. Not a
    #: security boundary: the decoder is.
    stt_allowed_audio_types: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "audio/wav",
            "audio/x-wav",
            "audio/wave",
            "audio/mpeg",
            "audio/mp3",
            "audio/mp4",
            "audio/m4a",
            "audio/x-m4a",
            "audio/aac",
            "audio/ogg",
            "audio/opus",
            "audio/webm",
            "audio/flac",
            "audio/x-flac",
            "audio/3gpp",
            # What HTTP clients declare by file extension - Guzzle, under
            # Laravel's `attach()`, sends `.webm` as video/webm and `.aac` as
            # audio/x-aac - and what they declare when they do not know. None of
            # these is refused by a check that is not an authority anyway.
            "audio/x-aac",
            "video/webm",
            "video/mp4",
            "video/3gpp",
            "application/octet-stream",
        ]
    )

    # --- Speech: text-to-speech -------------------------------------------------
    tts_enabled: bool = False
    tts_provider: Literal["edge"] = "edge"
    #: The alias used when a request names none. Must be one of the ids below.
    tts_default_voice: str = "default"
    #: The voices callers may ask for, as a JSON list of
    #: `{"id", "provider_voice", "label", "language", "gender"}`.
    #:
    #: JSON rather than `alias:voice` CSV because each entry carries five
    #: fields, one of them free text; a delimiter-based format would break on
    #: the first label with a comma in it. This list is also the whole of
    #: `/speech/voices` - there is no network discovery, so what callers see is
    #: exactly what was approved here.
    #:
    #: `NoDecode` for the reason the list settings above have it: pydantic-settings
    #: would otherwise decode the JSON inside the source, so a malformed value
    #: would be a `SettingsError` before any validator - the Face runtime's
    #: included - could say it does not matter.
    tts_voice_aliases: Annotated[list[VoiceAlias], NoDecode] = Field(
        default_factory=_default_voice_aliases
    )
    tts_default_rate: str = "+0%"
    tts_default_volume: str = "+0%"
    #: ~3 minutes of speech. Bounds the request without guessing a bitrate.
    tts_max_text_chars: int = 3000
    #: A remote provider's output is not bounded by anything we accepted, so it
    #: is bounded here. Past this the response is an error, never a truncated
    #: MP3.
    tts_max_output_bytes: int = 10 * 1024 * 1024
    #: Wall clock for one synthesis, provider round trip included.
    tts_timeout_seconds: float = 30.0
    #: Network-bound, not CPU-bound, hence higher than STT.
    tts_max_concurrent: int = 4
    #: How long a request may wait for one of those slots before it is refused with a
    #: 503 `busy`. Separate from `tts_timeout_seconds`, which bounds the provider
    #: once a slot is held. 0 waits for as long as it takes.
    tts_queue_timeout_seconds: float = 20.0

    # --- OCR ---------------------------------------------------------------------
    #
    # Namespaced `ocr_` like Speech's `stt_`/`tts_`: nothing here widens what a Face or
    # Speech setting means, and none of it is read - or validated - by a runtime that does
    # not serve OCR.

    #: Off by default: upgrading a deployment must not start a new workload.
    ocr_enabled: bool = False
    ocr_engine: Literal["tesseract"] = "tesseract"
    #: The Tesseract executable: a name looked up on PATH, or an absolute path. It is run as
    #: a child process with an argument list - never through a shell.
    ocr_tesseract_binary: str = "tesseract"
    #: Where `<lang>.traineddata` lives. Provisioned with `scripts/provision_ocr_languages.py`;
    #: never downloaded by a request. Empty = the engine's own default directory.
    ocr_tessdata_dir: str | None = None
    #: ISO 639-2 codes as Tesseract names them: `ind` is Indonesian, `eng` English.
    ocr_default_languages: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["ind", "eng"]
    )
    #: What a request may ask for. A language outside it is refused before any work.
    ocr_allowed_languages: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["ind", "eng"]
    )
    #: Bytes of the upload, enforced while it is copied to disk and before any of it is decoded.
    ocr_max_upload_bytes: int = 20 * 1024 * 1024
    #: Pages one request may process. A longer PDF is read in ranges (`page_from`/`page_to`).
    ocr_max_pdf_pages: int = 30
    #: Pixels a PNG may declare in its header. Checked before decoding: a 240 KB PNG can
    #: declare gigapixels. 40 MP is above a 600 dpi A4 scan.
    ocr_max_image_pixels: int = 40_000_000
    #: Pixels one rendered PDF page may need at `ocr_render_dpi`. Over it the request is
    #: refused - the page is never silently rendered at a lower, worse resolution.
    ocr_max_rendered_page_pixels: int = 20_000_000
    #: Pixels all the pages of one request may render, together.
    ocr_max_cumulative_rendered_pixels: int = 200_000_000
    ocr_render_dpi: int = 300
    #: Bytes of the JSON answer. Word-level detail of a long document can be large.
    ocr_max_response_bytes: int = 8 * 1024 * 1024
    #: OCR's own capacity - a semaphore of its own, never Face's or Speech's.
    ocr_max_concurrent: int = 2
    #: Requests allowed to wait for a slot. One more is refused at once with 503 `busy`.
    ocr_max_queued: int = 4
    ocr_queue_timeout_seconds: float = 15.0
    #: From the moment a request holds a slot to the moment its answer is ready. Queue wait
    #: is bounded by the setting above and is not part of this.
    ocr_processing_deadline_seconds: float = 90.0
    #: OpenMP threads one Tesseract process may use. Total CPU for OCR is roughly
    #: `ocr_max_concurrent * ocr_engine_threads`, plus PDFium and OpenCV in this process.
    ocr_engine_threads: int = 1
    #: Directory for the one private working directory each request gets. Empty = system temp.
    ocr_temp_dir: str | None = None
    #: A PDF page whose text layer has fewer visible characters than this is read as a picture.
    ocr_native_min_chars: int = 20
    #: Turn pages upright when the engine is confident about their orientation.
    ocr_auto_rotate: bool = True

    # --- OCR: field extraction against a schema the caller sends ---------------------
    #
    # The schema is client input and untrusted: each bound below is on something a caller
    # chooses. `ocr_semantic_*` is the optional local embedding model that helps match a
    # requested field to a label in the document; it only ranks - every value returned is
    # text taken from the document - and without it extraction still runs on the lexicon.
    ocr_schema_max_bytes: int = 32 * 1024
    ocr_schema_max_fields: int = 200
    ocr_schema_max_depth: int = 4
    #: Rows read for one array field, and how many a derivation may name.
    ocr_schema_max_array_items: int = 200
    ocr_schema_max_derive_dependencies: int = 8
    ocr_schema_max_name_length: int = 64
    ocr_schema_max_description_length: int = 500
    ocr_schema_max_aliases: int = 10
    #: Characters of document text the matcher will read. More is refused (413), never cut.
    ocr_extract_max_chars: int = 200_000
    ocr_extract_max_output_bytes: int = 2 * 1024 * 1024
    #: Matching a document against a schema has a slot of its own, apart from reading the
    #: document: it is CPU work (and the embedding model's), and it must not take the slots
    #: Face, Speech or raw OCR were waiting for.
    ocr_extract_max_concurrent: int = 1
    ocr_extract_max_queued: int = 4
    ocr_extract_deadline_seconds: float = 30.0
    ocr_semantic_enabled: bool = False
    #: Directory holding `model_quantized.onnx` and `tokenizer.json`, provisioned with
    #: `scripts/provision_semantic_model.py`. Never downloaded by a request.
    ocr_semantic_model_dir: str | None = None
    #: Words and phrases embedded per request, so a long document cannot make this unbounded.
    ocr_semantic_max_texts: int = 4000
    ocr_semantic_threads: int = 1
    #: Let the model accept a label on its own when no word of it matches the field. Off: the
    #: model only helps a label that already shares words with the field. See `matcher.py`.
    ocr_semantic_accept_alone: bool = False
    # --- OCR: the PDF reader in a process of its own ---------------------------------------------
    #
    # PDFium parses files strangers send. `process` runs it as a child with its own limits and
    # kills it at the deadline or when the client leaves, so a crash or a hang there is that
    # document's and no one else's. `off` is for development and tests only.
    ocr_pdf_isolation: Literal["process", "off"] = "process"
    ocr_pdf_worker_memory_mb: int = 2048
    #: 0 means the processing deadline plus 30 seconds.
    ocr_pdf_worker_cpu_seconds: int = 0
    ocr_pdf_max_frame_mb: int = 128
    #: Replaces the worker program; for tests. The arguments `--cpu-seconds N --memory-mb M`
    #: are appended to it.
    ocr_pdf_worker_command: list[str] | None = None
    #: Read a critical value again, once per language model (or at two scales), before it is
    #: trusted - and hold it back when the readings disagree.
    ocr_verify_retry: bool = True
    #: Re-reads one request may cause; the ones that do not fit leave the first reading to decide.
    ocr_verify_max_rereads: int = 12
    #: A critical value whose weakest word is below this confidence is read again.
    ocr_verify_confidence: float = 0.85
    #: `critical`: only values that were held back or are not read with high confidence. `all`:
    #: every value read from a picture, which also catches a wrong letter read with full
    #: confidence - at the price of two more reads per field, so raise ocr_verify_max_rereads.
    ocr_verify_scope: Literal["critical", "all"] = "critical"
    #: Look at the shapes of an identifier's look-alike characters (O/0, 1/I) against the zeros,
    #: ones and letters the same page prints plainly. `suggest` (the default) holds a value the
    #: picture contradicts for review, with the correction offered in its candidates, and never
    #: rewrites it; `correct` replaces the character - the correction must still satisfy the
    #: caller's schema; `off` leaves the engine's reading alone.
    #: Measured on drawn text only (`scripts/verify_glyphs.py`), never on real scans - see README.
    ocr_glyph_check: Literal["off", "suggest", "correct"] = "suggest"
    # --- OCR: sizing for the host -----------------------------------------------------------------
    #
    # `low_resource` is a server of one vCPU and 1 GB: see `OCR_LOW_RESOURCE`. It fills in the
    # defaults of the settings it lists - never one the operator set - and refuses a few
    # configurations that cannot work on such a host. `default` changes nothing.
    ocr_profile: Literal["default", "low_resource"] = "default"
    #: Raw OCR and field extraction share ONE admission slot, held for the whole request including
    #: the second look at critical values. Without it they have a slot each, so two documents can
    #: be read at once - which a small host cannot afford.
    ocr_single_slot: bool = False
    #: Pages of one request that need the OCR engine (a text layer needs none). The default is
    #: the page limit itself, so it only bites where it is set lower.
    ocr_max_ocr_pages: int = 30
    #: A page whose render at `ocr_render_dpi` would exceed the pixel limit is rendered at a lower
    #: resolution, down to this, and says so in its warnings; below it the request is refused. Not
    #: set (the default): the render DPI itself, so there is no reduction - as before - however
    #: low an existing deployment has set the DPI.
    ocr_min_render_dpi: int | None = None
    #: A critical value is read again from an enlargement of its place; the enlargement is capped
    #: so that `ocr_render_dpi * scale` does not exceed the DPI the verification is allowed.
    ocr_verify_max_scale: float = 3.0

    @property
    def ocr_effective_min_render_dpi(self) -> int:
        """The lowest resolution a page may be rendered at: what was set, else the render DPI."""
        if self.ocr_min_render_dpi is not None:
            return self.ocr_min_render_dpi

        return self.ocr_render_dpi

    @property
    def serves_face(self) -> bool:
        return self.runtime_role in (RuntimeRole.FACE, RuntimeRole.ALL)

    @property
    def serves_speech(self) -> bool:
        return self.runtime_role in (RuntimeRole.SPEECH, RuntimeRole.ALL)

    @property
    def serves_ocr(self) -> bool:
        return self.runtime_role in (RuntimeRole.OCR, RuntimeRole.ALL)

    @property
    def voice_alias_map(self) -> dict[str, VoiceAlias]:
        return {alias.id: alias for alias in self.tts_voice_aliases}

    @model_validator(mode="before")
    @classmethod
    def _apply_ocr_profile(cls, data: object) -> object:
        """Fill in the profile's defaults for every OCR setting the operator did not give.

        `data` holds exactly what the sources produced - init arguments, environment, env file -
        and no defaults, so a key that is missing here is a key nobody set.
        """
        if isinstance(data, dict) and data.get("ocr_profile") == "low_resource":
            for name, value in OCR_LOW_RESOURCE.items():
                data.setdefault(name, value)

        return data

    @model_validator(mode="before")
    @classmethod
    def _apply_face_provider(cls, data: object) -> object:
        """Under the OpenCV provider, the numbers that decide a verdict are its own.

        Applied to a provider that is *absent* from the input too: that is the default provider.
        The legacy thresholds are never silently kept for a model they were not measured on.
        """
        if isinstance(data, dict) and data.get("face_provider", "opencv_sface") == "opencv_sface":
            # The frame threshold follows the match threshold - as it does when a request
            # sends one - unless it was given too. FSA_MATCH_THRESHOLD=0.38 alone used
            # to leave frames counted at the provider's 0.35: a stricter score with
            # every frame still a "match", which is what `match_ratio` is there to
            # prevent. Only here: the legacy provider keeps what it shipped with.
            if "match_threshold" in data:
                data.setdefault("frame_match_threshold", data["match_threshold"])

            for name, value in FACE_OPENCV_DEFAULTS.items():
                data.setdefault(name, list(value) if isinstance(value, list) else value)

        return data

    @field_validator(
        "stt_default_language", "stt_model_root", "stt_model_revision", mode="before"
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """`FSA_STT_DEFAULT_LANGUAGE=` as shipped means "not set", not the empty language."""
        if isinstance(value, str) and not value.strip():
            return None

        return value

    @model_validator(mode="after")
    def _validate_face(self) -> Settings:
        """Refuse to boot a Face runtime that names the OpenCV provider and asks it for what it
        cannot measure. A provider nobody named is the default one, and is checked when the engine
        loads (`OpenCvFaceEngine.load`) instead: an operator who has never heard of the setting
        finds out from a 503 that names the cause, not from a service that will not start."""
        if (
            self.serves_face
            and "face_provider" in self.model_fields_set
            and (problems := face_config_problems(self))
        ):
            raise FaceConfigError("Invalid Face configuration: " + "; ".join(problems))

        return self

    @model_validator(mode="after")
    def _validate_speech(self) -> Settings:
        """Refuse to boot a Speech runtime whose Speech configuration is wrong.

        Only when this process serves Speech. A Face runtime never reads these
        values, and a typo in one must not be able to stop attendance from
        booting - that is the whole reason the two run apart.
        """
        if self.serves_speech and (problems := speech_config_problems(self)):
            raise SpeechConfigError("Invalid speech configuration: " + "; ".join(problems))

        return self

    @model_validator(mode="after")
    def _validate_ocr(self) -> Settings:
        """Refuse to boot an OCR runtime whose OCR configuration is wrong - and only that one."""
        if self.serves_ocr and (problems := ocr_config_problems(self)):
            raise OcrConfigError("Invalid OCR configuration: " + "; ".join(problems))

        return self

    @property
    def api_key_map(self) -> dict[str, str]:
        """Configured keys as label -> key.

        A property rather than a field, so the raw list stays exactly what was
        configured and nothing rewrites it on the way in.

        Entries with no key at all — a stray comma, `label:` with nothing after
        it — are dropped rather than admitted as an empty password. That is the
        safe direction and the silent one, so `malformed_api_keys` names them and
        the application logs them at boot: a key that was meant to work and does
        not should be visible as a misconfiguration, not as a 401 nobody can
        explain.
        """
        return {label: key for label, key in self._labelled_api_keys() if key}

    def _labelled_api_keys(self) -> list[tuple[str, str]]:
        """Every configured entry as (label, key), the key empty when it has none."""
        labelled: list[tuple[str, str]] = []

        for index, entry in enumerate(self.api_keys):
            label, separator, key = entry.partition(":")
            if separator:
                labelled.append((label.strip() or f"key-{index}", key.strip()))
            else:
                labelled.append((f"default-{index}" if index else "default", label.strip()))

        return labelled

    @model_validator(mode="after")
    def _one_key_per_label(self) -> Settings:
        """Refuse to boot with two entries under one label.

        The later one used to replace the earlier one without a word. An operator
        rotating a key as `laravel:old,laravel:new` - both meant to work until the
        callers had moved - cut off every caller still on the old key, and the 401s
        that followed had nothing in the boot log to explain them. An empty second
        entry (`laravel:key,laravel:`) erased the key altogether.
        """
        seen: set[str] = set()
        repeated: list[str] = []
        for label, _ in self._labelled_api_keys():
            if label in seen and label not in repeated:
                repeated.append(label)
            seen.add(label)

        if repeated:
            # The labels, never the keys: this reaches the boot log.
            raise AccessConfigError(
                "FSA_API_KEYS gives more than one key to the label"
                f"{'s' if len(repeated) > 1 else ''} "
                + ", ".join(repr(label) for label in repeated)
                + ". Only one of them could work. Give each key its own label "
                "(for a rotation: `laravel:old-key,laravel-next:new-key`); a key written "
                "without a label is called `default`, then `default-<position>`."
            )

        return self

    @property
    def malformed_api_keys(self) -> list[str]:
        """Configured entries that carry no usable key.

        Returns the labels, never the values: this is written to a log.
        """
        malformed: list[str] = []

        for index, entry in enumerate(self.api_keys):
            label, separator, key = entry.partition(":")
            if separator and not key.strip():
                malformed.append(label.strip() or f"entry #{index + 1}")
            elif not separator and not label.strip():
                malformed.append(f"entry #{index + 1}")

        return malformed

    @property
    def duplicate_api_key_labels(self) -> list[str]:
        """Labels that occur more than once, without exposing configured keys."""
        seen: set[str] = set()
        repeated: list[str] = []

        for label, _ in self._labelled_api_keys():
            if label in seen and label not in repeated:
                repeated.append(label)
            seen.add(label)

        return repeated

    @field_validator(
        "cors_origins",
        "allowed_image_types",
        "allowed_video_types",
        "challenge_actions",
        "api_keys",
        "stt_allowed_languages",
        "stt_allowed_audio_types",
        "ocr_default_languages",
        "ocr_allowed_languages",
        mode="before",
    )
    @classmethod
    def _split_csv(cls, value: object, info: ValidationInfo) -> object:
        """Allow `FSA_CORS_ORIGINS=a,b` in addition to JSON lists.

        These fields are annotated `NoDecode` because this validator alone
        is not enough: pydantic-settings JSON-decodes list-typed fields inside
        the settings source, *before* any validator runs. Without `NoDecode`
        the documented comma-separated syntax — and even the `*` shipped in
        `.env.example` — raises `SettingsError` at import time, so the service
        cannot boot with its own example configuration.

        `NoDecode` turns the decoding off for both forms, so the JSON branch is
        parsed here rather than passed through. Leaving it to pydantic instead
        would hand it a `str` where a `list` is declared, which trades one
        unbootable syntax for the other.
        """
        if not isinstance(value, str):
            return value

        text = value.strip()

        if text.startswith("["):
            if info.field_name == "api_keys":
                return _api_keys_from_json(text)

            return json.loads(text)

        return [item.strip() for item in text.split(",") if item.strip()]

    @field_validator("tts_voice_aliases", mode="before")
    @classmethod
    def _parse_voice_aliases(cls, value: object) -> object:
        """JSON only, as `.env.example` documents: an entry has five fields."""
        if isinstance(value, str):
            return json.loads(value)

        return value

    # Defined after every `mode="before"` validator above, on purpose: those run
    # inside this one, so what they raise - a bad JSON list, a bad CSV - is what
    # it catches. pydantic applies a later wrap validator around the earlier ones.
    @field_validator("*", mode="wrap")
    @classmethod
    def _speech_values_matter_only_where_speech_is_served(
        cls, value: object, handler, info
    ) -> object:
        """A Face runtime does not read a Speech value, so it cannot fail on one.

        `_validate_speech` already skips the *semantic* checks off-role, but a value
        that does not even parse - a provider that does not exist, a number that
        is not one, JSON that is not JSON - failed in every role. With Face and
        Speech sharing an `.env`, one typo in a variable Face never uses stopped
        attendance from booting.

        What a Face runtime ends up with is the default, which is what it would
        have used had the line not been there. A Speech runtime keeps the error.
        """
        try:
            return handler(value)
        except ValidationError:
            role = info.data.get("runtime_role")
            served_by = next(
                (
                    roles
                    for prefix, roles in WORKLOAD_FIELD_PREFIXES.items()
                    if info.field_name.startswith(prefix)
                ),
                None,
            )
            if served_by is None or role in served_by or role is None:
                raise

            return cls.model_fields[info.field_name].get_default(call_default_factory=True)


def speech_config_problems(settings: Settings) -> list[str]:
    """Every reason the Speech settings cannot be served, named by env var."""
    problems: list[str] = []

    for name in (
        "stt_max_audio_bytes",
        "stt_max_audio_seconds",
        "stt_beam_size",
        "tts_max_text_chars",
        "tts_max_output_bytes",
        "tts_timeout_seconds",
    ):
        value = getattr(settings, name)
        # `value <= 0` alone lets NaN through - every comparison with it is False,
        # so a length cap set to it never trips - and infinity, which is a cap
        # that never trips either.
        if not (math.isfinite(value) and value > 0):
            problems.append(f"FSA_{name.upper()} must be a finite number greater than 0")

    for name in (
        "stt_queue_timeout_seconds",
        "tts_queue_timeout_seconds",
        "stt_load_retry_seconds",
    ):
        value = getattr(settings, name)
        # 0 is allowed - it turns the bound off - unlike the limits above.
        if not (math.isfinite(value) and value >= 0):
            problems.append(f"FSA_{name.upper()} must be a finite number of seconds, 0 or more")

    for name in ("stt_max_concurrent", "tts_max_concurrent"):
        # No slots is not a capacity. It used to be read as one slot, without a word: a
        # server sized by this number was then not sized as its configuration said.
        if getattr(settings, name) < 1:
            problems.append(f"FSA_{name.upper()} must be 1 or more")

    if settings.stt_cpu_threads < 0:
        problems.append("FSA_STT_CPU_THREADS must be 0 (the library's default) or more")

    if settings.stt_device not in STT_DEVICES:
        problems.append(f"FSA_STT_DEVICE must be one of {', '.join(STT_DEVICES)}")

    if settings.stt_compute_type not in STT_COMPUTE_TYPES:
        problems.append(f"FSA_STT_COMPUTE_TYPE must be one of {', '.join(STT_COMPUTE_TYPES)}")

    model = settings.stt_model.strip()
    if not model:
        problems.append("FSA_STT_MODEL must name a model or the absolute path of one")

    revision = settings.stt_model_revision
    if revision is not None and not _COMMIT.fullmatch(revision):
        problems.append(
            "FSA_STT_MODEL_REVISION must be a full 40-character commit hash, as "
            "scripts/provision_stt_model.py prints it (a branch or a tag can move)"
        )

    if not settings.stt_allowed_audio_types:
        # An empty list does not mean "anything" - `*` does. It means every upload that
        # declares a type is refused, and client libraries always declare one.
        problems.append(
            "FSA_STT_ALLOWED_AUDIO_TYPES must list at least one content type, or * for any"
        )

    bad_languages = [
        code for code in settings.stt_allowed_languages if not LANGUAGE_CODE.fullmatch(code)
    ]
    if bad_languages:
        problems.append(
            "FSA_STT_ALLOWED_LANGUAGES holds codes that are not lowercase ISO 639 "
            f"codes: {', '.join(bad_languages)}"
        )
    elif unknown := [
        code for code in settings.stt_allowed_languages if code not in WHISPER_LANGUAGES
    ]:
        problems.append(
            "FSA_STT_ALLOWED_LANGUAGES holds codes the speech engine has no language for: "
            + ", ".join(unknown)
        )

    default_language = settings.stt_default_language
    if default_language is not None:
        if not LANGUAGE_CODE.fullmatch(default_language):
            problems.append("FSA_STT_DEFAULT_LANGUAGE must be a lowercase ISO 639 code")
        elif default_language not in WHISPER_LANGUAGES:
            problems.append(
                f"FSA_STT_DEFAULT_LANGUAGE={default_language} is not a language the speech "
                "engine transcribes"
            )
        elif settings.stt_allowed_languages and (
            default_language not in settings.stt_allowed_languages
        ):
            problems.append("FSA_STT_DEFAULT_LANGUAGE is not in FSA_STT_ALLOWED_LANGUAGES")
        elif model.endswith(".en") and default_language != "en":
            # Whisper's `*.en` models. Left to the first request, this is a 422 for every
            # caller that names no language - told that *their* language is unsupported.
            problems.append(
                f"FSA_STT_MODEL={model} is English-only, but "
                f"FSA_STT_DEFAULT_LANGUAGE={default_language}"
            )

    for name in ("tts_default_rate", "tts_default_volume"):
        if parse_prosody_percent(getattr(settings, name)) is None:
            low, high = PROSODY_RANGE
            problems.append(f"FSA_{name.upper()} must look like +0% and lie in {low}..{high}")

    aliases = settings.tts_voice_aliases
    if not aliases:
        problems.append("FSA_TTS_VOICE_ALIASES must define at least one voice")

    seen: set[str] = set()
    for alias in aliases:
        if not _VOICE_ALIAS_ID.fullmatch(alias.id):
            problems.append(
                f"voice alias id {alias.id!r} must be lowercase letters, digits, '_' or '-'"
            )
        if alias.id in seen:
            problems.append(f"voice alias id {alias.id!r} is defined twice")
        seen.add(alias.id)
        if not alias.provider_voice.strip():
            problems.append(f"voice alias {alias.id!r} has no provider_voice")
        elif not _PROVIDER_VOICE.fullmatch(alias.provider_voice):
            # Never quoted back: this message is a log line, and the provider's name for a
            # voice is the one thing about a voice that is not written there.
            problems.append(
                f"voice alias {alias.id!r}: provider_voice holds characters that are not part "
                "of a voice name (letters, digits, space and _ . , ( ) - only)"
            )
        elif settings.tts_provider == "edge" and not _EDGE_VOICE.fullmatch(alias.provider_voice):
            problems.append(
                f"voice alias {alias.id!r}: provider_voice is not a voice name the edge "
                "provider accepts (for example id-ID-ArdiNeural)"
            )
        if not alias.label.strip() or not alias.language.strip():
            problems.append(f"voice alias {alias.id!r} needs a label and a language")
        if alias.gender not in VOICE_GENDERS:
            problems.append(
                f"voice alias {alias.id!r} gender must be one of {', '.join(VOICE_GENDERS)}"
            )

    if aliases and settings.tts_default_voice not in seen:
        problems.append(
            f"FSA_TTS_DEFAULT_VOICE={settings.tts_default_voice!r} is not an id in "
            "FSA_TTS_VOICE_ALIASES"
        )

    return problems


_OCR_LANGUAGE = re.compile(r"[a-z]{3}(?:_[a-z]{2,8})?")


def ocr_profile_overrides(settings: Settings) -> dict[str, tuple[object, object]]:
    """The profile's settings that something else has set to another value: name -> (in force,
    what the profile gives).

    An explicit setting beats the profile, on purpose; what that makes dangerous is the explicit
    setting nobody meant. A `.env` copied from `.env.example` lists FSA_OCR_MAX_CONCURRENT=2 and the
    rest, and every one of them beats `low_resource`. Empty for any other profile.
    """
    if settings.ocr_profile != "low_resource":
        return {}

    return {
        name: (getattr(settings, name), value)
        for name, value in OCR_LOW_RESOURCE.items()
        if getattr(settings, name) != value
    }


def face_provider_overrides(settings: Settings) -> dict[str, tuple[object, object]]:
    """The settings an operator gave that differ from the OpenCV provider's own defaults.

    An explicit value beats a default, and `.env.example` once listed `FSA_MATCH_THRESHOLD=0.38`:
    a `.env` copied from it would carry another model's cut-off to this one without a word. The
    engine names each such setting, with what it is and what the provider would have used.
    """
    if settings.face_provider != "opencv_sface":
        return {}

    overridden = {
        name: (getattr(settings, name), default)
        for name, default in FACE_OPENCV_DEFAULTS.items()
        if getattr(settings, name) != default
    }
    # A frame threshold equal to an overridden match threshold says nothing the match
    # threshold's own line does not: it followed it (`_apply_face_provider`), or was
    # set to the same number. Named only when it is a number of its own.
    if (
        "match_threshold" in overridden
        and settings.frame_match_threshold == settings.match_threshold
    ):
        overridden.pop("frame_match_threshold", None)

    return overridden


def face_config_problems(settings: Settings) -> list[str]:
    """What is wrong with the Face configuration, in the operator's words."""
    problems: list[str] = []
    if settings.face_provider == "opencv_sface":
        wanted = sorted(LANDMARK_ACTIONS & set(settings.challenge_actions))
        if wanted:
            problems.append(
                f"FSA_CHALLENGE_ACTIONS has {', '.join(wanted)}, which are measured on the "
                "68-point landmark model; the OpenCV provider (YuNet) gives five keypoints, so "
                "those actions could never be performed. Leave them out of the pool"
            )

    return problems


def ocr_config_problems(settings: Settings) -> list[str]:
    """Every reason the OCR settings cannot be served, named by env var."""
    problems: list[str] = []

    positive = (
        "ocr_max_upload_bytes",
        "ocr_max_pdf_pages",
        "ocr_max_image_pixels",
        "ocr_max_rendered_page_pixels",
        "ocr_max_cumulative_rendered_pixels",
        "ocr_render_dpi",
        "ocr_max_ocr_pages",
        "ocr_verify_max_scale",
        "ocr_max_response_bytes",
        "ocr_max_concurrent",
        "ocr_max_queued",
        "ocr_queue_timeout_seconds",
        "ocr_processing_deadline_seconds",
        "ocr_engine_threads",
        "ocr_schema_max_bytes",
        "ocr_schema_max_fields",
        "ocr_schema_max_depth",
        "ocr_schema_max_array_items",
        "ocr_schema_max_derive_dependencies",
        "ocr_schema_max_name_length",
        "ocr_schema_max_description_length",
        "ocr_schema_max_aliases",
        "ocr_extract_max_chars",
        "ocr_extract_max_output_bytes",
        "ocr_extract_max_concurrent",
        "ocr_extract_max_queued",
        "ocr_extract_deadline_seconds",
        "ocr_verify_max_rereads",
        "ocr_pdf_worker_memory_mb",
        "ocr_pdf_max_frame_mb",
        "ocr_semantic_max_texts",
        "ocr_semantic_threads",
    )
    for name in positive:
        value = getattr(settings, name)
        # Finite and above 0, and no "0 means unlimited": every one of these is a bound on
        # work done for a document from outside, so there is no off switch.
        if not (math.isfinite(value) and value > 0):
            problems.append(f"FSA_{name.upper()} must be a finite number greater than 0")

    floor = settings.ocr_min_render_dpi
    if floor is not None:
        if not (math.isfinite(floor) and floor > 0):
            problems.append("FSA_OCR_MIN_RENDER_DPI must be a finite number greater than 0")
        elif floor > settings.ocr_render_dpi:
            problems.append(
                "FSA_OCR_MIN_RENDER_DPI must not exceed FSA_OCR_RENDER_DPI "
                f"({floor} > {settings.ocr_render_dpi})"
            )

    if settings.ocr_profile == "low_resource":
        # A server this small cannot hold what these would start.
        if settings.runtime_role is RuntimeRole.ALL:
            problems.append(
                "FSA_OCR_PROFILE=low_resource needs FSA_RUNTIME_ROLE=ocr: the all role loads Face "
                "and Speech beside OCR"
            )
        workers = os.environ.get("WEB_CONCURRENCY", "").strip()
        if workers.isdigit() and int(workers) > 1:
            problems.append(
                f"WEB_CONCURRENCY={workers}: FSA_OCR_PROFILE=low_resource runs one uvicorn worker"
            )

    if settings.ocr_native_min_chars < 0:
        problems.append("FSA_OCR_NATIVE_MIN_CHARS must be 0 or more")

    if not settings.ocr_tesseract_binary.strip():
        problems.append("FSA_OCR_TESSERACT_BINARY must not be empty")

    for name in ("ocr_default_languages", "ocr_allowed_languages"):
        codes = getattr(settings, name)
        if not codes:
            problems.append(f"FSA_{name.upper()} must name at least one language")
        for code in codes:
            if not _OCR_LANGUAGE.fullmatch(code):
                problems.append(
                    f"FSA_{name.upper()} holds {code!r}, which is not a Tesseract language code"
                )

    outside = [c for c in settings.ocr_default_languages if c not in settings.ocr_allowed_languages]
    if outside:
        problems.append(
            "FSA_OCR_DEFAULT_LANGUAGES is not in FSA_OCR_ALLOWED_LANGUAGES: " + ", ".join(outside)
        )

    return problems


def _api_keys_from_json(text: str) -> list[str]:
    """`FSA_API_KEYS` written as a JSON list, or an error that does not repeat it.

    Left to `json.loads` and pydantic, a list that was not valid JSON -
    `[laravel:the-key]`, a bracket never closed - or not a list of strings was
    reported with the input in the message: `input_value='[laravel:the-key]'`, in the
    boot log. For this one setting the input is the secret, so the error says what
    is wrong with its shape and nothing of what it holds.
    """
    try:
        entries = json.loads(text)
    except ValueError:
        entries = None

    if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
        raise AccessConfigError(
            "FSA_API_KEYS starts with '[' but is not a JSON list of strings. Write it as "
            'label:key,label:key or as ["label:key", "label:key"]. (Its value is not '
            "shown here on purpose.)"
        )

    return entries


@lru_cache
def get_settings() -> Settings:
    return Settings()
