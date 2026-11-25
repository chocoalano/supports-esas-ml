"""Smoke-test a deployment: fsa-face, fsa-speech and fsa-ocr behind nginx.

Run on the server after systemd and nginx are up (step 18). HTTP checks go
through the public URL, the way Laravel calls it, and straight to the
upstreams to prove each runtime serves only its own routes. With --systemd
(as root) it also reads the environment each unit's process was really
started with, stops, kills and restarts fsa-speech while Face is being
called, reads the unit's limits, and watches fsa-speech's system calls during
a transcription to show it opens no network connection.

A deployment without the OCR runtime says so with --skip-ocr; otherwise OCR
is checked like the other two (readiness, routing, the key, one document).

    sudo FSA_SMOKE_IMAGES=/path/to/two/photographs /opt/face-api/venv/bin/python \\
        scripts/smoke_deploy.py \\
        --url https://face-api.example.com --face-key "$FACE_KEY" --speech-key "$SPEECH_KEY" \\
        --audio clip.wav --systemd --output smoke.json

The Face checks send real photographs. The repository holds none: FSA_SMOKE_IMAGES names a
directory with the two files `scripts/smoke_face.py` describes, and the script stops at once
without them. It also needs httpx and PyAV in the interpreter it runs under.

Exit status 0 only when every check passed.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Checks:
    def __init__(self) -> None:
        self.results: dict[str, dict] = {}

    def record(self, name: str, ok: bool, **detail) -> None:
        self.results[name] = {"ok": bool(ok), **detail}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}", flush=True)

    def info(self, name: str, value: object) -> None:
        """Recorded, never judged."""
        self.results[name] = {"ok": True, "info": value}
        print(f"INFO  {name}  {value}", flush=True)

    @property
    def failed(self) -> list[str]:
        return [name for name, result in self.results.items() if not result["ok"]]


#: Everything the application answers without a key outside the API, in any role. nginx is
#: what closes them (`location / { return 404; }`), so each is asked for through it.
#: tests/test_ops_scripts.py derives the list from the application and fails on a new page.
BLOCKED_PATHS = ("/", "/demo", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json")

#: Routes of each runtime that neither of the other two may answer: a request that reaches the
#: wrong process is a 404 there, not a model loading.
OWN_ROUTES: dict[str, tuple[tuple[str, str], ...]] = {
    "face": (
        ("POST", "/api/v1/face/verify"),
        ("POST", "/api/v1/face/verify-image"),
        ("POST", "/api/v1/liveness/challenge"),
    ),
    "speech": (
        ("GET", "/api/v1/speech/capabilities"),
        ("GET", "/api/v1/speech/voices"),
    ),
    "ocr": (
        ("GET", "/api/v1/ocr/ready"),
        ("POST", "/api/v1/ocr/extract"),
    ),
}


def page_of_text(text: str) -> bytes:
    """A PNG with one line of printed text: a document any OCR reads."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (900, 220), 255)
    ImageDraw.Draw(image).text((40, 70), text, fill=0, font=ImageFont.load_default(size=56))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


# -- what a unit's process was really started with ----------------------------------------


def parse_environ(raw: bytes) -> dict[str, str]:
    """`/proc/<pid>/environ`: NAME=value entries separated by NUL bytes."""
    environment: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        name, separator, value = entry.decode("utf-8", "replace").partition("=")
        if separator and name:
            environment[name] = value

    return environment


def process_environment(pid: str, proc: Path = Path("/proc")) -> dict[str, str]:
    """The environment a running process was given, or {} when it cannot be read.

    Not `systemctl show -p Environment`: that prints the unit's `Environment=` lines, which an
    EnvironmentFile replaces and which say nothing of what env(1) set on the command line. It
    showed the role a unit *asked* for whatever the process had actually received. Linux only,
    and needs the rights to read another user's process (root).
    """
    if not pid.isdigit() or pid == "0":
        return {}
    try:
        return parse_environ((proc / pid / "environ").read_bytes())
    except OSError:
        return {}


# -- audio fixtures ----------------------------------------------------------------------


def encode(pcm, rate: int, container: str, codec: str, *, live: bool = False) -> bytes:  # noqa: ANN001
    from fractions import Fraction

    import av

    buffer = io.BytesIO()
    options = {"live": "1"} if live else {}
    with av.open(buffer, "w", format=container, container_options=options) as out:
        stream = out.add_stream(codec, rate=48000 if codec == "libopus" else rate)
        stream.layout = "mono"
        resampler = av.AudioResampler(format=stream.codec_context.format.name, layout="mono",
                                      rate=stream.codec_context.sample_rate)  # fmt: skip
        step = 960 * 4
        for start in range(0, len(pcm), step):
            frame = av.AudioFrame.from_ndarray(
                pcm[start : start + step].reshape(1, -1), format="s16", layout="mono"
            )
            frame.sample_rate, frame.pts, frame.time_base = rate, start, Fraction(1, rate)
            for resampled in resampler.resample(frame):
                for packet in stream.encode(resampled):
                    out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buffer.getvalue()


def read_pcm(path: Path):  # noqa: ANN201
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            chunks += [r.to_ndarray().reshape(-1) for r in resampler.resample(frame)]
    return np.concatenate(chunks).astype(np.int16)


def tone(seconds: float, rate: int = 16000):  # noqa: ANN201
    import numpy as np

    t = np.arange(int(seconds * rate)) / rate
    return (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)


def mp3_seconds(data: bytes) -> float:
    import av

    with av.open(io.BytesIO(data)) as container:
        return sum(f.samples / f.sample_rate for f in container.decode(audio=0))


# -- the run -------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", required=True, help="Public base URL, through nginx.")
    parser.add_argument("--face-upstream", default="http://127.0.0.1:8001")
    parser.add_argument("--speech-upstream", default="http://127.0.0.1:8002")
    parser.add_argument("--ocr-upstream", default="http://127.0.0.1:8003")
    parser.add_argument("--face-key", required=True)
    parser.add_argument("--speech-key", required=True)
    parser.add_argument("--ocr-key", help="Required unless --skip-ocr.")
    parser.add_argument(
        "--skip-ocr", action="store_true", help="This deployment has no OCR runtime."
    )
    parser.add_argument("--audio", type=Path, required=True, help="An Indonesian recording.")
    parser.add_argument("--insecure", action="store_true", help="Accept a self-signed cert.")
    parser.add_argument("--systemd", action="store_true", help="Also stop/kill/restart (root).")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.skip_ocr and not args.ocr_key:
        parser.error("--ocr-key is required (or --skip-ocr for a deployment without OCR)")

    from smoke_face import require_images, still_fixtures

    require_images()  # the two photographs: FSA_SMOKE_IMAGES - said now, not after ten checks

    import httpx

    checks = Checks()
    public = httpx.Client(base_url=args.url, verify=not args.insecure, timeout=180)
    face_up = httpx.Client(base_url=args.face_upstream, timeout=180)
    speech_up = httpx.Client(base_url=args.speech_upstream, timeout=180)
    ocr_up = httpx.Client(base_url=args.ocr_upstream, timeout=200)
    face_headers = {"X-API-Key": args.face_key}
    speech_headers = {"X-API-Key": args.speech_key}
    ocr_headers = {"X-API-Key": args.ocr_key or ""}
    upstreams = {"face": (face_up, face_headers), "speech": (speech_up, speech_headers)}
    if not args.skip_ocr:
        upstreams["ocr"] = (ocr_up, ocr_headers)
    refs, capture = still_fixtures()

    def verify_face() -> tuple[int, float, str | None]:
        started = time.perf_counter()
        response = public.post(
            "/api/v1/face/verify-image",
            headers=face_headers,
            files=[*refs, ("image", ("capture.png", capture, "image/png"))],
        )
        elapsed = time.perf_counter() - started
        decision = response.json().get("decision") if response.status_code == 200 else None
        return response.status_code, elapsed, decision

    def transcribe(data: bytes, content_type: str | None, name: str = "clip"):  # noqa: ANN202
        if content_type is None:  # a part that declares no type at all
            boundary = "fsa-smoke"
            body = (
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; '
                    f'filename="{name}"\r\n\r\n'
                ).encode()
                + data
                + f"\r\n--{boundary}--\r\n".encode()
            )
            return public.post(
                "/api/v1/speech/transcribe",
                content=body,
                headers={
                    **speech_headers,
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                },
            )
        return public.post(
            "/api/v1/speech/transcribe",
            headers=speech_headers,
            files={"audio": (name, data, content_type)},
        )

    def code(response) -> str | None:  # noqa: ANN001
        try:
            return response.json()["error"]["code"]
        except Exception:
            return None

    # -- routing and isolation ----------------------------------------------------------
    status, _, decision = verify_face()
    checks.record("face_through_nginx", status == 200 and decision == "match", status=status)
    response = public.get("/api/v1/speech/capabilities", headers=speech_headers)
    checks.record("speech_through_nginx", response.status_code == 200, status=response.status_code)
    capabilities = response.json() if response.status_code == 200 else {}

    # Each runtime, asked directly for the routes of the others: 404, with its own key.
    for role, (client, headers) in upstreams.items():
        for owner, routes in OWN_ROUTES.items():
            if owner == role or owner not in upstreams:
                continue
            for method, path in routes:
                status = client.request(method, path, headers=headers).status_code
                checks.record(
                    f"{role}_runtime_has_no{path.replace('/', '_')}", status == 404, status=status
                )
    for path in BLOCKED_PATHS:
        status = public.get(path, follow_redirects=False).status_code
        name = path.strip("/").replace("/", "_").replace(".", "_") or "root"
        checks.record(f"nginx_blocks_{name}", status == 404, status=status)
    health = public.get("/api/v1/health")
    checks.record(
        "health_contract_unchanged",
        health.status_code == 200
        and set(health.json()) == {"status", "version", "model", "model_loaded"},
        status=health.status_code,
    )

    # -- OCR ---------------------------------------------------------------------------
    if not args.skip_ocr:
        response = public.get("/api/v1/ocr/ready")
        ready = response.json() if response.status_code in (200, 503) else {}
        checks.record(
            "ocr_ready_through_nginx",
            response.status_code == 200,
            status=response.status_code,
            reason=ready.get("reason"),
        )
        page = page_of_text("FAKTUR 2026")
        response = public.post(
            "/api/v1/ocr/extract", files={"file": ("page.png", page, "image/png")}
        )
        checks.record("ocr_refuses_without_a_key", response.status_code == 401, code=code(response))
        response = public.post(
            "/api/v1/ocr/extract",
            headers=ocr_headers,
            files={"file": ("page.png", page, "image/png")},
        )
        pages = response.json().get("data", []) if response.status_code == 200 else []
        text = " ".join(page.get("text", "") for page in pages)
        checks.record(
            "ocr_reads_a_document_through_nginx",
            response.status_code == 200 and "2026" in text,
            status=response.status_code,
            text=text[:80],
        )

    # -- STT ---------------------------------------------------------------------------
    pcm = read_pcm(args.audio)
    wav = encode(pcm, 16000, "wav", "pcm_s16le")
    webm = encode(pcm, 16000, "webm", "libopus", live=True)
    cap = float(capabilities.get("stt", {}).get("max_audio_seconds", 300))

    for name, data, content_type in (
        ("stt_webm_indonesian", webm, "audio/webm"),
        ("stt_wav", wav, "audio/wav"),
        ("stt_missing_content_type", wav, None),
        ("stt_video_webm_declared_opus_audio", webm, "video/webm"),
    ):
        response = transcribe(data, content_type)
        text = response.json().get("text") if response.status_code == 200 else None
        checks.record(
            name, response.status_code == 200 and bool(text), status=response.status_code, text=text
        )

    response = transcribe(os.urandom(64 * 1024), "application/octet-stream")
    checks.record("stt_invalid_binary_422", response.status_code == 422, code=code(response))
    response = transcribe(os.urandom(26 * 1024 * 1024), "audio/wav")
    checks.record(
        "stt_oversize_413_from_the_application",
        response.status_code == 413 and code(response) == "payload_too_large",
        status=response.status_code,
        code=code(response),
    )
    response = transcribe(encode(tone(cap + 5), 16000, "wav", "pcm_s16le"), "audio/wav")
    checks.record(
        "stt_over_duration_422",
        response.status_code == 422 and code(response) == "audio_too_long",
        status=response.status_code,
        code=code(response),
    )

    # -- TTS ---------------------------------------------------------------------------
    voices = public.get("/api/v1/speech/voices", headers=speech_headers).json()["voices"]
    alternate = next(v["id"] for v in voices if v["id"] != "default")
    for voice in ("default", alternate):
        response = public.post(
            "/api/v1/speech/synthesize",
            headers=speech_headers,
            json={"text": "Selamat pagi, absensi Anda sudah tercatat.", "voice": voice},
        )
        ok = response.status_code == 200 and response.headers.get("content-type") == "audio/mpeg"
        seconds = mp3_seconds(response.content) if ok else 0
        checks.record(
            f"tts_{voice}_valid_mp3",
            ok and seconds > 0 and response.headers.get("x-speech-voice") == voice,
            status=response.status_code,
            seconds=round(seconds, 2),
        )
    for name, body, expected in (
        ("tts_invalid_alias", {"text": "halo", "voice": "id-ID-ArdiNeural"}, "voice_not_available"),
        ("tts_invalid_rate", {"text": "halo", "rate": "+150%"}, "invalid_request"),
        ("tts_invalid_volume", {"text": "halo", "volume": "loud"}, "invalid_request"),
    ):
        response = public.post("/api/v1/speech/synthesize", headers=speech_headers, json=body)
        checks.record(
            name, response.status_code == 422 and code(response) == expected, code=code(response)
        )

    # -- rate budgets --------------------------------------------------------------------
    statuses = [
        public.get("/api/v1/speech/capabilities", headers=speech_headers).status_code
        for _ in range(40)
    ]
    status, _, _ = verify_face()
    checks.record(
        "speech_burst_does_not_spend_face_budget",
        429 in statuses and status == 200,
        speech_429s=statuses.count(429),
        face_status=status,
        same_key=args.face_key == args.speech_key,
    )
    time.sleep(12)  # let the speech zone drain before anything else uses it

    # -- systemd ----------------------------------------------------------------------------
    if args.systemd:
        systemd_checks(checks, verify_face, transcribe, wav, ocr=not args.skip_ocr)

    args.output.write_text(json.dumps(checks.results, indent=2, ensure_ascii=False))
    if checks.failed:
        raise SystemExit(f"failed: {checks.failed}")
    print(f"all {len(checks.results)} checks passed")


def systemd_checks(  # noqa: ANN001
    checks: Checks, verify_face, transcribe, wav: bytes, *, ocr: bool = True
) -> None:
    def show(unit: str, prop: str) -> str:
        return subprocess.run(
            ["systemctl", "show", unit, "-p", prop, "--value"], capture_output=True, text=True
        ).stdout.strip()

    def wait_active(unit: str, seconds: float = 90) -> bool:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if show(unit, "ActiveState") == "active":
                return True
            time.sleep(1)
        return False

    # Resource limits are a deployment's choice, not something to pass or
    # fail: reported so the result says what was running.
    for prop in ("MemoryMax", "CPUWeight", "OOMScoreAdjust"):
        checks.info(f"speech_{prop}", show("fsa-speech", prop))
    # The environment of the running process, not the unit file's view of it.
    environment = process_environment(show("fsa-speech", "MainPID"))
    checks.record(
        "speech_offline_mode",
        environment.get("HF_HUB_OFFLINE") == "1",
        found=environment.get("HF_HUB_OFFLINE"),
    )
    checks.record(
        "speech_runs_as_the_speech_role",
        environment.get("FSA_RUNTIME_ROLE") == "speech",
        found=environment.get("FSA_RUNTIME_ROLE"),
    )
    for unit, role in (("fsa-face", "face"), *((("fsa-ocr", "ocr"),) if ocr else ())):
        found = process_environment(show(unit, "MainPID")).get("FSA_RUNTIME_ROLE")
        checks.record(f"{role}_runs_as_the_{role}_role", found == role, found=found)

    # Face latency before, Speech stopped, Speech restarted, Face latency after.
    before = [verify_face()[1] for _ in range(5)]
    subprocess.run(["systemctl", "stop", "fsa-speech"], check=True)
    status, _, decision = verify_face()
    checks.record(
        "face_serves_with_speech_stopped", status == 200 and decision == "match", status=status
    )
    subprocess.run(["systemctl", "start", "fsa-speech"], check=True)
    checks.record("speech_restarts", wait_active("fsa-speech"))
    time.sleep(3)
    after = [verify_face()[1] for _ in range(5)]
    ratio = statistics.median(after) / statistics.median(before)
    checks.record(
        "face_latency_unchanged_after_speech_restart",
        ratio < 1.25,
        before_ms=round(1000 * statistics.median(before)),
        after_ms=round(1000 * statistics.median(after)),
    )

    # A crash is restarted by systemd (Restart=on-failure).
    subprocess.run(["systemctl", "kill", "-s", "KILL", "fsa-speech"], check=True)
    time.sleep(2)
    checks.record("speech_restarted_after_kill", wait_active("fsa-speech"))
    time.sleep(3)

    # Offline, observed: every connect() fsa-speech makes while transcribing.
    pid = show("fsa-speech", "MainPID")
    log = Path(tempfile.mkdtemp()) / "strace.log"
    tracer = subprocess.Popen(
        ["strace", "-f", "-e", "trace=connect", "-o", str(log), "-p", pid],
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1)
    response = transcribe(wav, "audio/wav")
    time.sleep(1)
    tracer.terminate()
    tracer.wait()
    calls = log.read_text().splitlines() if log.exists() else []
    outward = [
        line for line in calls
        if re.search(r"AF_INET6?", line) and not re.search(r"127\.0\.0\.1|::1|0\.0\.0\.0", line)
    ]  # fmt: skip
    checks.record(
        "stt_offline_no_outbound_connection",
        response.status_code == 200 and not outward,
        status=response.status_code,
        traced_connects=len(calls),
        outbound=outward[:5],
    )


if __name__ == "__main__":
    main()
