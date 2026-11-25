#!/usr/bin/env python
"""What the Face runtime costs, per engine, measured over its whole process tree.

    PYTHONPATH=. .venv/bin/python scripts/profile_face.py --provider opencv_sface \
        --model-dir <dir> --accept-license-risk --images <dir> [--threads 1] [--output result.json]
    PYTHONPATH=. .venv/bin/python scripts/profile_face.py --provider insightface --images <dir>

One engine per run, so two runs can be compared without one having warmed the other. The service
is started the way the unit file does it (one `uvicorn app.main:app`, `FSA_RUNTIME_ROLE=face`,
from a directory with no `.env`), driven over real HTTP from this process - not part of what is
measured - and the *tree* is sampled (`profile_ocr.Sampler`).

Stages: idle after boot (the engine is loaded by the warm-up), sequential `/face/verify-image`
(5 references + a capture), sequential `/face/verify` (a clip, which is where nearly all the cost
is), a burst larger than the slots (to see `503 busy` and its `Retry-After` and that memory does
not follow the queue), and a long run to see whether the footprint creeps.

What the numbers are not: this host is macOS on Apple silicon with no limit enforced, not a
1 vCPU / 1 GB server, and the photographs are two samples (a portrait and its variants), not a
workforce. The Linux branch of the sampler is written for the target host and has not been run on
one by the author. The legacy engine has no thread setting (`face_engine.py` is protected), so its
runtime is measured with the library's own default; the OpenCV engine is measured with the thread
count given.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import profile_ocr  # noqa: E402 - the sampler and the service launcher live there
import smoke_face  # noqa: E402 - the photographs and the clip builder live there

API = "/api/v1"
KEY = "profile-key"


class FaceService(profile_ocr.Service):
    ready_path = f"{API}/health"

    def post(self, path, parts, timeout=240):  # noqa: ANN001, ANN201
        boundary = uuid.uuid4().hex
        body = b""
        for name, filename, content_type, data in parts:
            body += (
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                    f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'
                ).encode()
                + data
                + b"\r\n"
            )
        body += f"--{boundary}--\r\n".encode()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            started = time.perf_counter()
            conn.request(
                "POST",
                path,
                body=body,
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "X-API-Key": KEY,
                },
            )
            response = conn.getresponse()
            payload = response.read()

            return (
                response.status,
                dict(response.getheaders()),
                payload,
                time.perf_counter() - started,
            )
        finally:
            conn.close()


def summarise(values: list[float]) -> dict:
    ordered = sorted(values)

    return {
        "n": len(values),
        "p50_s": round(ordered[len(ordered) // 2], 3),
        "p95_s": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 3),
        "max_s": round(ordered[-1], 3),
    }


def environment(args: argparse.Namespace) -> dict[str, str]:
    from app.services import face_models

    env = {
        "FSA_RUNTIME_ROLE": "face",
        "FSA_API_KEYS": f"profile:{KEY}",
        "FSA_CHALLENGE_SECRET": "profile-secret",
        "FSA_RATE_LIMIT_PER_MINUTE": "0",
        "FSA_WARM_UP_ON_STARTUP": "true",
        "FSA_MAX_CONCURRENT_INFERENCES": str(args.slots),
        "FSA_INFERENCE_QUEUE_TIMEOUT_SECONDS": str(args.queue_timeout),
        "FSA_FACE_PROVIDER": args.provider,
        "FSA_SMOKE_IMAGES": args.images or os.environ.get("FSA_SMOKE_IMAGES", ""),
    }
    if args.provider == "opencv_sface":
        if not args.accept_license_risk:
            raise SystemExit("--accept-license-risk is required: see README, 'Face engine'.")
        env.update(
            FSA_FACE_MODEL_DIR=args.model_dir,
            FSA_FACE_MODEL_LICENSE_ACK=face_models.LICENSE_ACK,
            FSA_FACE_ENGINE_THREADS=str(args.threads),
        )

    return {k: v for k, v in env.items() if v != ""}


def run(args: argparse.Namespace) -> dict:
    env = environment(args)
    os.environ.update({"FSA_SMOKE_IMAGES": env.get("FSA_SMOKE_IMAGES", "")})
    if not os.environ["FSA_SMOKE_IMAGES"]:
        del os.environ["FSA_SMOKE_IMAGES"]
    smoke_face.require_images()
    _person, enrolment, capture = smoke_face.enrolled_person()
    references = [
        ("images", f"r{i}.png", "image/png", smoke_face.png(r)) for i, r in enumerate(enrolment)
    ]
    still = [*references, ("image", "c.png", "image/png", smoke_face.png(capture))]
    clip = [
        *references,
        ("video", "c.mp4", "video/mp4", smoke_face.clip(capture, frames=args.clip_frames)),
    ]

    service = FaceService(env)
    result: dict = {
        "provider": args.provider,
        "host": f"{platform.system()} {platform.machine()}",
        "settings": {
            "slots": args.slots,
            "threads": args.threads if args.provider == "opencv_sface" else "library default",
            "queue_timeout_s": args.queue_timeout,
            "clip_frames": args.clip_frames,
        },
    }
    boot = service.start()
    sampler = profile_ocr.Sampler(service.process.pid, None)
    sampler.start()
    try:
        time.sleep(3)
        health = json.loads(service.get(f"{API}/health")[2])
        sampler.sample()
        result["boot_s"] = round(boot, 1)
        result["model"] = health.get("model")
        result["model_loaded"] = health.get("model_loaded")
        result["idle_tree_mib"] = round(sampler.rss_now / 1024, 1)

        def timed(parts, route):  # noqa: ANN001, ANN202
            status, headers, payload, seconds = service.post(f"{API}/{route}", parts)
            return status, headers, payload, seconds

        # one request first: lazy allocations (thread pools, buffers) are not steady state
        timed(still, "face/verify-image")

        mark = sampler.mark()
        seconds = []
        for _ in range(args.sequential):
            status, _h, _p, took = timed(still, "face/verify-image")
            assert status == 200, status
            seconds.append(took)
        result["verify_image"] = {
            **summarise(seconds),
            **sampler.since(mark),
            "cpu_s_per_request": round(sampler.since(mark)["cpu_seconds"] / args.sequential, 3),
        }

        mark = sampler.mark()
        seconds = []
        for _ in range(args.clips):
            status, _h, payload, took = timed(clip, "face/verify")
            assert status == 200, (status, payload[:200])
            seconds.append(took)
        result["verify_clip"] = {
            **summarise(seconds),
            **sampler.since(mark),
            "cpu_s_per_request": round(sampler.since(mark)["cpu_seconds"] / args.clips, 2),
        }

        mark = sampler.mark()
        with concurrent.futures.ThreadPoolExecutor(args.burst) as pool:
            started = time.perf_counter()
            outcomes = list(
                pool.map(lambda _: timed(still, "face/verify-image"), range(args.burst))
            )
        busy = [o for o in outcomes if o[0] == 503]
        result["burst"] = {
            "requests": args.burst,
            "ok": sum(o[0] == 200 for o in outcomes),
            "busy_503": len(busy),
            "other": sorted({o[0] for o in outcomes} - {200, 503}),
            # None when nothing was refused: "every 503 carried it" says nothing about none
            "retry_after_on_every_503": (
                all("Retry-After" in o[1] or "retry-after" in o[1] for o in busy) if busy else None
            ),
            "wall_s": round(time.perf_counter() - started, 2),
            **sampler.since(mark),
        }

        before = round(sampler.rss_now / 1024, 1)
        for _ in range(args.growth):
            assert timed(still, "face/verify-image")[0] == 200
        time.sleep(2)
        sampler.sample()
        result["growth"] = {
            "requests": args.growth,
            "tree_mib_before": before,
            "tree_mib_after": round(sampler.rss_now / 1024, 1),
        }
        result["peak_tree_mib_overall"] = round(sampler.peak_rss / 1024, 1)
    finally:
        sampler.stop()
        service.stop()
    time.sleep(1)
    result["processes_left_behind"] = subprocess.run(
        ["pgrep", "-f", f"--port {service.port}"], capture_output=True, text=True
    ).stdout.split()

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--provider", choices=("opencv_sface", "insightface"), required=True)
    parser.add_argument("--model-dir")
    parser.add_argument("--accept-license-risk", action="store_true")
    parser.add_argument(
        "--images",
        help="directory with the two photographs smoke_face.py describes (Tom_Hanks_54745.png, "
        "t1.jpg); default: FSA_SMOKE_IMAGES",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--queue-timeout", type=float, default=3.0)
    parser.add_argument("--sequential", type=int, default=20)
    parser.add_argument("--clips", type=int, default=4)
    parser.add_argument("--clip-frames", type=int, default=36)
    parser.add_argument("--burst", type=int, default=8)
    parser.add_argument("--growth", type=int, default=60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = run(args)
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
