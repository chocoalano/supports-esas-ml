"""The PDF reader, in a process of its own. Not imported by the service; run as a child.

    python -m app.services.ocr.pdf_worker --cpu-seconds N --memory-mb M

PDFium parses a file it was handed by a stranger. If that file finds a bug in it, the damage
should be this process's and no one else's: it has no key, no network use, no authority, a
working directory that is empty, limits on CPU, memory, open files and core dumps, and a
parent that kills it - with its whole process group - when the time is up or the client has
gone. What it can do is answer questions about one file.

The protocol is one JSON object per line on stdin, one JSON line per answer on a private copy
of stdout, followed by a frame of raw bytes when the answer can be large: a picture, or the
text of a page (JSON, in the frame and not in the line - the line is small and its limit is
fixed, while the frame's is the deployment's own). Standard output and error are pointed at
/dev/null first: nothing a library prints can corrupt a frame or reach a log.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def _limits(cpu_seconds: int, memory_mb: int) -> None:
    if sys.platform == "win32":
        return  # no rlimits on Windows: the parent's wall-clock deadline and kill still apply

    import resource

    os.umask(0o077)
    for name, value in (
        ("RLIMIT_CORE", 0),  # a crash must not leave a dump of someone's pages on disk
        ("RLIMIT_NOFILE", 64),
        ("RLIMIT_CPU", cpu_seconds),
        ("RLIMIT_AS", memory_mb * 1024 * 1024),
    ):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (ValueError, OSError):
            # macOS does not enforce RLIMIT_AS and refuses to set it; Linux enforces all four.
            # The wall-clock deadline and the kill in the parent do not depend on any of them.
            continue


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-seconds", type=int, required=True)
    parser.add_argument("--memory-mb", type=int, required=True)
    args = parser.parse_args(argv)

    out = os.fdopen(os.dup(1), "wb", buffering=0)
    quiet = os.open(os.devnull, os.O_RDWR)
    os.dup2(quiet, 1)
    os.dup2(quiet, 2)
    _limits(args.cpu_seconds, args.memory_mb)

    def reply(
        *, ok: bool, result: Any = None, error: str | None = None, binary: bytes = b""
    ) -> None:
        head: dict[str, Any] = {"ok": ok, "binary": len(binary)}
        head["result" if ok else "error"] = result if ok else error
        out.write(json.dumps(head).encode() + b"\n" + binary)

    from app.core.errors import (
        DocumentDecodeError,
        OcrEngineUnavailableError,
        PdfPasswordProtectedError,
    )
    from app.services.ocr import pdf_wire
    from app.services.ocr.pdf import PdfFile
    from app.services.ocr.types import Box

    pdf: PdfFile | None = None
    for line in sys.stdin.buffer:
        request = json.loads(line)
        op = request["op"]
        try:
            if op == "open":
                pdf = PdfFile(request["path"])
                reply(ok=True, result={"pages": pdf.page_count})
            elif op == "info" and pdf is not None:
                info = pdf.info(int(request["index"]))
                reply(
                    ok=True,
                    result={
                        "width_pt": info.width_pt,
                        "height_pt": info.height_pt,
                        "image_coverage": info.image_coverage,
                    },
                )
            elif op == "native" and pdf is not None:
                page = pdf.native(int(request["index"]), with_words=bool(request["words"]))
                body = {
                    "lines": [pdf_wire.line_to(ln) for ln in page.lines],
                    "visible": page.visible_chars,
                    "boxes": page.boxes_available,
                }
                # In the frame: a page of fourteen thousand words is over a megabyte of JSON,
                # which the header line may not be.
                reply(
                    ok=True,
                    result={"framed": "json"},
                    binary=json.dumps(body, separators=(",", ":")).encode(),
                )
            elif op == "render" and pdf is not None:
                white_out = [Box(*b) for b in request.get("white_out") or []]
                gray = pdf.render_gray(
                    int(request["index"]), int(request["dpi"]), white_out=white_out or None
                )
                reply(ok=True, result={"shape": list(gray.shape)}, binary=gray.tobytes())
            elif op == "close":
                break
            else:
                reply(ok=False, error="failed")
        except PdfPasswordProtectedError:
            reply(ok=False, error="password")
        except DocumentDecodeError:
            reply(ok=False, error="decode")
        except OcrEngineUnavailableError:
            reply(ok=False, error="unavailable")
        except Exception:  # noqa: BLE001 - the type is all the parent is told
            reply(ok=False, error="failed")

    if pdf is not None:
        pdf.close()


if __name__ == "__main__":
    main()
