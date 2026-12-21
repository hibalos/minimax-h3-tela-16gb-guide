#!/usr/bin/env python3
"""Minimal zero-dependency client for persistent `tela serve`.

Waits for GET /readyz, sends a synchronous POST /render request (matching the
verified benchmark schema with `--allow-legacy-render`), prints elapsed time,
and optionally invokes POST /free to release GPU VRAM.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 600.0) -> tuple[int, str]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def wait_ready(base_url: str, timeout_sec: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            code, _ = http_json(f"{base_url}/readyz", timeout=5.0)
            if code == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_sec}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a Ref2VA render request to `tela serve`.")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Base URL of tela serve")
    parser.add_argument("--prompt-file", help="Path to UTF-8 prompt text file")
    parser.add_argument("--ref", action="append", default=[], help="Reference image path (repeat for multiple)")
    parser.add_argument("--ref-mp", default="0.42mp", help="Reference resolution budget (default: 0.42mp)")
    parser.add_argument("--out", help="Absolute output .mp4 path")
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=124, help="124 (~5.17s) or 243 (~10.1s)")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--sampler", default="euler")
    parser.add_argument("--shift", default="12/3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--free-after", action="store_true", help="Call POST /free after render completes")
    parser.add_argument("--free-only", action="store_true", help="Only call POST /free to release VRAM")
    args = parser.parse_args()

    base = args.url.rstrip("/")

    if args.free_only:
        code, body = http_json(f"{base}/free", method="POST", payload={}, timeout=30.0)
        print(f"POST /free -> HTTP {code}: {body.strip()}")
        return 0

    if not args.prompt_file or not args.out or not args.ref:
        parser.error("--prompt-file, --out, and at least one --ref are required unless --free-only is set.")

    wait_ready(base)

    prompt_text = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    refs = [f"{Path(r).resolve()}:{args.ref_mp}" for r in args.ref]

    payload = {
        "prompt": prompt_text,
        "out": str(out_path),
        "refs": refs,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "size": f"{args.width}x{args.height}",
        "options": [
            f"steps={args.steps}",
            f"cfg={args.cfg}",
            f"sampler={args.sampler}",
            f"shift={args.shift}",
            "audio=generate",
        ],
        "seed": args.seed,
    }

    print(f"POST {base}/render -> {out_path} ({args.width}x{args.height}, {args.frames}f, seed={args.seed})")
    t0 = time.perf_counter()
    code, body = http_json(f"{base}/render", method="POST", payload=payload, timeout=900.0)
    elapsed = time.perf_counter() - t0
    print(f"HTTP {code} in {elapsed:.2f}s")
    if body.strip():
        print(body.strip()[:400])

    if args.free_after:
        fcode, fbody = http_json(f"{base}/free", method="POST", payload={}, timeout=30.0)
        print(f"POST /free -> HTTP {fcode}: {fbody.strip()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
