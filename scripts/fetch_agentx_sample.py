#!/usr/bin/env python3
"""Fetch the first N complete AgentX/Weka traces without the 569 MB download.

The public corpus is 568,864,747 bytes.  This helper uses an HTTP Range request
against the Hugging Face mirror, keeps only complete JSONL lines, and stops
after N complete traces.  Increase ``--max-bytes`` if the sample need is
larger than the default.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

DEFAULT_URL = (
    "https://hf-mirror.com/datasets/semianalysisai/"
    "cc-traces-weka-062126-256k/resolve/main/traces.jsonl"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/agentx_weka_sample.jsonl")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--lines", type=int, default=6)
    parser.add_argument("--max-bytes", type=int, default=16_000_000)
    args = parser.parse_args()

    headers = {
        "Range": f"bytes=0-{args.max_bytes - 1}",
        "User-Agent": "Mozilla/5.0",
    }
    try:
        import requests
    except ImportError:
        request = urllib.request.Request(args.url, headers=headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            status = response.status
            raw = response.read()
    else:
        response = requests.get(args.url, headers=headers, timeout=120)
        status = response.status_code
        raw = response.content
    if status not in (200, 206):
        raise RuntimeError(f"unexpected HTTP status: {status}")

    # Keep complete lines only; the final byte range can end mid-JSON.
    boundaries = raw.rfind(b"\n")
    complete = raw[: boundaries + 1] if boundaries >= 0 else b""
    lines = complete.splitlines(keepends=True)
    selected = lines[: args.lines]
    if len(selected) < args.lines:
        print(
            f"only {len(selected)} complete trace(s) in {len(raw)} bytes; "
            "increase --max-bytes",
            file=sys.stderr,
        )
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"".join(selected))
    print(f"wrote {len(selected)} traces to {output} ({output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
