#!/usr/bin/env python3
"""Download and checksum the full AgentX/Weka 256k trace corpus.

This is deliberately separate from the six-trace sample helper.  The full file
is 568,864,747 bytes; it is streamed to a temporary file and verified before it
replaces the destination.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

DEFAULT_URL = (
    "https://hf-mirror.com/datasets/semianalysisai/"
    "cc-traces-weka-062126-256k/resolve/main/traces.jsonl"
)
DEFAULT_SIZE = 568_864_747
DEFAULT_SHA256 = (
    "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
)
REPORT_EVERY = 64 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="data/raw/agentx_weka_full.jsonl",
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--expected-sha256", default=DEFAULT_SHA256)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and not args.force:
        actual_size = output.stat().st_size
        actual_sha = _sha256(output) if not args.skip_verify else None
        if actual_size == DEFAULT_SIZE and (
            args.skip_verify or actual_sha == args.expected_sha256
        ):
            print(f"already present and verified: {output} ({actual_size} bytes)")
            return 0
        raise SystemExit(
            f"{output} exists but does not match the expected corpus "
            f"(size={actual_size}); use --force to replace"
        )

    try:
        import requests
    except ImportError:
        print("requests is required: python -m pip install -e '.[data]'", file=sys.stderr)
        return 2

    temporary = output.with_name(output.name + ".part")
    started = time.monotonic()
    written = 0
    next_report = REPORT_EVERY
    hasher = hashlib.sha256()
    try:
        with requests.get(args.url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    hasher.update(chunk)
                    written += len(chunk)
                    if written >= next_report:
                        elapsed = max(time.monotonic() - started, 1e-6)
                        print(
                            f"{written / 1e6:.1f} MB "
                            f"({written / elapsed / 1e6:.1f} MB/s)",
                            flush=True,
                        )
                        next_report += REPORT_EVERY
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        print(f"download failed: {exc}", file=sys.stderr)
        return 1

    if written != DEFAULT_SIZE:
        temporary.unlink(missing_ok=True)
        print(
            f"size mismatch: got {written} bytes, expected {DEFAULT_SIZE}",
            file=sys.stderr,
        )
        return 1
    digest = hasher.hexdigest()
    if not args.skip_verify and digest != args.expected_sha256:
        temporary.unlink(missing_ok=True)
        print(
            f"sha256 mismatch: got {digest}, expected {args.expected_sha256}",
            file=sys.stderr,
        )
        return 1
    temporary.replace(output)
    elapsed = time.monotonic() - started
    print(
        f"wrote {output} ({written} bytes, sha256={digest}, {elapsed:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
