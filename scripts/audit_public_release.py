#!/usr/bin/env python3
"""Guard the public repository against private/raw data and obvious secrets.

Run from the repository root (and in CI before installation).  The check is
advisory for local development but exits non-zero in CI/publication checks.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

FORBIDDEN_PATH = re.compile(
    r"(^|/)(registration|data/raw|data/cache|results/runs|\.venv|build|dist|"
    r"__pycache__)(/|$)|(^|/)\.env(\.|$)|credential|secret",
    re.IGNORECASE,
)
CONTENT_PATTERNS = {
    "personal Windows user path": re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    "local workspace path": re.compile(r"[A-Za-z]:\\harness", re.IGNORECASE),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "API key": re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
    "private key block": re.compile(r"BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY"),
}
MAX_CONTENT_SCAN_BYTES = 100_000_000
SELF_PATH = "scripts/audit_public_release.py"


def tracked_files() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"])
    return [item for item in raw.decode("utf-8").split("\0") if item]


def main() -> int:
    files = tracked_files()
    errors: list[str] = []
    warnings: list[str] = []

    for path in files:
        if FORBIDDEN_PATH.search(path):
            errors.append(f"forbidden tracked path: {path}")

    for path in files:
        if path == SELF_PATH:
            continue
        file_path = Path(path)
        try:
            size = file_path.stat().st_size
        except OSError as exc:
            errors.append(f"cannot stat {path}: {exc}")
            continue
        if size > MAX_CONTENT_SCAN_BYTES:
            warnings.append(f"skipped content scan for large file: {path} ({size} bytes)")
            continue
        try:
            raw = file_path.read_bytes()
        except OSError as exc:
            errors.append(f"cannot read {path}: {exc}")
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="ignore")
        for label, pattern in CONTENT_PATTERNS.items():
            found = pattern.search(text)
            if found:
                line = text.count("\n", 0, found.start()) + 1
                errors.append(f"{label} pattern in {path}:{line}")

    print(f"tracked_files={len(files)}")
    for warning in warnings:
        print(f"WARN {warning}")
    for error in errors:
        print(f"ERROR {error}")
    if errors:
        print(f"public-release audit FAILED with {len(errors)} error(s)")
        return 1
    print("public-release audit passed: no forbidden tracked paths or sensitive patterns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
