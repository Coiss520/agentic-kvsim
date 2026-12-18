#!/usr/bin/env python3
"""Diagnostic: count block reuse without enforcing prefix order.

The AgentX summary's "cached" percentage is commonly read as any previously
seen block.  A real radix cache only gets a hit on a *prefix* of the current
prompt.  This script quantifies the gap so a simulator is not accidentally
calibrated against the wrong metric.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentic_kvsim.trace import load_trace  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    trace = load_trace(PROJECT_ROOT / args.trace)
    block_size = trace.block_size
    seen: set[int] = set()
    total_blocks = 0
    repeated_blocks = 0
    for turn in trace.ordered_requests():
        total_blocks += len(turn.input_blocks)
        for block in turn.input_blocks:
            if block in seen:
                repeated_blocks += 1
            else:
                seen.add(block)

    payload = {
        "trace": str(args.trace),
        "requests": len(list(trace.iter_turns())),
        "block_size": block_size,
        "total_prompt_blocks": total_blocks,
        "unique_blocks": len(seen),
        "any_block_reuse_rate": (
            repeated_blocks / total_blocks if total_blocks else 0.0
        ),
        "note": (
            "Diagnostic only. A real prefix cache cannot hit a block just "
            "because it appeared in an earlier non-prefix position."
        ),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        out = PROJECT_ROOT / args.output
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out.relative_to(PROJECT_ROOT)}")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
