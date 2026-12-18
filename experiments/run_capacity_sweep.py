#!/usr/bin/env python3
"""Run a reproducible policy x cache-capacity sweep from a JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentic_kvsim import __version__  # noqa: E402
from agentic_kvsim.simulator import sweep  # noqa: E402
from agentic_kvsim.trace import load_trace, load_weka_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/configs/smoke_synthetic.json",
        help="path relative to the project root",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = (PROJECT_ROOT / args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))

    trace_path = (PROJECT_ROOT / config["trace"]).resolve()
    if config.get("trace_format") == "weka-jsonl":
        trace = load_weka_jsonl(trace_path, limit=config.get("trace_limit"))
    else:
        trace = load_trace(trace_path)

    result = sweep(
        trace,
        policies=config["policies"],
        capacities=config["capacities"],
        policy_configs=config.get("policy_configs", {}),
        mode=config.get("cache_mode", "radix"),
        cache_scope=config.get("cache_scope", "per_model"),
        eviction_granularity=config.get("eviction_granularity", "page"),
        collect_requests=bool(config.get("collect_requests", False)),
    )
    result["run"] = {
        "tool": "agentic-kvsim",
        "tool_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config": config,
        "note": (
            "v0 reference simulator; see docs/03-experiment-log.md for known "
            "modeling gaps and calibration status."
        ),
    }
    # The trace metadata contains a local source path; keep the result portable.
    metadata = dict(result["trace"]["metadata"])
    metadata.pop("source_path", None)
    result["trace"]["metadata"] = metadata

    output_path = (PROJECT_ROOT / config["output"]).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"trace: {config['trace']}")
    print(f"requests: {result['trace']['requests']}")
    print(f"wrote: {output_path.relative_to(PROJECT_ROOT)}")
    print(
        f"{'policy':<10} {'capacity_blocks':>15} {'hit_rate':>10} "
        f"{'evicted_blocks':>15}"
    )
    for row in result["rows"]:
        print(
            f"{row['policy']:<10} {row['capacity_blocks']:>15} "
            f"{row['cache_hit_rate']:>10.4f} {row['evicted_blocks']:>15}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
