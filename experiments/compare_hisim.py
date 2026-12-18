"""Compare our block-level simulation with one or more official HiSim runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentic_kvsim import CacheConfig, simulate
from agentic_kvsim.trace import load_trace


def _official_spec(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, path = value.split("=", 1)
        return label, Path(path)
    path = Path(value)
    return path.parent.name or path.stem, path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flat-trace", required=True)
    parser.add_argument(
        "--official",
        action="append",
        required=True,
        help="label=path/to/metrics.json (repeatable)",
    )
    parser.add_argument("--capacity-blocks", type=int, required=True)
    parser.add_argument("--policy", default="lru")
    parser.add_argument("--policy-config", default=None, help="JSON object")
    parser.add_argument("--mode", choices=("block", "radix"), default="radix")
    parser.add_argument(
        "--eviction-granularity",
        choices=("node", "page"),
        default="page",
    )
    parser.add_argument(
        "--cache-scope",
        choices=("global", "per_model"),
        default="global",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    trace = load_trace(args.flat_trace)
    policy_config = json.loads(args.policy_config) if args.policy_config else {}
    result = simulate(
        trace,
        CacheConfig(
            capacity_blocks=args.capacity_blocks,
            block_size=trace.block_size,
            policy=args.policy,
            policy_config=policy_config,
            mode=args.mode,
            cache_scope=args.cache_scope,
            eviction_granularity=args.eviction_granularity,
        ),
    )
    summary = result["summary"]
    official: list[dict[str, Any]] = []
    for spec in args.official:
        label, path = _official_spec(spec)
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if int(metrics.get("num_requests", 0)) != summary["requests"]:
            raise ValueError(
                f"{path}: official num_requests={metrics.get('num_requests')} "
                f"!= simulated requests={summary['requests']}"
            )
        if int(metrics.get("total_input", 0)) != summary["prompt_tokens"]:
            raise ValueError(
                f"{path}: official total_input={metrics.get('total_input')} "
                f"!= simulated prompt_tokens={summary['prompt_tokens']}"
            )
        official_ratio = float(metrics["prefix_cache_reused_ratio"])
        diff_pp = (summary["cache_hit_rate"] - official_ratio) * 100.0
        official.append(
            {
                "label": label,
                "metrics_file": str(path),
                "prefix_cache_reused_ratio": official_ratio,
                "total_input": int(metrics["total_input"]),
                "difference_pp": diff_pp,
                "max_concurrent_requests": metrics.get("max_concurrent_requests"),
            }
        )

    output = {
        "flat_trace": args.flat_trace,
        "custom": {
            "capacity_blocks": args.capacity_blocks,
            "capacity_tokens": args.capacity_blocks * trace.block_size,
            "block_size": trace.block_size,
            "policy": args.policy,
            "policy_config": policy_config,
            "mode": args.mode,
            "cache_scope": args.cache_scope,
            "eviction_granularity": args.eviction_granularity,
            "summary": summary,
        },
        "official": official,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for row in official:
        print(
            f"{row['label']}: custom={summary['cache_hit_rate']:.9f} "
            f"official={row['prefix_cache_reused_ratio']:.9f} "
            f"diff={row['difference_pp']:+.4f}pp"
        )
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
