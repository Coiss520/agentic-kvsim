#!/usr/bin/env python3
"""One-command, dependency-light minimal demo for Track 3.2.

It runs a small offline simulation, loads the message-format sample, and
recomputes the local error-grid gate from the committed input rows.  Heavy
official CPU HiSim and real-GPU runs are precomputed; this script points to
them instead of requiring Docker, a GPU, raw data, or a tokenizer.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_kvsim.cache import CacheConfig
from agentic_kvsim.error_grid import compute_error_grid, read_error_grid_csv
from agentic_kvsim.simulator import simulate
from agentic_kvsim.trace import load_trace


def main() -> int:
    print("agentic-kvsim minimal demo (repository checkout)")

    print("\n[1/3] tiny offline radix/page simulation")
    trace = load_trace(ROOT / "data" / "fixtures" / "flat_agent_weka.jsonl")
    config = CacheConfig(
        capacity_blocks=16,
        policy="lru",
        mode="radix",
        eviction_granularity="page",
    )
    summary = simulate(trace, config)["summary"]
    print(
        f"requests={summary['requests']} prompt_tokens={summary['prompt_tokens']} "
        f"hit_tokens={summary['hit_tokens']} "
        f"cache_hit_rate={summary['cache_hit_rate']:.6f}"
    )

    print("\n[2/3] load the committed message-format sample")
    sample = load_trace(
        ROOT / "data" / "samples" / "agentx_agentic_trace_sample.json",
        require_cache_keys=False,
    )
    print(
        f"conversations={len(sample.conversations)} "
        f"turns={len(list(sample.iter_turns()))} "
        f"source={sample.metadata.get('source')}"
    )

    print("\n[3/3] recompute the local four-policy error-grid gate")
    rows = read_error_grid_csv(ROOT / "results" / "agentx_40960_error_grid_input.csv")
    gate = compute_error_grid(
        rows,
        required_policies=["lru", "slru", "tlru", "priority"],
        required_capacities_tokens=[65536, 131072, 183360],
    )
    print(
        f"combinations={gate['n_combos']} "
        f"mean_abs_error_pp={gate['mean_abs_error_pp']:.6f} "
        f"max_abs_error_pp={gate['max_abs_error_pp']:.6f} "
        f"pass={gate['pass']} excellent={gate['excellent']}"
    )

    print("\nPrecomputed heavy evidence (not rerun by this script):")
    print("  results/hisim_agentx_40960_policy_grid*.json")
    print("  results/real_server_agentx_40960_grid_manifest.json")
    print("  submissions/error-grid.md")
    print("  results/agentic_trace_sample_official_load.json")
    print("  results/upstream_pr38423_multiturn_simulator_probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
