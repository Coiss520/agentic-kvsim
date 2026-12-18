from __future__ import annotations

from pathlib import Path

from agentic_kvsim.cache import CacheConfig
from agentic_kvsim.simulator import simulate, sweep
from agentic_kvsim.trace import Trace, Turn, load_trace

ROOT = Path(__file__).resolve().parents[1]


def test_simulation_smoke() -> None:
    trace = load_trace(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    result = simulate(
        trace,
        CacheConfig(capacity_blocks=4096, block_size=64, policy="lru"),
    )
    summary = result["summary"]
    assert summary["requests"] == 13
    assert summary["prompt_tokens"] == trace.total_prompt_tokens
    assert 0.0 <= summary["cache_hit_rate"] <= 1.0
    assert summary["evicted_blocks"] == 0


def test_capacity_sweep_is_deterministic_and_responds_to_pressure() -> None:
    trace = load_trace(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    big = simulate(
        trace,
        CacheConfig(capacity_blocks=4096, block_size=64, policy="lru"),
    )["summary"]
    small = simulate(
        trace,
        CacheConfig(capacity_blocks=2, block_size=64, policy="lru"),
    )["summary"]
    assert small["cache_hit_rate"] <= big["cache_hit_rate"]
    assert small["evicted_blocks"] > 0

    grid = sweep(
        trace,
        policies=["lru", "slru"],
        capacities=[2, 4096],
        policy_configs={},
    )
    assert len(grid["rows"]) == 4
    assert grid["rows"] == sweep(
        trace,
        policies=["lru", "slru"],
        capacities=[2, 4096],
        policy_configs={},
    )["rows"]


def test_cache_mode_is_wired_through_simulation() -> None:
    trace = load_trace(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    block = simulate(
        trace,
        CacheConfig(capacity_blocks=8, block_size=64, policy="lru", mode="block"),
    )
    radix = simulate(
        trace,
        CacheConfig(capacity_blocks=8, block_size=64, policy="lru", mode="radix"),
    )
    assert block["cache"]["mode"] == "block"
    assert radix["cache"]["mode"] == "radix"
    assert block["summary"]["cache_mode"] == "block"
    assert radix["summary"]["cache_mode"] == "radix"


def test_eviction_granularity_is_wired_through_simulation() -> None:
    trace = load_trace(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    result = simulate(
        trace,
        CacheConfig(
            capacity_blocks=8,
            block_size=64,
            policy="lru",
            mode="radix",
            eviction_granularity="page",
        ),
    )
    assert result["cache"]["eviction_granularity"] == "page"
    assert result["summary"]["eviction_granularity"] == "page"


def test_per_model_cache_scope_isolates_models() -> None:
    first = Turn(
        "s1",
        0,
        (1, 2),
        128,
        arrival_ms=0.0,
        model="model-a",
    )
    second = Turn(
        "s1",
        1,
        (1, 2),
        128,
        arrival_ms=1.0,
        model="model-b",
    )
    trace = Trace({"block_size": 64}, ((first, second),))
    per_model = simulate(
        trace,
        CacheConfig(
            capacity_blocks=2,
            policy="lru",
            mode="radix",
            cache_scope="per_model",
        ),
        collect_requests=True,
    )
    shared = simulate(
        trace,
        CacheConfig(
            capacity_blocks=2,
            policy="lru",
            mode="radix",
            cache_scope="global",
        ),
        collect_requests=True,
    )
    assert per_model["requests"][1]["hit_blocks"] == 0
    assert shared["requests"][1]["hit_blocks"] == 2
    assert per_model["summary"]["by_model"][1]["model"] == "model-b"
    assert per_model["summary"]["cache_scope"] == "per_model"
