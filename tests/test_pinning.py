from __future__ import annotations

from agentic_kvsim.cache import CacheConfig, PrefixCache
from agentic_kvsim.radix_cache import RadixPrefixCache
from agentic_kvsim.simulator import simulate, sweep
from agentic_kvsim.trace import Trace, Turn


def _radix(capacity: int, *, granularity: str = "page") -> RadixPrefixCache:
    return RadixPrefixCache(
        CacheConfig(
            capacity_blocks=capacity,
            block_size=64,
            policy="lru",
            mode="radix",
            eviction_granularity=granularity,
        )
    )


def _block(capacity: int) -> PrefixCache:
    return PrefixCache(
        CacheConfig(
            capacity_blocks=capacity,
            block_size=64,
            policy="lru",
            mode="block",
        )
    )


def _access(cache, blocks: list[int], t: float) -> dict[str, int]:
    return cache.access(
        blocks,
        prompt_tokens=len(blocks) * 64,
        access_time=t,
    )


def test_radix_page_pinning_skips_pinned_leaf() -> None:
    cache = _radix(3)
    _access(cache, [1, 2], 1)
    cache.pin_blocks([1, 2])
    _access(cache, [3], 2)
    _access(cache, [4], 3)

    assert cache.total_blocks == 3
    assert cache.pinned_blocks == 2
    assert _access(cache, [1, 2], 4)["hit_blocks"] == 2

    cache.unpin_blocks([1, 2])
    assert cache.pinned_blocks == 0


def test_radix_node_pinning_skips_whole_pinned_leaf() -> None:
    cache = _radix(3, granularity="node")
    _access(cache, [1, 2], 1)
    cache.pin_blocks([1, 2])
    _access(cache, [3], 2)
    _access(cache, [4], 3)

    assert cache.total_blocks == 3
    assert _access(cache, [1, 2], 4)["hit_blocks"] == 2


def test_block_cache_pinning_skips_pinned_leaf() -> None:
    cache = _block(3)
    _access(cache, [1, 2], 1)
    cache.pin_blocks([1, 2])
    _access(cache, [3], 2)
    _access(cache, [4], 3)

    assert cache.total_blocks == 3
    assert _access(cache, [1, 2], 4)["hit_blocks"] == 2


def test_recorded_schedule_pins_active_prompt_blocks() -> None:
    turns = (
        Turn("s", 0, (1, 2), 128, arrival_ms=0.0, api_time_ms=1000.0),
        Turn("s", 1, (3,), 64, arrival_ms=100.0, api_time_ms=100.0),
        Turn("s", 2, (4,), 64, arrival_ms=300.0, api_time_ms=100.0),
        Turn("s", 3, (1, 2), 128, arrival_ms=400.0, api_time_ms=100.0),
    )
    trace = Trace({"block_size": 64}, (turns,))
    config = CacheConfig(
        capacity_blocks=3,
        block_size=64,
        policy="lru",
        mode="radix",
        eviction_granularity="page",
    )

    serialized = simulate(trace, config)
    recorded = simulate(trace, config, schedule="recorded")

    assert serialized["summary"]["hit_tokens"] == 64
    assert recorded["summary"]["hit_tokens"] == 128
    assert serialized["schedule"] == "serialized"
    assert recorded["schedule"] == "recorded"
    assert recorded["summary"]["schedule"] == "recorded"

    grid = sweep(
        trace,
        policies=["lru"],
        capacities=[3],
        schedule="recorded",
    )
    assert grid["grid"]["schedule"] == "recorded"
    assert grid["rows"][0]["schedule"] == "recorded"
    assert grid["rows"][0]["hit_tokens"] == 128
