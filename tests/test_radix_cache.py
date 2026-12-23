from __future__ import annotations

from agentic_kvsim.cache import CacheConfig
from agentic_kvsim.radix_cache import RadixPrefixCache


def make_cache(
    policy: str,
    capacity: int,
    *,
    eviction_granularity: str = "page",
    **config,
) -> RadixPrefixCache:
    return RadixPrefixCache(
        CacheConfig(
            capacity_blocks=capacity,
            block_size=64,
            policy=policy,
            policy_config=config,
            mode="radix",
            eviction_granularity=eviction_granularity,
        )
    )


def access(cache: RadixPrefixCache, blocks: list[int], t: float, priority: int = 0):
    return cache.access(
        blocks,
        prompt_tokens=len(blocks) * 64,
        access_time=t,
        priority=priority,
    )


def test_radix_splits_partial_node_on_match() -> None:
    cache = make_cache("lru", capacity=8)
    assert access(cache, [1, 2, 3, 4], 1)["hit_blocks"] == 0
    assert cache.total_blocks == 4

    split = access(cache, [1, 2, 5], 2)
    assert split["hit_blocks"] == 2
    assert cache.total_blocks == 5

    # The original 3→4 suffix remains reachable as a separate branch.
    replay = access(cache, [1, 2, 3, 4], 3)
    assert replay["hit_blocks"] == 4
    assert cache.total_blocks == 5


def test_short_request_splits_node_but_keeps_original_path() -> None:
    cache = make_cache("lru", capacity=8)
    access(cache, [1, 2, 3, 4], 1)
    short = access(cache, [1, 2], 2)
    assert short["hit_blocks"] == 2
    assert cache.total_blocks == 4
    assert access(cache, [1, 2, 3, 4], 3)["hit_blocks"] == 4


def test_radix_node_eviction_evicts_whole_leaf() -> None:
    cache = make_cache("lru", capacity=6, eviction_granularity="node")
    access(cache, [1, 2, 3, 4], 1)
    access(cache, [5, 6, 7, 8], 2)
    # The old 4-block leaf is no longer present as a 2-block prefix, unlike
    # block-granular LRU.
    assert cache.total_blocks == 4
    result = access(cache, [1, 2, 3, 4], 3)
    assert result["hit_blocks"] == 0
    assert cache.total_blocks == 4


def test_radix_page_eviction_keeps_shared_prefix() -> None:
    cache = RadixPrefixCache(
        CacheConfig(
            capacity_blocks=2,
            block_size=64,
            policy="lru",
            mode="radix",
            eviction_granularity="page",
        )
    )
    first = access(cache, [1, 2, 3], 1)
    assert first["evicted_blocks"] == 1
    assert cache.total_blocks == 2
    assert access(cache, [1, 2], 2)["hit_blocks"] == 2


def test_radix_priority_works_on_leaf_nodes() -> None:
    cache = make_cache("priority", capacity=4)
    access(cache, [1, 2], 1, priority=1)
    access(cache, [3, 4], 2, priority=5)
    access(cache, [5, 6], 3, priority=3)
    assert access(cache, [3, 4], 4, priority=5)["hit_blocks"] == 2
    assert access(cache, [1, 2], 5, priority=1)["hit_blocks"] == 0


def test_count_match_false_does_not_touch_radix_lru() -> None:
    cache = make_cache("lru", capacity=2)
    access(cache, [1], 1)
    access(cache, [2], 2)
    assert cache.matched_requests == 2

    result = cache.access(
        [1],
        prompt_tokens=64,
        access_time=3,
        count_match=False,
    )
    assert result["hit_blocks"] == 1
    assert cache.matched_requests == 2

    access(cache, [3], 4)
    assert access(cache, [1], 5)["hit_blocks"] == 0
