from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_kvsim.cache import CacheConfig, PrefixCache
from agentic_kvsim.policies import TLRUPolicy


def make_cache(policy: str, capacity: int, **config) -> PrefixCache:
    return PrefixCache(
        CacheConfig(
            capacity_blocks=capacity,
            block_size=64,
            policy=policy,
            policy_config=config,
        )
    )


def access(cache: PrefixCache, blocks: list[int], t: float, priority: int = 0):
    return cache.access(
        blocks,
        prompt_tokens=len(blocks) * 64,
        access_time=t,
        priority=priority,
    )


def test_lru_evicts_leaf_and_preserves_prefix_path() -> None:
    cache = make_cache("lru", capacity=3)
    access(cache, [1, 2, 3], 1)
    assert cache.total_blocks == 3

    result = access(cache, [1, 4], 2)
    assert result["hit_blocks"] == 1
    assert cache.total_blocks == 3

    # Node 3 was the LRU leaf and got evicted; node 2 is now a leaf and is
    # still a prefix of the original branch.
    result = access(cache, [1, 2, 3], 3)
    assert result["hit_blocks"] == 2
    assert cache.total_blocks == 3


def test_lru_exact_match_counts_whole_prefix() -> None:
    cache = make_cache("lru", capacity=8)
    access(cache, [1, 2, 3], 1)
    result = access(cache, [1, 2], 2)
    assert result["hit_blocks"] == 2
    assert result["hit_tokens"] == 128
    assert result["miss_tokens"] == 0


def test_slru_protects_reused_prefix_from_probationary_peer() -> None:
    cache = make_cache("slru", capacity=2, protected_threshold=2)
    access(cache, [1], 1)
    access(cache, [2], 2)
    access(cache, [1], 3)  # node 1 now hit_count == 2 -> protected
    access(cache, [3], 4)  # evicts node 2, the probationary LRU leaf
    assert access(cache, [1], 5)["hit_blocks"] == 1


def test_priority_evicts_lowest_priority_first() -> None:
    cache = make_cache("priority", capacity=2)
    access(cache, [1], 1, priority=1)
    access(cache, [2], 2, priority=5)
    access(cache, [3], 3, priority=3)
    assert access(cache, [2], 4, priority=5)["hit_blocks"] == 1
    assert access(cache, [1], 5, priority=1)["hit_blocks"] == 0


def test_tlru_score_uses_history_budget() -> None:
    policy = TLRUPolicy(threshold=256, next_prompt_estimate=64)
    node = SimpleNamespace(
        token_len=64,
        depth_tokens=320,
        history_tokens=320,
        last_access=1.0,
    )
    assert policy.is_tel_safe(node) is True
    node.depth_tokens = 128
    assert policy.is_tel_safe(node) is False


def test_tlru_drains_tail_before_protected_prefix() -> None:
    cache = make_cache(
        "tlru",
        capacity=2,
        threshold=256,
        next_prompt_estimate=64,
    )
    for t, blocks in enumerate(
        ([1], [1, 2], [1, 2, 3], [1, 2, 3, 4]),
        start=1,
    ):
        access(cache, blocks, t)
    assert cache.total_blocks == 2
    # The last two blocks of the 4-block conversation were TEL-safe and got
    # drained first; the two-block prefix remains.
    assert access(cache, [1, 2], 5)["hit_blocks"] == 2


def test_invalid_configs_are_rejected() -> None:
    with pytest.raises(ValueError):
        make_cache("tlru", capacity=2, threshold=128, next_prompt_estimate=128)
    with pytest.raises(ValueError):
        make_cache("slru", capacity=2, protected_threshold=0)
    with pytest.raises(ValueError):
        CacheConfig(
            capacity_blocks=2,
            block_size=64,
            eviction_granularity="page-ish",
        )


def test_count_match_false_does_not_touch_lru_or_match_count() -> None:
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

    # The non-counting access must not refresh node 1's LRU timestamp, so the
    # next insertion evicts node 1 rather than node 2.
    access(cache, [3], 4)
    assert access(cache, [1], 5)["hit_blocks"] == 0
