"""Replay a normalized trace through the prefix-cache reference model."""

from __future__ import annotations

import heapq
from dataclasses import asdict
from typing import Any, Mapping, Sequence

from .cache import CacheConfig, PrefixCache
from .radix_cache import RadixPrefixCache
from .trace import Trace


def _summary_from_cache(
    *,
    policy: str,
    policy_config: Mapping[str, Any],
    capacity_blocks: int,
    block_size: int,
    requests: int,
    prompt_tokens: int,
    hit_tokens: int,
    evictions: int,
    cache_blocks_after: int,
    mode: str,
    cache_scope: str,
    eviction_granularity: str,
    by_model: list[dict[str, Any]],
) -> dict[str, Any]:
    miss_tokens = prompt_tokens - hit_tokens
    return {
        "policy": policy,
        "policy_config": dict(policy_config),
        "capacity_blocks": capacity_blocks,
        "capacity_tokens": capacity_blocks * block_size,
        "block_size": block_size,
        "cache_mode": mode,
        "cache_scope": cache_scope,
        "eviction_granularity": eviction_granularity,
        "requests": requests,
        "prompt_tokens": prompt_tokens,
        "hit_tokens": hit_tokens,
        "miss_tokens": miss_tokens,
        "cache_hit_rate": hit_tokens / prompt_tokens if prompt_tokens else 0.0,
        "evicted_blocks": evictions,
        "cache_blocks_after": cache_blocks_after,
        "by_model": by_model,
    }


def simulate(
    trace: Trace,
    config: CacheConfig,
    *,
    collect_requests: bool = False,
    schedule: str = "serialized",
) -> dict[str, Any]:
    """Run one policy/capacity configuration over the trace.

    Request order is the recorded arrival order, with deterministic tie breaks.
    The default ``serialized`` schedule processes one request completely before
    the next.  The optional ``recorded`` schedule approximates active-request
    pinning: each request protects its prompt blocks from arrival until
    ``arrival + api_time_ms`` while later requests are still processed in
    arrival order.  It does not model runtime queueing, closed-loop rescheduling,
    output-token KV, or subagent parent/join DAG waits.
    """

    if schedule not in {"serialized", "recorded"}:
        raise ValueError("schedule must be 'serialized' or 'recorded'")
    active: list[tuple[float, int, Any, Any]] = []

    def make_cache() -> Any:
        if config.mode == "block":
            return PrefixCache(config)
        if config.mode == "radix":
            return RadixPrefixCache(config)
        raise ValueError(f"unsupported cache mode: {config.mode}")

    caches: dict[str, Any] = {}
    by_model: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    prompt_tokens = 0
    hit_tokens = 0
    request_count = 0

    for request_id, turn in enumerate(trace.ordered_requests(), start=1):
        request_count = request_id
        if schedule == "recorded":
            while active and active[0][0] <= turn.arrival_ms + 1e-6:
                _, _, active_cache, active_turn = heapq.heappop(active)
                active_cache.unpin_blocks(active_turn.input_blocks)
        model_label = turn.model or "<unknown>"
        cache_key = "__global__" if config.cache_scope == "global" else model_label
        cache = caches.get(cache_key)
        if cache is None:
            cache = make_cache()
            caches[cache_key] = cache
        if schedule == "recorded":
            # The in-flight request itself pins its prompt prefix during access.
            cache.pin_blocks(turn.input_blocks)
        result = cache.access(
            turn.input_blocks,
            prompt_tokens=turn.prompt_tokens,
            access_time=float(request_id),
            priority=turn.priority,
        )
        if schedule == "recorded":
            duration_ms = max(0.0, turn.api_time_ms or 0.0)
            end_ms = turn.arrival_ms + duration_ms
            if end_ms > turn.arrival_ms + 1e-6:
                heapq.heappush(active, (end_ms, request_id, cache, turn))
            else:
                cache.unpin_blocks(turn.input_blocks)
        prompt_tokens += turn.prompt_tokens
        hit_tokens += result["hit_tokens"]
        model_stats = by_model.setdefault(
            model_label,
            {"model": model_label, "requests": 0, "prompt_tokens": 0, "hit_tokens": 0},
        )
        model_stats["requests"] += 1
        model_stats["prompt_tokens"] += turn.prompt_tokens
        model_stats["hit_tokens"] += result["hit_tokens"]
        if collect_requests:
            rows.append(
                {
                    "request_id": request_id,
                    "session_id": turn.session_id,
                    "turn_index": turn.turn_index,
                    "model": turn.model,
                    "arrival_ts_ms": turn.arrival_ms,
                    **result,
                }
            )

    if schedule == "recorded":
        while active:
            _, _, active_cache, active_turn = heapq.heappop(active)
            active_cache.unpin_blocks(active_turn.input_blocks)

    summary = _summary_from_cache(
        policy=config.policy,
        policy_config=config.policy_config,
        capacity_blocks=config.capacity_blocks,
        block_size=config.block_size,
        requests=request_count,
        prompt_tokens=prompt_tokens,
        hit_tokens=hit_tokens,
        evictions=sum(cache.evictions for cache in caches.values()),
        cache_blocks_after=sum(cache.total_blocks for cache in caches.values()),
        mode=config.mode,
        cache_scope=config.cache_scope,
        eviction_granularity=config.eviction_granularity,
        by_model=[
            {
                **stats,
                "cache_hit_rate": (
                    stats["hit_tokens"] / stats["prompt_tokens"]
                    if stats["prompt_tokens"]
                    else 0.0
                ),
            }
            for stats in sorted(by_model.values(), key=lambda item: item["model"])
        ],
    )
    summary["schedule"] = schedule
    result: dict[str, Any] = {
        "schedule": schedule,
        "cache": {
            **asdict(config),
            "policy_config": dict(config.policy_config),
        },
        "summary": summary,
    }
    if collect_requests:
        result["requests"] = rows
    return result


def sweep(
    trace: Trace,
    *,
    policies: Sequence[str],
    capacities: Sequence[int],
    policy_configs: Mapping[str, Mapping[str, Any]] | None = None,
    block_size: int | None = None,
    mode: str = "radix",
    cache_scope: str = "per_model",
    eviction_granularity: str = "page",
    collect_requests: bool = False,
    schedule: str = "serialized",
) -> dict[str, Any]:
    """Run the policy x capacity grid."""

    configs = policy_configs or {}
    block = trace.block_size if block_size is None else block_size
    rows: list[dict[str, Any]] = []
    for policy in policies:
        policy_key = policy.lower()
        policy_config = dict(configs.get(policy_key, {}))
        for capacity in capacities:
            config = CacheConfig(
                capacity_blocks=int(capacity),
                block_size=block,
                policy=policy_key,
                policy_config=policy_config,
                mode=mode,
                cache_scope=cache_scope,
                eviction_granularity=eviction_granularity,
            )
            result = simulate(
                trace,
                config,
                collect_requests=collect_requests,
                schedule=schedule,
            )
            rows.append(result["summary"])

    return {
        "trace": {
            "metadata": trace.metadata,
            "requests": len(list(trace.iter_turns())),
            "conversations": len(trace.conversations),
        },
        "grid": {
            "policies": [p.lower() for p in policies],
            "capacities_blocks": [int(c) for c in capacities],
            "block_size": block,
            "cache_mode": mode,
            "cache_scope": cache_scope,
            "eviction_granularity": eviction_granularity,
            "schedule": schedule,
            "policy_configs": {
                key.lower(): dict(value) for key, value in configs.items()
            },
        },
        "rows": rows,
    }
