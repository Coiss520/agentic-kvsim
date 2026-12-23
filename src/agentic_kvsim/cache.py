"""A deterministic, leaf-only prefix cache for offline KV-cache simulation.

The v0 model deliberately uses one node per 64-token block.  It reproduces the
important server-side mechanics that a naive LRU counter misses:

* prefix matches are tree paths, not independent block lookups;
* eviction only removes leaves, so a cached prefix cannot survive through a
  missing child;
* new nodes start at hit_count=1 after their first request; later matches
  increment matched nodes (SGLang's insert-side hit accounting);
* eviction scores follow SGLang's public policy semantics.

It supports block pinning for the optional recorded active-request schedule.
It does not yet model SGLang's full request locks/admission, chunked prefill,
page-level partial blocks, output-token insertion, or multi-model cache pools.
Those are explicit calibration tasks in the execution plan.
"""

from __future__ import annotations

import heapq
import sys
from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping, Sequence

from .policies import EvictionPolicy, make_policy


class TreeNode:
    __slots__ = (
        "key",
        "parent",
        "children",
        "depth_blocks",
        "depth_tokens",
        "token_len",
        "last_access",
        "serial",
        "hit_count",
        "priority",
        "history_tokens",
        "version",
        "alive",
    )

    def __init__(
        self,
        *,
        key: Hashable | None,
        parent: "TreeNode | None",
        token_len: int,
        depth_tokens: int,
        serial: int,
        priority: int = 0,
    ) -> None:
        self.key = key
        self.parent = parent
        self.children: dict[Hashable, TreeNode] = {}
        self.depth_blocks = parent.depth_blocks + 1 if parent is not None else 0
        self.depth_tokens = depth_tokens
        self.token_len = token_len
        self.last_access = 0.0
        self.serial = serial
        self.hit_count = 0
        self.priority = priority
        self.history_tokens = depth_tokens
        self.version = 0
        self.alive = True

    @property
    def is_leaf(self) -> bool:
        return not self.children


@dataclass(frozen=True)
class CacheConfig:
    capacity_blocks: int
    block_size: int = 64
    policy: str = "lru"
    policy_config: Mapping[str, Any] = field(default_factory=dict)
    mode: str = "radix"
    cache_scope: str = "per_model"
    eviction_granularity: str = "page"

    def __post_init__(self) -> None:
        if self.capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be > 0")
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if self.mode not in {"block", "radix"}:
            raise ValueError("mode must be 'block' or 'radix'")
        if self.cache_scope not in {"global", "per_model"}:
            raise ValueError("cache_scope must be 'global' or 'per_model'")
        if self.eviction_granularity not in {"node", "page"}:
            raise ValueError("eviction_granularity must be 'node' or 'page'")

    @property
    def capacity_tokens(self) -> int:
        return self.capacity_blocks * self.block_size


class PrefixCache:
    """A leaf-only radix cache keyed by fixed-size KV blocks."""

    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self.policy: EvictionPolicy = make_policy(
            config.policy, config.policy_config
        )
        self._heap: list[tuple[Any, int, int, TreeNode]] = []
        self._serial = 0
        self._total_blocks = 0
        self._evictions = 0
        self._matches = 0
        self._pinned: dict[Hashable, int] = {}
        self._root = TreeNode(
            key=None,
            parent=None,
            token_len=0,
            depth_tokens=0,
            serial=0,
            priority=-sys.maxsize,
        )
        self._root.alive = True

    @property
    def total_blocks(self) -> int:
        return self._total_blocks

    @property
    def evictions(self) -> int:
        return self._evictions

    @property
    def matched_requests(self) -> int:
        return self._matches

    @property
    def pinned_blocks(self) -> int:
        return len(self._pinned)

    def pin_blocks(self, block_ids: Sequence[Hashable]) -> None:
        """Protect active-request blocks from eviction until unpinned."""

        for key in block_ids:
            self._pinned[key] = self._pinned.get(key, 0) + 1

    def unpin_blocks(self, block_ids: Sequence[Hashable]) -> None:
        for key in block_ids:
            count = self._pinned.get(key, 0)
            if count <= 1:
                self._pinned.pop(key, None)
            else:
                self._pinned[key] = count - 1

    def _next_serial(self) -> int:
        self._serial += 1
        return self._serial

    def _invalidate_leaf_entry(self, node: TreeNode) -> None:
        node.version += 1

    def _push_leaf(self, node: TreeNode) -> None:
        if node is self._root or not node.alive or node.children:
            return
        node.version += 1
        heapq.heappush(
            self._heap,
            (self.policy.score(node), node.serial, node.version, node),
        )

    def _new_node(
        self,
        *,
        key: Hashable,
        parent: TreeNode,
        token_len: int,
        priority: int,
        access_time: float,
        prompt_tokens: int,
    ) -> TreeNode:
        node = TreeNode(
            key=key,
            parent=parent,
            token_len=token_len,
            depth_tokens=parent.depth_tokens + token_len,
            serial=self._next_serial(),
            priority=priority,
        )
        node.last_access = access_time
        node.history_tokens = max(prompt_tokens, parent.history_tokens)
        # SGLang's v1.0 test asserts every prompt/decode node has hit_count=1
        # after the first request; later matches can raise it further.
        node.hit_count = 1
        return node

    def _delete_leaf(self, node: TreeNode) -> None:
        parent = node.parent
        if parent is None:
            raise RuntimeError("the root is not evictable")
        del parent.children[node.key]  # type: ignore[index]
        node.alive = False
        node.version += 1
        self._total_blocks -= 1
        self._evictions += 1
        if parent is not self._root and not parent.children:
            self._push_leaf(parent)

    def _evict_to_capacity(self) -> int:
        evicted_at_start = self._evictions
        while self._total_blocks > self.config.capacity_blocks:
            node: TreeNode | None = None
            deferred: list[tuple[Any, int, int, TreeNode]] = []
            while self._heap:
                entry = heapq.heappop(self._heap)
                _score, _serial, version, candidate = entry
                if (
                    candidate.alive
                    and candidate.parent is not None
                    and not candidate.children
                    and candidate.version == version
                ):
                    if candidate.key in self._pinned:
                        deferred.append(entry)
                        continue
                    node = candidate
                    break
            for entry in deferred:
                heapq.heappush(self._heap, entry)
            if node is None:
                raise RuntimeError(
                    "cache is over capacity but every evictable leaf is "
                    "pinned by an active request"
                )
            self._delete_leaf(node)
        return self._evictions - evicted_at_start

    def access(
        self,
        block_ids: Sequence[Hashable],
        *,
        prompt_tokens: int,
        access_time: float,
        priority: int = 0,
        count_match: bool = True,
    ) -> dict[str, int]:
        """Match a prompt, insert its missing suffix, and reclaim to capacity.

        ``access_time`` is a monotonically increasing logical timestamp supplied
        by the simulator.  Wall-clock gaps are not needed by the current policy
        set; the ordering of requests is what matters for LRU-style eviction.

        ``count_match=False`` is used when inserting prompt and generated
        output pages for the same request: it still inserts missing pages and
        evicts to capacity, but does not touch matched-node hit counters or
        count another request match.
        """

        if prompt_tokens < 0:
            raise ValueError("prompt_tokens must be >= 0")
        if not block_ids:
            if count_match:
                self._matches += 1
            return {
                "hit_blocks": 0,
                "hit_tokens": 0,
                "miss_tokens": prompt_tokens,
                "evicted_blocks": 0,
                "cached_blocks": self._total_blocks,
            }

        node = self._root
        matched_path: list[TreeNode] = []
        hit_blocks = 0
        for key in block_ids:
            child = node.children.get(key)
            if child is None:
                break
            node = child
            matched_path.append(node)
            hit_blocks += 1

        if count_match:
            # Touch matched nodes.  Only leaves can be candidates; the
            # endpoint is handled after the suffix is inserted.
            for matched in matched_path:
                matched.last_access = access_time
                matched.hit_count += 1
                matched.priority = max(matched.priority, priority)
                matched.history_tokens = max(matched.history_tokens, prompt_tokens)

        parent = node if matched_path else self._root
        suffix = block_ids[hit_blocks:]
        if suffix:
            if parent is not self._root:
                # The parent was a leaf and is about to become internal.
                self._invalidate_leaf_entry(parent)
            for key in suffix:
                child = self._new_node(
                    key=key,
                    parent=parent,
                    token_len=self.config.block_size,
                    priority=priority,
                    access_time=access_time,
                    prompt_tokens=prompt_tokens,
                )
                parent.children[key] = child
                self._total_blocks += 1
                parent = child
            self._push_leaf(parent)
        elif matched_path:
            # Exact prefix match; the endpoint may still be a leaf.
            self._push_leaf(matched_path[-1])

        evicted = self._evict_to_capacity()
        hit_tokens = min(hit_blocks * self.config.block_size, prompt_tokens)
        if count_match:
            self._matches += 1
        return {
            "hit_blocks": hit_blocks,
            "hit_tokens": hit_tokens,
            "miss_tokens": prompt_tokens - hit_tokens,
            "evicted_blocks": evicted,
            "cached_blocks": self._total_blocks,
        }

    def reset(self) -> None:
        self.__init__(self.config)
