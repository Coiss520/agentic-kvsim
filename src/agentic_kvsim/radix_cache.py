"""Variable-length radix-node KV cache (SGLang RadixCache-style).

The original v0 cache in :mod:`agentic_kvsim.cache` stores one 64-token block
per node.  SGLang's real ``RadixCache`` instead stores variable-length
``RadixKey`` sequences and splits a node when a request matches only part of
its key.  This module implements that second, more faithful mode at block
granularity.

It supports active-request block pinning when the simulator runs its optional
recorded schedule.  It is still a research reference: full SGLang request
locks/admission, chunked prefill, output-token insertion and per-model pools
are not implemented yet.  Keep both modes available until the official
acceptance granularity is confirmed.
"""

from __future__ import annotations

import heapq
import sys
from typing import Hashable, Sequence

from .cache import CacheConfig
from .policies import EvictionPolicy, make_policy


class RadixNode:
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
        key: tuple[Hashable, ...],
        parent: "RadixNode | None",
        token_len: int,
        parent_depth_blocks: int,
        parent_depth_tokens: int,
        serial: int,
        priority: int = 0,
    ) -> None:
        self.key = key
        self.parent = parent
        self.children: dict[Hashable, RadixNode] = {}
        self.depth_blocks = parent_depth_blocks + len(key)
        self.depth_tokens = parent_depth_tokens + token_len
        self.token_len = token_len
        self.last_access = 0.0
        self.serial = serial
        self.hit_count = 0
        self.priority = priority
        self.history_tokens = self.depth_tokens
        self.version = 0
        self.alive = True

    @property
    def is_leaf(self) -> bool:
        return not self.children


class RadixPrefixCache:
    """Leaf-only radix cache with variable-length node keys."""

    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self.policy: EvictionPolicy = make_policy(
            config.policy, config.policy_config
        )
        self._heap: list[tuple[object, int, int, RadixNode]] = []
        self._serial = 0
        self._total_blocks = 0
        self._evictions = 0
        self._matches = 0
        self._pinned: dict[Hashable, int] = {}
        self._root = RadixNode(
            key=(),
            parent=None,
            token_len=0,
            parent_depth_blocks=0,
            parent_depth_tokens=0,
            serial=0,
            priority=-sys.maxsize,
        )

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

        for block in block_ids:
            self._pinned[block] = self._pinned.get(block, 0) + 1

    def unpin_blocks(self, block_ids: Sequence[Hashable]) -> None:
        for block in block_ids:
            count = self._pinned.get(block, 0)
            if count <= 1:
                self._pinned.pop(block, None)
            else:
                self._pinned[block] = count - 1

    def _next_serial(self) -> int:
        self._serial += 1
        return self._serial

    def _invalidate_leaf_entry(self, node: RadixNode) -> None:
        node.version += 1

    def _push_leaf(self, node: RadixNode) -> None:
        if node is self._root or not node.alive or node.children:
            return
        node.version += 1
        heapq.heappush(
            self._heap,
            (self.policy.score(node), node.serial, node.version, node),
        )

    def _new_node(
        self,
        key: tuple[Hashable, ...],
        parent: RadixNode,
        *,
        access_time: float,
        priority: int,
        prompt_tokens: int,
    ) -> RadixNode:
        node = RadixNode(
            key=key,
            parent=parent,
            token_len=len(key) * self.config.block_size,
            parent_depth_blocks=parent.depth_blocks,
            parent_depth_tokens=parent.depth_tokens,
            serial=self._next_serial(),
            priority=priority,
        )
        node.last_access = access_time
        node.history_tokens = max(prompt_tokens, parent.history_tokens)
        # After the inserting request, each new prompt/decode node has
        # hit_count=1 (the official v1.0 scripted test asserts this).
        node.hit_count = 1
        return node

    def _split_node(
        self,
        parent: RadixNode,
        child: RadixNode,
        prefix_len: int,
        *,
        access_time: float,
        prompt_tokens: int,
    ) -> RadixNode:
        """Split ``child`` at ``prefix_len`` blocks and return the new prefix."""

        if not 0 < prefix_len < len(child.key):
            raise ValueError("prefix_len must split the child key")

        prefix_key = child.key[:prefix_len]
        suffix_key = child.key[prefix_len:]
        prefix = RadixNode(
            key=prefix_key,
            parent=parent,
            token_len=len(prefix_key) * self.config.block_size,
            parent_depth_blocks=parent.depth_blocks,
            parent_depth_tokens=parent.depth_tokens,
            serial=self._next_serial(),
            priority=child.priority,
        )
        prefix.hit_count = child.hit_count
        prefix.last_access = access_time
        prefix.history_tokens = max(child.history_tokens, prompt_tokens)

        child.key = suffix_key
        child.parent = prefix
        child.token_len = len(suffix_key) * self.config.block_size
        child.depth_blocks = prefix.depth_blocks + len(suffix_key)
        child.depth_tokens = prefix.depth_tokens + child.token_len
        preexisting_leaf = child.is_leaf
        child.last_access = access_time

        prefix.children = {suffix_key[0]: child}
        parent.children[prefix_key[0]] = prefix

        if preexisting_leaf:
            # The split shortened the child's key and changed its depth; its
            # old heap entry is stale.
            self._push_leaf(child)
        return prefix

    def _delete_leaf(self, node: RadixNode) -> None:
        parent = node.parent
        if parent is None:
            raise RuntimeError("the root is not evictable")
        first = node.key[0]
        evicted_blocks = len(node.key)
        del parent.children[first]
        node.alive = False
        node.version += 1
        self._total_blocks -= evicted_blocks
        self._evictions += evicted_blocks
        if parent is not self._root and not parent.children:
            self._push_leaf(parent)

    def _evict_leaf_page(self, node: RadixNode) -> None:
        """Evict one trailing block from a leaf, keeping its shared prefix."""

        parent = node.parent
        if parent is None:
            raise RuntimeError("the root is not evictable")
        if len(node.key) == 1:
            self._delete_leaf(node)
            return
        new_key = node.key[:-1]
        node.key = new_key
        node.token_len = len(new_key) * self.config.block_size
        node.depth_blocks = parent.depth_blocks + len(new_key)
        node.depth_tokens = parent.depth_tokens + node.token_len
        self._total_blocks -= 1
        self._evictions += 1
        # The shortened node is still a leaf but its score/depth changed.
        self._push_leaf(node)

    def _evict_to_capacity(self) -> int:
        evicted_at_start = self._evictions
        while self._total_blocks > self.config.capacity_blocks:
            node: RadixNode | None = None
            deferred: list[tuple[object, int, int, RadixNode]] = []
            while self._heap:
                entry = heapq.heappop(self._heap)
                _score, _serial, version, candidate = entry
                if (
                    candidate.alive
                    and candidate.parent is not None
                    and not candidate.children
                    and candidate.version == version
                ):
                    if self.config.eviction_granularity == "page":
                        blocked = candidate.key[-1] in self._pinned
                    else:
                        blocked = any(
                            block in self._pinned for block in candidate.key
                        )
                    if blocked:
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
            if self.config.eviction_granularity == "page":
                self._evict_leaf_page(node)
            else:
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
        """Match a prompt and insert its missing suffix.

        ``count_match=False`` is used for the second access that inserts a
        request's generated output pages; it preserves cache/eviction behavior
        without counting a second match or touching matched-node hit counters.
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

        sequence = block_ids
        node = self._root
        matched_path: list[RadixNode] = []
        index = 0
        while index < len(sequence):
            child = node.children.get(sequence[index])
            if child is None:
                break

            available = min(len(child.key), len(sequence) - index)
            prefix_len = 0
            while (
                prefix_len < available
                and child.key[prefix_len] == sequence[index + prefix_len]
            ):
                prefix_len += 1

            if prefix_len == len(child.key):
                node = child
                matched_path.append(child)
                index += prefix_len
                continue

            # The request diverged inside this node's key.  SGLang splits the
            # node at the match boundary and stops matching there.
            node = self._split_node(
                node,
                child,
                prefix_len,
                access_time=access_time,
                prompt_tokens=prompt_tokens,
            )
            matched_path.append(node)
            index += prefix_len
            break

        if count_match:
            for matched in matched_path:
                matched.last_access = access_time
                matched.hit_count += 1
                matched.priority = max(matched.priority, priority)
                matched.history_tokens = max(matched.history_tokens, prompt_tokens)

        suffix = sequence[index:]
        parent = node if matched_path else self._root
        if suffix:
            if parent is not self._root:
                self._invalidate_leaf_entry(parent)
            new_node = self._new_node(
                tuple(suffix),
                parent,
                access_time=access_time,
                priority=priority,
                prompt_tokens=prompt_tokens,
            )
            parent.children[suffix[0]] = new_node
            self._total_blocks += len(suffix)
            self._push_leaf(new_node)
        elif matched_path:
            self._push_leaf(matched_path[-1])

        evicted = self._evict_to_capacity()
        hit_tokens = min(index * self.config.block_size, prompt_tokens)
        if count_match:
            self._matches += 1
        return {
            "hit_blocks": index,
            "hit_tokens": hit_tokens,
            "miss_tokens": prompt_tokens - hit_tokens,
            "evicted_blocks": evicted,
            "cached_blocks": self._total_blocks,
        }

    def reset(self) -> None:
        self.__init__(self.config)
