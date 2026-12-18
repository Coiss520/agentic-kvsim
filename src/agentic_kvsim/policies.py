"""Eviction policies for a leaf-only radix-style KV cache.

The names and scoring rules intentionally mirror SGLang's public
``--radix-eviction-policy`` semantics so the simulator can be compared with a
real SGLang server.  This file is an independent Python reference
implementation, not a vendored copy of SGLang.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol


class CacheNode(Protocol):
    token_len: int
    depth_tokens: int
    last_access: float
    hit_count: int
    priority: int
    history_tokens: int


class EvictionPolicy(Protocol):
    name: str
    config: dict[str, Any]

    def score(self, node: CacheNode) -> Any:
        ...


@dataclass
class LRUPolicy:
    name: str = "lru"
    config: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.config is None:
            self.config = {}

    def score(self, node: CacheNode) -> float:
        return node.last_access


@dataclass
class SLRUPolicy:
    """Probationary/protected segmented LRU.

    A node enters probationary after its first request (hit_count == 1) and
    is promoted once it has been matched by enough later requests.  Lower
    segment values are evicted first.
    """

    protected_threshold: int = 2
    name: str = "slru"
    config: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.protected_threshold < 1:
            raise ValueError("protected_threshold must be >= 1")
        self.config = {"protected_threshold": self.protected_threshold}

    def score(self, node: CacheNode) -> tuple[int, float]:
        protected = 1 if node.hit_count >= self.protected_threshold else 0
        return (protected, node.last_access)


@dataclass
class PriorityPolicy:
    """Lower request priority is evicted first, then least recently used."""

    name: str = "priority"
    config: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.config is None:
            self.config = {}

    def score(self, node: CacheNode) -> tuple[int, float]:
        return (node.priority, node.last_access)


@dataclass
class TLRUPolicy:
    """Tail-Optimized LRU reference semantics.

    ``threshold`` is the tail-token target and ``next_prompt_estimate`` is the
    expected next-turn addition, both in tokens.  Nodes beyond the TEL-safe
    budget are scored as infinitely old and therefore evicted first.
    """

    threshold: int = 0
    next_prompt_estimate: int = 0
    name: str = "tlru"
    config: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.threshold <= 0:
            raise ValueError("tlru threshold must be > 0 tokens")
        if self.next_prompt_estimate < 0:
            raise ValueError("tlru next_prompt_estimate must be >= 0 tokens")
        if self.next_prompt_estimate >= self.threshold:
            raise ValueError("tlru requires threshold > next_prompt_estimate")
        self.config = {
            "threshold": self.threshold,
            "next_prompt_estimate": self.next_prompt_estimate,
        }

    def is_tel_safe(self, node: CacheNode) -> bool:
        budget = max(
            node.history_tokens + self.next_prompt_estimate - self.threshold, 0
        )
        cached_without_this_node = node.depth_tokens - node.token_len
        return cached_without_this_node >= budget

    def score(self, node: CacheNode) -> tuple[int, float]:
        return (-1 if self.is_tel_safe(node) else 0, node.last_access)


def make_policy(name: str, config: Mapping[str, Any] | None = None) -> EvictionPolicy:
    """Construct a policy from its CLI-facing name and optional config."""

    key = name.strip().lower()
    cfg = dict(config or {})
    if key == "lru":
        if cfg:
            raise ValueError("lru takes no policy config")
        return LRUPolicy()
    if key == "slru":
        unknown = set(cfg) - {"protected_threshold"}
        if unknown:
            raise ValueError(f"unknown slru config keys: {sorted(unknown)}")
        return SLRUPolicy(protected_threshold=int(cfg.get("protected_threshold", 2)))
    if key == "priority":
        if cfg:
            raise ValueError("priority takes no policy config")
        return PriorityPolicy()
    if key == "tlru":
        unknown = set(cfg) - {"threshold", "next_prompt_estimate"}
        if unknown:
            raise ValueError(f"unknown tlru config keys: {sorted(unknown)}")
        if "threshold" not in cfg or "next_prompt_estimate" not in cfg:
            raise ValueError(
                "tlru requires both threshold and next_prompt_estimate; "
                "set them from a TTFT target and the trace's empirical mean"
            )
        return TLRUPolicy(
            threshold=int(cfg["threshold"]),
            next_prompt_estimate=int(cfg["next_prompt_estimate"]),
        )
    raise ValueError(
        f"unsupported policy {name!r}; choose one of lru, slru, priority, tlru"
    )
