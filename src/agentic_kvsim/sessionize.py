"""Recover per-agent sessions from interleaved AgentX Weka requests.

AgentX captures sometimes flatten parallel agents into the top-level request
stream without a ``type: "subagent"`` marker.  Treating that stream as one
conversation creates fake huge prompt jumps and destroys session semantics.

This module implements a deliberately small, documented subset of the public
AIPerf Weka-loader rules:

* a request whose hash list fully extends a chain tail, starts after that tail
  ended, and uses the same model is the chain's next turn;
* a request that keeps only a prefix of a tail is a join seam (the same chain)
  iff no later request touches the longer state again; otherwise it is a
  spawned sibling chain;
* requests without prefix evidence start a new chain.

We name the first chain for each explicit Weka session with the existing base
session id and spawned chains with ``<base>::fa:NNN``.  AIPerf's worker-group
and auxiliary-sidecar classifications, parent/join DAG edges, and the full
model-inheritance rules are intentionally not implemented yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

Entry = tuple[float, int, Mapping[str, Any]]
_TIMING_EPS_MS = 1e-3


@dataclass(slots=True)
class _TrieNode:
    count: int = 0
    children: dict[int, "_TrieNode"] = field(default_factory=dict)


class _FuturePrefixIndex:
    """Counts requests in the unprocessed suffix by their hash-id path."""

    def __init__(self, sequences: Iterable[Sequence[int]]) -> None:
        self.root = _TrieNode()
        for sequence in sequences:
            self.add(sequence)

    def add(self, sequence: Sequence[int]) -> None:
        if not sequence:
            return
        node = self.root
        for block in sequence:
            child = node.children.get(block)
            if child is None:
                child = _TrieNode()
                node.children[block] = child
            node = child
            node.count += 1

    def remove(self, sequence: Sequence[int]) -> None:
        if not sequence:
            return
        node = self.root
        for block in sequence:
            node = node.children.get(block)  # type: ignore[assignment]
            if node is None:
                return
            node.count -= 1

    def has_later_extension(self, sequence: Sequence[int]) -> bool:
        if not sequence:
            return False
        node = self.root
        for block in sequence:
            node = node.children.get(block)  # type: ignore[assignment]
            if node is None or node.count <= 0:
                return False
        return True


@dataclass(slots=True)
class _Chain:
    entries: list[Entry]
    tail_hashes: tuple[int, ...]
    tail_end_ms: float | None
    tail_start_ms: float
    tail_model: Any


def _hash_ids(request: Mapping[str, Any]) -> tuple[int, ...]:
    return tuple(int(value) for value in (request.get("hash_ids") or []))


def _end_ms(entry: Entry) -> float | None:
    request = entry[2]
    api_time = request.get("api_time")
    if api_time is None:
        return None
    return entry[0] + float(api_time) * 1000.0


def _models_compatible(tail_model: Any, request: Mapping[str, Any]) -> bool:
    current_model = request.get("model")
    if tail_model is None or current_model is None:
        return True
    return tail_model == current_model


def segment_sessions(
    entries: Sequence[Entry], *, base_session_id: str
) -> list[tuple[str, list[Entry]]]:
    """Split one explicit Weka session group into prefix-chain sessions.

    The returned entries keep their original ``(arrival_ms, order, request)``
    shape.  The first chain keeps ``base_session_id``; additional chains are
    named ``<base>::fa:000``, ``::fa:001``, and so on.
    """

    ordered = sorted(entries, key=lambda entry: (entry[0], entry[1]))
    hashes = [_hash_ids(entry[2]) for entry in ordered]
    future = _FuturePrefixIndex(sequence for sequence in hashes if sequence)
    chains: list[_Chain] = []

    for entry, current_hashes in zip(ordered, hashes):
        if not current_hashes:
            # The raw loader normally drops hash-less rows.  Keeping this guard
            # makes the helper safe for callers that do not.
            future.remove(current_hashes)
            continue
        future.remove(current_hashes)
        request = entry[2]
        current_start = entry[0]
        full_candidates: list[tuple[int, float, int]] = []
        join_candidates: list[tuple[float, int, int]] = []

        for index, chain in enumerate(chains):
            if not chain.tail_hashes:
                continue
            if not _models_compatible(chain.tail_model, request):
                continue
            if (
                chain.tail_end_ms is not None
                and current_start + _TIMING_EPS_MS < chain.tail_end_ms
            ):
                continue
            tail = chain.tail_hashes
            if (
                len(current_hashes) >= len(tail)
                and current_hashes[: len(tail)] == tail
            ):
                full_candidates.append((len(tail), chain.tail_start_ms, index))
            elif (
                len(current_hashes) < len(tail)
                and tail[: len(current_hashes)] == current_hashes
                and not future.has_later_extension(tail)
            ):
                join_candidates.append((chain.tail_start_ms, len(tail), index))

        chosen_index: int | None = None
        if full_candidates:
            chosen_index = max(full_candidates, key=lambda item: (item[0], item[1]))[
                2
            ]
        elif join_candidates:
            # Prefer the most recently active tail if several chains share the
            # same shorter prefix.  This is a heuristic; see the module caveat.
            chosen_index = max(join_candidates, key=lambda item: item[:2])[2]

        if chosen_index is None:
            chains.append(
                _Chain(
                    entries=[entry],
                    tail_hashes=current_hashes,
                    tail_end_ms=_end_ms(entry),
                    tail_start_ms=current_start,
                    tail_model=request.get("model"),
                )
            )
        else:
            chain = chains[chosen_index]
            chain.entries.append(entry)
            chain.tail_hashes = current_hashes
            chain.tail_end_ms = _end_ms(entry)
            chain.tail_start_ms = current_start
            chain.tail_model = request.get("model")

    return [
        (
            base_session_id
            if index == 0
            else f"{base_session_id}::fa:{index - 1:03d}",
            chain.entries,
        )
        for index, chain in enumerate(chains)
    ]
