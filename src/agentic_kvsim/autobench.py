"""Build SGLang-Simulator/Autobench token-ID workloads from cache traces.

AgentX stores 64-token KV blocks as opaque hash IDs.  The official SGLang
Simulator accepts raw prompt token IDs in its timestamped Autobench JSONL
format.  This module bridges the two in a *prefix-faithful* way:

- each unique block ID gets a distinct first token, so distinct blocks cannot
  accidentally share a token-level prefix;
- each block is expanded deterministically to ``block_size`` tokens, and the
  same block always produces the same token sequence.

The resulting workload is suitable for comparing our block-level simulator
with the official HiSim cache on identical prompt-prefix structure.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .trace import Trace, Turn, write_trace_json

DEFAULT_VOCAB_SIZE = 151936
DEFAULT_TOKEN_BASE = 100
DEFAULT_SEED = "agentic-kvsim-autobench-v1"


@dataclass(frozen=True)
class AutobenchRequest:
    """One timestamped Autobench request after block expansion."""

    prompt: tuple[int, ...]
    prompt_len: int
    output_len: int
    timestamp: float
    session_id: str
    turn_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": list(self.prompt),
            "prompt_len": self.prompt_len,
            "output_len": self.output_len,
            "timestamp": self.timestamp,
        }


def select_turns(
    trace: Trace,
    *,
    max_prompt_tokens: int | None = None,
    max_requests: int | None = None,
) -> list[Turn]:
    """Select qualifying turns in replay/arrival order."""

    selected: list[Turn] = []
    for turn in trace.ordered_requests():
        if (
            max_prompt_tokens is not None
            and turn.prompt_tokens > max_prompt_tokens
        ):
            continue
        selected.append(turn)
        if max_requests is not None and len(selected) >= max_requests:
            break
    return selected


def build_block_token_map(
    block_ids: Iterable[int],
    *,
    block_size: int,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    token_base: int = DEFAULT_TOKEN_BASE,
    seed: str = DEFAULT_SEED,
) -> dict[int, tuple[int, ...]]:
    """Return deterministic block-id -> block-token tuple mappings.

    First tokens are unique across all requested blocks.  Remaining tokens are
    pseudo-random but deterministic and in-range.  This guarantees that two
    different blocks never collide in the first token and therefore preserve
    exact block-prefix equality even if the consumer caches at token or
    page granularity.
    """

    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    if not (0 <= token_base < vocab_size):
        raise ValueError("token_base must be in [0, vocab_size)")
    unique = sorted(set(block_ids))
    new_count = len(unique)
    if token_base + new_count > vocab_size:
        raise ValueError(
            f"too many unique blocks ({new_count}) for unique first tokens "
            f"in vocab [{token_base}, {vocab_size})"
        )

    first_end = token_base + new_count
    fill_low = first_end if first_end < vocab_size else token_base
    mapping: dict[int, tuple[int, ...]] = {}
    for index, block_id in enumerate(unique):
        first = token_base + index
        if block_size == 1:
            mapping[block_id] = (first,)
            continue
        rng = random.Random(
            int.from_bytes(
                hashlib.sha256(f"{seed}:{block_id}".encode("utf-8")).digest()[:8],
                "big",
            )
        )
        tail = tuple(
            rng.randrange(fill_low, vocab_size) for _ in range(block_size - 1)
        )
        mapping[block_id] = (first, *tail)
    return mapping


def build_requests(
    turns: Sequence[Turn],
    mapping: Mapping[int, Sequence[int]],
    *,
    block_size: int,
    output_len: int = 1,
    timestamp_mode: str = "sequential",
    start_ms: float = 0.0,
    gap_ms: float = 50.0,
) -> list[AutobenchRequest]:
    """Expand turns into Autobench requests.

    ``prompt_len`` is derived from block expansion rather than the original
    model tokenizer.  This keeps HiSim and the block-level simulator on the
    same token accounting.
    """

    if timestamp_mode not in {"sequential", "original"}:
        raise ValueError("timestamp_mode must be 'sequential' or 'original'")
    if output_len < 0:
        raise ValueError("output_len must be >= 0")

    requests: list[AutobenchRequest] = []
    for index, turn in enumerate(turns):
        prompt: list[int] = []
        for block_id in turn.input_blocks:
            try:
                prompt.extend(mapping[block_id])
            except KeyError as exc:
                raise ValueError(f"missing block mapping for {block_id}") from exc
        prompt_tuple = tuple(prompt)
        timestamp = (
            float(turn.arrival_ms)
            if timestamp_mode == "original"
            else float(start_ms + index * gap_ms)
        )
        requests.append(
            AutobenchRequest(
                prompt=prompt_tuple,
                prompt_len=len(prompt_tuple),
                output_len=int(output_len),
                timestamp=timestamp,
                session_id=turn.session_id,
                turn_index=turn.turn_index,
            )
        )
    return requests


def write_autobench_jsonl(
    requests: Sequence[AutobenchRequest],
    output: str | Path,
) -> dict[str, Any]:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for request in requests:
            handle.write(
                json.dumps(request.to_dict(), ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    return {
        "path": str(output_path),
        "requests": len(requests),
        "input_tokens": sum(request.prompt_len for request in requests),
        "max_prompt_tokens": max(
            (request.prompt_len for request in requests), default=0
        ),
        "bytes": output_path.stat().st_size,
    }


def flat_simulation_trace(
    turns: Sequence[Turn],
    *,
    block_size: int,
    timestamps: Sequence[float],
    metadata: Mapping[str, Any] | None = None,
) -> Trace:
    """Build a one-turn-per-conversation trace with the same request order.

    The flattened form makes the comparison sequence explicit; it intentionally
    drops inter-turn session coupling because the cache simulator only sees the
    ordered request prompts.
    """

    if len(turns) != len(timestamps):
        raise ValueError("turns and timestamps lengths differ")
    conversations: list[tuple[Turn, ...]] = []
    for turn, arrival in zip(turns, timestamps):
        # prompt_tokens must match the synthetic block expansion used by HiSim.
        flat_turn = replace(
            turn,
            arrival_ms=float(arrival),
            prompt_tokens=len(turn.input_blocks) * block_size,
        )
        conversations.append((flat_turn,))
    meta = dict(metadata or {})
    meta["block_size"] = block_size
    meta.setdefault("schema_version", "agentic-cache-trace.v0")
    return Trace(metadata=meta, conversations=tuple(conversations))


def export_autobench(
    trace: Trace,
    output: str | Path,
    *,
    max_prompt_tokens: int | None = None,
    max_requests: int | None = None,
    block_size: int | None = None,
    output_len: int = 1,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    token_base: int = DEFAULT_TOKEN_BASE,
    seed: str = DEFAULT_SEED,
    timestamp_mode: str = "sequential",
    start_ms: float = 0.0,
    gap_ms: float = 50.0,
    manifest_out: str | Path | None = None,
    simulation_trace_out: str | Path | None = None,
) -> dict[str, Any]:
    """Create an Autobench JSONL plus optional manifest and flat cache trace."""

    selected = select_turns(
        trace,
        max_prompt_tokens=max_prompt_tokens,
        max_requests=max_requests,
    )
    if not selected:
        raise ValueError("no turns selected for Autobench export")
    effective_block_size = int(block_size or trace.block_size)
    all_blocks = [block for turn in selected for block in turn.input_blocks]
    mapping = build_block_token_map(
        all_blocks,
        block_size=effective_block_size,
        vocab_size=vocab_size,
        token_base=token_base,
        seed=seed,
    )
    requests = build_requests(
        selected,
        mapping,
        block_size=effective_block_size,
        output_len=output_len,
        timestamp_mode=timestamp_mode,
        start_ms=start_ms,
        gap_ms=gap_ms,
    )
    file_summary = write_autobench_jsonl(requests, output)
    timestamps = [request.timestamp for request in requests]
    manifest: dict[str, Any] = {
        "schema_version": "agentic-autobench-export.v1",
        "description": (
            "Prefix-faithful AgentX block expansion for SGLang Simulator "
            "Autobench; first tokens are unique per block."
        ),
        "selection": {
            "max_prompt_tokens": max_prompt_tokens,
            "max_requests": max_requests,
            "selected_requests": len(selected),
        },
        "mapping": {
            "block_size": effective_block_size,
            "vocab_size": vocab_size,
            "token_base": token_base,
            "seed": seed,
            "unique_blocks": len(mapping),
            "first_token_range": [token_base, token_base + len(mapping) - 1],
        },
        "timestamp": {
            "mode": timestamp_mode,
            "start_ms": start_ms,
            "gap_ms": gap_ms,
        },
        "output": file_summary,
        "requests": [
            {
                "session_id": request.session_id,
                "turn_index": request.turn_index,
                "timestamp": request.timestamp,
                "prompt_len": request.prompt_len,
            }
            for request in requests
        ],
    }
    if manifest_out:
        manifest_path = Path(manifest_out)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if simulation_trace_out:
        flat = flat_simulation_trace(
            selected,
            block_size=effective_block_size,
            timestamps=timestamps,
            metadata={
                "autobench": {
                    "source": manifest["description"],
                    "selection": manifest["selection"],
                    "mapping": manifest["mapping"],
                }
            },
        )
        write_trace_json(flat, simulation_trace_out)
    return manifest
