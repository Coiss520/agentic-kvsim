"""Convert AgentX Weka traces into SGLang ``bench_serving`` agentic-trace JSON.

The public AgentX/Weka corpus stores per-request token lengths and 64-token
block ids, not message text.  SGLang's ``AgenticTraceDataset`` consumes
multi-turn message deltas.  This module implements the length-synthetic bridge
used by SGLang's public AgentX recipe (PR #38812, Apache-2.0): every main-agent
turn contributes deterministic filler whose token length makes the accumulated
history track the recorded prompt lengths, and each trajectory gets a unique
first-turn prefix.  Main-layer ``n`` and ``s`` requests are both included, and
interleaved flat agents are split into prefix-chain conversations with the
same hash evidence used by the cache-side loader.  We additionally carry the
task's timing/session metadata.

This is an *optional* message-based compatibility path.  The cache-level
simulator still uses the original block ids via :mod:`agentic_kvsim.trace` and
:mod:`agentic_kvsim.autobench`; the two protocols are deliberately separate
because they measure different things.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Mapping, Optional, Sequence

from .sessionize import segment_sessions

MAIN_AGENT_REQUEST_TYPES = frozenset({"n", "s"})
SUBAGENT_GROUP_TYPE = "subagent"

DEFAULT_MIN_DELTA_TOKENS = 32
DEFAULT_CONTEXT_RESET_RATIO = 0.10
DEFAULT_SEED = 42
DEFAULT_SOURCE = "semianalysisai/cc-traces-weka-062126-256k"


@dataclass(frozen=True)
class RecordedTurn:
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class PlannedTurn:
    new_tokens: int
    output_tokens: int
    prompt_tokens: int


@dataclass(frozen=True)
class TraceStats:
    num_conversations: int
    num_turns: int
    total_prompt_tokens: int
    max_prompt_tokens: int
    total_output_tokens: int
    mean_output_len: float

    def as_markdown_rows(self) -> str:
        return (
            f"| conversations | {self.num_conversations} |\n"
            f"| turns | {self.num_turns} |\n"
            f"| mean turns / conversation | "
            f"{self.num_turns / max(self.num_conversations, 1):.1f} |\n"
            f"| mean output len / turn | {self.mean_output_len:.0f} |\n"
            f"| total output tokens | {self.total_output_tokens} |\n"
            f"| max context (tokens) | {self.max_prompt_tokens} |\n"
        )


def iter_weka_records(
    source: str | Path, limit: Optional[int] = None
) -> Iterator[dict[str, Any]]:
    """Yield complete raw AgentX/Weka JSONL records from a local file."""

    emitted = 0
    with Path(source).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("Weka JSONL records must be objects")
            yield record
            emitted += 1
            if limit is not None and emitted >= limit:
                return


def _main_and_subagent_streams(
    record: Mapping[str, Any], *, record_index: int, include_subagents: bool
) -> List[tuple[str, list[tuple[float, int, Mapping[str, Any]]]]]:
    trace_id = str(record.get("id") or f"trace-{record_index:04d}")
    main: list[tuple[float, int, Mapping[str, Any]]] = []
    subagents: list[tuple[str, list[tuple[float, int, Mapping[str, Any]]]]] = []
    order = 0
    for entry_index, entry in enumerate(record.get("requests") or []):
        if not isinstance(entry, Mapping):
            continue
        if entry.get("type") in MAIN_AGENT_REQUEST_TYPES:
            if "in" in entry and "out" in entry:
                main.append(
                    (float(entry.get("t", 0.0)) * 1000.0, order, entry)
                )
                order += 1
        elif include_subagents and entry.get("type") == SUBAGENT_GROUP_TYPE:
            agent_id = entry.get("agent_id") or f"subagent-{entry_index}"
            inner_entries: list[tuple[float, int, Mapping[str, Any]]] = []
            for item in entry.get("requests") or []:
                if isinstance(item, Mapping) and "in" in item and "out" in item:
                    inner_entries.append(
                        (float(item.get("t", 0.0)) * 1000.0, order, item)
                    )
                    order += 1
            if inner_entries:
                subagents.append(
                    (f"{trace_id}::{agent_id}", inner_entries)
                )
    streams: list[tuple[str, list[tuple[float, int, Mapping[str, Any]]]]] = []
    if main:
        streams.append((trace_id, main))
    streams.extend(subagents)
    return streams


def _plan_stream(
    requests: Sequence[Mapping[str, Any]],
    *,
    output_len: Optional[int],
    max_turns: Optional[int],
    min_delta_tokens: int,
    context_reset_ratio: float,
) -> list[list[tuple[PlannedTurn, Mapping[str, Any]]]]:
    """Same turn arithmetic as SGLang PR #38812, retaining source request rows."""

    if max_turns is not None:
        requests = list(requests)[:max_turns]
    segments: list[list[tuple[PlannedTurn, Mapping[str, Any]]]] = []
    segment: list[tuple[PlannedTurn, Mapping[str, Any]]] = []
    replayed = 0
    for request in requests:
        recorded_prompt = int(request["in"])
        recorded_output = int(request.get("out", 0))
        if segment and recorded_prompt < replayed * (1 - context_reset_ratio):
            segments.append(segment)
            segment = []
            replayed = 0
        new_tokens = max(recorded_prompt - replayed, min_delta_tokens)
        output_tokens = (
            recorded_output if output_len is None else int(output_len)
        )
        replayed += new_tokens
        planned = PlannedTurn(new_tokens, output_tokens, replayed)
        segment.append((planned, request))
        replayed += output_tokens
    if segment:
        segments.append(segment)
    return segments


class SyntheticTurnText:
    """Deterministic filler whose tokenizer round-trip tracks a target length.

    This follows SGLang PR #38812 (``agentic_trace_utils``), including its
    bounded correction loop: random token ids are decoded and re-encoded because
    adjacent token pieces can merge when text is tokenized again.
    """

    def __init__(
        self,
        tokenizer: Any,
        seed: int = DEFAULT_SEED,
        max_correction_rounds: int = 3,
        tolerance: float = 0.005,
    ) -> None:
        self.tokenizer = tokenizer
        self.seed = seed
        self.max_correction_rounds = max_correction_rounds
        self.tolerance = tolerance
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        self.vocab = sorted(
            token_id
            for token_id in tokenizer.get_vocab().values()
            if isinstance(token_id, int) and token_id not in special
        )
        if not self.vocab:
            raise ValueError("Tokenizer exposes no usable vocabulary ids")

    def _encoded_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate(self, num_tokens: int, key: str) -> str:
        num_tokens = max(int(num_tokens), 1)
        digest = hashlib.sha256(f"{self.seed}:{key}".encode("utf-8")).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        slack = max(1, int(num_tokens * self.tolerance))
        ids = rng.choices(self.vocab, k=num_tokens)
        text = self.tokenizer.decode(ids)
        for _ in range(self.max_correction_rounds):
            actual = self._encoded_len(text)
            if abs(actual - num_tokens) <= slack:
                break
            if actual < num_tokens:
                ids.extend(rng.choices(self.vocab, k=num_tokens - actual))
            else:
                del ids[max(num_tokens - actual, 1 - len(ids)) :]
            text = self.tokenizer.decode(ids)
        return text


def _timing_fields(request: Mapping[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if request.get("t") is not None:
        fields["arrival_ts_ms"] = float(request["t"]) * 1000.0
    if request.get("think_time") is not None:
        fields["tool_wait_ms"] = float(request["think_time"]) * 1000.0
    if request.get("api_time") is not None:
        fields["api_time_ms"] = float(request["api_time"]) * 1000.0
    if request.get("ttft") is not None:
        fields["ttft_ms"] = float(request["ttft"]) * 1000.0
    if request.get("priority") is not None:
        fields["priority"] = int(request["priority"])
    if request.get("model") is not None:
        fields["model"] = request["model"]
    return fields


def build_agentic_trace(
    records: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    output_len: Optional[int] = None,
    max_turns: Optional[int] = None,
    max_conversations: Optional[int] = None,
    include_subagents: bool = False,
    min_delta_tokens: int = DEFAULT_MIN_DELTA_TOKENS,
    context_reset_ratio: float = DEFAULT_CONTEXT_RESET_RATIO,
    seed: int = DEFAULT_SEED,
    source: str = DEFAULT_SOURCE,
    session_prefixes: Sequence[str] | None = None,
) -> tuple[dict[str, Any], TraceStats]:
    """Build an SGLang-compatible agentic-trace document plus aggregate stats."""

    filler = SyntheticTurnText(tokenizer, seed=seed)
    conversations: list[list[dict[str, Any]]] = []
    num_turns = 0
    total_prompt_tokens = 0
    max_prompt_tokens = 0
    total_output_tokens = 0

    for record_index, record in enumerate(records):
        if (
            max_conversations is not None
            and len(conversations) >= max_conversations
        ):
            break
        streams = _main_and_subagent_streams(
            record,
            record_index=record_index,
            include_subagents=include_subagents,
        )
        segments: list[tuple[str, list[tuple[PlannedTurn, Mapping[str, Any]]]]] = []
        for base_session_id, entries in streams:
            if entries and all(entry[2].get("hash_ids") for entry in entries):
                chains = segment_sessions(
                    entries, base_session_id=base_session_id
                )
            else:
                # Preserve the original length-only use case for synthetic rows
                # that do not carry AgentX hash evidence.
                ordered = sorted(entries, key=lambda entry: (entry[0], entry[1]))
                chains = [(base_session_id, ordered)]
            for session_id, chain_entries in chains:
                if session_prefixes and not any(
                    session_id.startswith(prefix) for prefix in session_prefixes
                ):
                    continue
                requests = [entry[2] for entry in chain_entries]
                for segment in _plan_stream(
                    requests,
                    output_len=output_len,
                    max_turns=max_turns,
                    min_delta_tokens=min_delta_tokens,
                    context_reset_ratio=context_reset_ratio,
                ):
                    segments.append((session_id, segment))

        for stream_index, (session_id, segment) in enumerate(segments):
            if (
                max_conversations is not None
                and len(conversations) >= max_conversations
            ):
                break
            conversation: list[dict[str, Any]] = []
            for turn_index, (planned, request) in enumerate(segment):
                key = (
                    f"{record.get('id', record_index)}:"
                    f"{stream_index}:{turn_index}"
                )
                turn = {
                    "messages": [
                        {
                            "role": "user",
                            "content": filler.generate(planned.new_tokens, key),
                        }
                    ],
                    "prompt_tokens": planned.prompt_tokens,
                    "output_tokens": planned.output_tokens,
                    "session_id": session_id,
                    "turn_index": turn_index,
                }
                turn.update(_timing_fields(request))
                conversation.append(turn)
                max_prompt_tokens = max(max_prompt_tokens, planned.prompt_tokens)
                total_prompt_tokens += planned.prompt_tokens
                total_output_tokens += planned.output_tokens
            num_turns += len(conversation)
            conversations.append(conversation)

    if not conversations:
        raise ValueError(f"No usable conversations found in {source}")

    stats = TraceStats(
        num_conversations=len(conversations),
        num_turns=num_turns,
        total_prompt_tokens=total_prompt_tokens,
        max_prompt_tokens=max_prompt_tokens,
        total_output_tokens=total_output_tokens,
        mean_output_len=total_output_tokens / num_turns if num_turns else 0.0,
    )
    document = {
        "metadata": {
            "schema_version": "agentic-trace.v1",
            "source": source,
            "generator": (
                "agentic_kvsim.agentic_bridge; length-synthetic conversion "
                "following SGLang PR #38812"
            ),
            "block_size": 64,
            "output_len": output_len,
            "max_turns": max_turns,
            "include_subagents": include_subagents,
            "sessionization": "hash-prefix-chain-v1 (AIPerf-inspired simplified)",
            "main_agent_request_types": sorted(MAIN_AGENT_REQUEST_TYPES),
            "min_delta_tokens": min_delta_tokens,
            "context_reset_ratio": context_reset_ratio,
            "seed": seed,
            "session_prefixes": list(session_prefixes or []),
            "statistics": stats.__dict__,
        },
        "conversations": conversations,
    }
    return document, stats


def load_tokenizer(tokenizer_path: str, *, trust_remote_code: bool = False) -> Any:
    """Load a HuggingFace tokenizer lazily; the core install has no dependency."""

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional environment
        raise ImportError(
            "The agentic-trace bridge needs the optional 'transformers' package. "
            "Install it with: pip install 'agentic-kvsim[bridge]'"
        ) from exc
    return AutoTokenizer.from_pretrained(
        tokenizer_path,
        use_fast=True,
        trust_remote_code=trust_remote_code,
    )
