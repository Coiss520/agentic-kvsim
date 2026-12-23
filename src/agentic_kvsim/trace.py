"""Load and normalize agentic traces.

Two inputs are supported:

1. The public AgentX / Weka JSONL corpus (one JSON object per line).
2. The challenge's extended agentic-trace JSON (``cache_keys`` plus timing
   metadata).  The top-level ``metadata`` / ``conversations`` shape stays
   compatible with SGLang's ``AgenticTraceDataset``; the extra fields are
   ignored by the current upstream loader.

The Weka corpus has no text, only token counts and 64-token block hashes.  A
text bridge is therefore required before the same rows can be replayed against
a real chat server.  This module keeps the raw facts and does not pretend that
placeholder messages are real agent messages.
"""

from __future__ import annotations

import json
from array import array
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .sessionize import segment_sessions

DEFAULT_BLOCK_SIZE = 64
SCHEMA_VERSION = "agentic-cache-trace.v0"


@dataclass(frozen=True)
class Turn:
    session_id: str
    turn_index: int
    input_blocks: Sequence[int]
    prompt_tokens: int
    arrival_ms: float
    output_tokens: int = 0
    tool_wait_ms: float = 0.0
    priority: int = 0
    model: str | None = None
    messages: tuple[dict[str, Any], ...] = ()
    api_time_ms: float | None = None
    ttft_ms: float | None = None
    assistant_response: str | None = None
    replay_sequence: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "cache_keys": list(self.input_blocks),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.output_tokens,
            "arrival_ts_ms": self.arrival_ms,
            "tool_wait_ms": self.tool_wait_ms,
            "priority": self.priority,
        }
        if self.model is not None:
            out["model"] = self.model
        if self.messages:
            out["messages"] = list(self.messages)
        if self.api_time_ms is not None:
            out["api_time_ms"] = self.api_time_ms
        if self.ttft_ms is not None:
            out["ttft_ms"] = self.ttft_ms
        if self.assistant_response is not None:
            out["assistant_response"] = self.assistant_response
        if self.replay_sequence is not None:
            out["replay_sequence"] = self.replay_sequence
        return out


@dataclass(frozen=True)
class Trace:
    metadata: dict[str, Any]
    conversations: tuple[tuple[Turn, ...], ...]

    @property
    def block_size(self) -> int:
        return int(self.metadata.get("block_size", DEFAULT_BLOCK_SIZE))

    @property
    def text_available(self) -> bool:
        return any(turn.messages for conv in self.conversations for turn in conv)

    def iter_turns(self) -> Iterator[Turn]:
        for conv in self.conversations:
            yield from conv

    def ordered_requests(self) -> list[Turn]:
        """Return requests in replay order.

        For v0 this is the recorded arrival order.  Raw Weka rows carry a
        stable ``replay_sequence`` for equal-arrival ties; other traces fall
        back to conversation index and turn index.  A real closed-loop
        scheduler will replace this later; cache-eviction policy decisions
        depend on this order.
        """

        indexed: list[tuple[float, int, int, int, Turn]] = []
        for conv_index, conv in enumerate(self.conversations):
            previous = float("-inf")
            for turn in conv:
                if turn.arrival_ms < previous:
                    raise ValueError(
                        f"session {turn.session_id}: arrivals must be non-decreasing; "
                        f"turn {turn.turn_index} breaks the session-order contract"
                    )
                previous = turn.arrival_ms
                if turn.replay_sequence is not None:
                    tie_group = 0
                    tie_value = turn.replay_sequence
                else:
                    tie_group = 1
                    tie_value = conv_index
                indexed.append(
                    (
                        turn.arrival_ms,
                        tie_group,
                        tie_value,
                        turn.turn_index,
                        turn,
                    )
                )
        indexed.sort(key=lambda item: item[:4])
        return [item[4] for item in indexed]

    @property
    def total_prompt_tokens(self) -> int:
        return sum(turn.prompt_tokens for turn in self.iter_turns())

    @property
    def total_output_tokens(self) -> int:
        return sum(turn.output_tokens for turn in self.iter_turns())

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "conversations": [
                [turn.to_dict() for turn in conv] for conv in self.conversations
            ],
        }


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _as_blocks(value: Any, *, where: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{where}: cache_keys/input_block_ids must be a list")
    if not value:
        raise ValueError(f"{where}: cache_keys must not be empty")
    blocks: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{where}: block keys must be integers")
        blocks.append(item)
    return tuple(blocks)


def _turn_from_mapping(
    raw: Mapping[str, Any],
    *,
    conv_index: int,
    session_id: str,
    block_size: int,
    turn_index: int,
    require_cache_keys: bool = True,
) -> Turn:
    blocks_value = _first_present(raw, "cache_keys", "input_block_ids", "hash_ids")
    prompt_tokens = int(
        _first_present(raw, "prompt_tokens", "input_tokens") or 0
    )
    if (
        blocks_value is not None
        and not require_cache_keys
        and isinstance(blocks_value, (list, tuple))
        and not blocks_value
    ):
        # Message-only traces written through write_trace_json may carry an
        # empty cache_keys field.  Treat it as absent for replay/simulation.
        blocks_value = None
    if blocks_value is None:
        if require_cache_keys:
            raise ValueError(
                f"conversation {conv_index} turn {turn_index}: missing cache_keys; "
                "v0 is a cache-level simulator and will not tokenize free text"
            )
        # Message-only SGLang agentic-trace files are valid for live replay.
        # They have no offline cache-key representation yet.
        blocks: Sequence[int] = ()
        if prompt_tokens < 0:
            raise ValueError(
                f"conversation {conv_index} turn {turn_index}: prompt_tokens must be >= 0"
            )
    else:
        blocks = _as_blocks(
            blocks_value, where=f"conversation {conv_index} turn {turn_index}"
        )
        if prompt_tokens <= 0:
            prompt_tokens = len(blocks) * block_size
        if prompt_tokens > len(blocks) * block_size:
            raise ValueError(
                f"conversation {conv_index} turn {turn_index}: prompt_tokens="
                f"{prompt_tokens} exceeds {len(blocks)} blocks * {block_size}"
            )

    arrival = _first_present(raw, "arrival_ts_ms", "arrival_ms", "t_ms")
    if arrival is None:
        t_seconds = _first_present(raw, "t")
        arrival = float(t_seconds) * 1000.0 if t_seconds is not None else 0.0

    tool_wait = _first_present(raw, "tool_wait_ms")
    if tool_wait is None:
        think_s = _first_present(raw, "think_time_s", "think_time")
        tool_wait = float(think_s) * 1000.0 if think_s is not None else 0.0

    api_time_ms = _first_present(raw, "api_time_ms")
    if api_time_ms is None and _first_present(raw, "api_time") is not None:
        api_time_ms = float(raw["api_time"]) * 1000.0
    ttft_ms = _first_present(raw, "ttft_ms")
    if ttft_ms is None and _first_present(raw, "ttft") is not None:
        ttft_ms = float(raw["ttft"]) * 1000.0

    messages = raw.get("messages") or ()
    if messages and not all(isinstance(m, dict) for m in messages):
        raise ValueError(
            f"conversation {conv_index} turn {turn_index}: messages must be dicts"
        )
    assistant_response = _first_present(
        raw, "assistant_response", "assistant_reply", "assistant_content"
    )
    if assistant_response is not None and not isinstance(assistant_response, str):
        raise ValueError(
            f"conversation {conv_index} turn {turn_index}: assistant_response "
            "must be a string"
        )
    replay_sequence = raw.get("replay_sequence")
    if replay_sequence is not None:
        replay_sequence = int(replay_sequence)

    return Turn(
        session_id=str(raw.get("session_id", session_id)),
        turn_index=int(raw.get("turn_index", turn_index)),
        input_blocks=blocks,
        prompt_tokens=prompt_tokens,
        arrival_ms=float(arrival),
        output_tokens=int(
            _first_present(raw, "completion_tokens", "output_tokens", "out") or 0
        ),
        tool_wait_ms=float(tool_wait),
        priority=int(raw.get("priority", 0) or 0),
        model=raw.get("model"),
        messages=tuple(messages),
        api_time_ms=float(api_time_ms) if api_time_ms is not None else None,
        ttft_ms=float(ttft_ms) if ttft_ms is not None else None,
        assistant_response=assistant_response,
        replay_sequence=replay_sequence,
    )


def trace_from_dict(
    raw: Mapping[str, Any], *, require_cache_keys: bool = True
) -> Trace:
    metadata = dict(raw.get("metadata") or {})
    block_size = int(metadata.get("block_size", DEFAULT_BLOCK_SIZE))
    metadata["block_size"] = block_size
    metadata.setdefault("schema_version", SCHEMA_VERSION)

    convs_raw = raw.get("conversations")
    if not isinstance(convs_raw, list) or not convs_raw:
        raise ValueError("trace must contain a non-empty 'conversations' list")

    conversations: list[tuple[Turn, ...]] = []
    for conv_index, conv_raw in enumerate(convs_raw):
        if isinstance(conv_raw, dict):
            session_id = str(
                conv_raw.get("session_id") or metadata.get("id") or f"conv-{conv_index:04d}"
            )
            turns_raw = conv_raw.get("turns")
        else:
            session_id = str(metadata.get("id") or f"conv-{conv_index:04d}")
            turns_raw = conv_raw
        if not isinstance(turns_raw, list):
            raise ValueError(f"conversation {conv_index}: turns must be a list")
        turns: list[Turn] = []
        for turn_index, turn_raw in enumerate(turns_raw):
            if not isinstance(turn_raw, dict):
                raise ValueError(f"conversation {conv_index} turn {turn_index}: not an object")
            turns.append(
                _turn_from_mapping(
                    turn_raw,
                    conv_index=conv_index,
                    session_id=session_id,
                    block_size=block_size,
                    turn_index=turn_index,
                    require_cache_keys=require_cache_keys,
                )
            )
        if not turns:
            raise ValueError(f"conversation {conv_index}: empty conversation")
        conversations.append(tuple(turns))

    metadata.setdefault("conversation_count", len(conversations))
    metadata.setdefault(
        "total_prompt_tokens",
        sum(t.prompt_tokens for conv in conversations for t in conv),
    )
    return Trace(metadata=metadata, conversations=tuple(conversations))


def _iter_weka_trace_lines(
    path: Path, limit: int | None
) -> Iterator[tuple[int, dict[str, Any]]]:
    read = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if limit is not None and read >= limit:
                break
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{path}:{line_number}: trace line must be an object")
            read += 1
            yield line_number, raw


def _raw_requests(raw_trace: Mapping[str, Any]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    """Yield (session id, request) for main-agent and subagent requests."""

    trace_id = str(raw_trace.get("id") or "trace")
    main_session = trace_id
    emitted_subagent = 0
    for entry in raw_trace.get("requests") or []:
        kind = entry.get("type")
        if kind == "subagent":
            emitted_subagent += 1
            agent_id = entry.get("agent_id") or f"subagent-{emitted_subagent}"
            # AgentX uses one session per subagent group.  A subagent's own
            # conversation continues across its inner requests.
            session_id = f"{main_session}::{agent_id}"
            for inner in entry.get("requests") or []:
                if inner.get("type") in {"n", "s"}:
                    yield session_id, inner
        elif kind in {"n", "s"}:
            yield main_session, entry


def load_weka_jsonl(
    path: str | Path,
    *,
    limit: int | None = None,
    compact: bool = True,
) -> Trace:
    """Load the public AgentX Weka JSONL format.

    Block hashes are local to a trace.  They are converted to globally unique
    integer keys with a per-trace offset so two unrelated sessions can never
    share a cached prefix by accident.  Interleaved top-level agent requests
    are split into hash-prefix-chain sessions when no later request reuses the
    longer tail; equal-arrival cache ordering is preserved via
    ``replay_sequence``.
    """

    path = Path(path)
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": "semianalysisai/cc-traces-weka-062126-256k",
        "source_format": "weka-jsonl",
        "source_license": "Apache-2.0",
        "block_size": DEFAULT_BLOCK_SIZE,
        "hash_id_scope": "local",
        "block_id_namespace": "local_hash_ids_offset_per_trace",
        "sglang_agentic_trace_replay_ready": False,
        "text_available": False,
        "sessionization": "hash-prefix-chain-v1",
        "sessionization_reference": "AIPerf Weka flat-agent detection (simplified)",
        "notes": (
            "Hash-only AgentX rows. Flat agents are split into prefix-chain "
            "sessions; a text/token bridge is still required before SGLang "
            "chat replay. This file is for offline cache simulation."
        ),
    }

    conversations: list[tuple[Turn, ...]] = []
    read = 0
    namespace_base = 0
    total_prompt = 0
    total_output = 0
    explicit_session_groups = 0
    derived_flat_sessions = 0
    legacy_conversation_counter = 0
    ordering_records: list[tuple[Turn, int, int]] = []
    for _, raw_trace in _iter_weka_trace_lines(path, limit):
        read += 1
        block_size = int(raw_trace.get("block_size", DEFAULT_BLOCK_SIZE))
        if block_size != DEFAULT_BLOCK_SIZE:
            raise ValueError(
                f"Weka trace block_size={block_size}; v0 expects {DEFAULT_BLOCK_SIZE}"
            )

        trace_id = str(raw_trace.get("id") or f"trace-{read:04d}")
        sessions: dict[str, list[tuple[float, int, Mapping[str, Any]]]] = {}
        max_raw_id: int | None = None
        order = 0
        for session_id, request in _raw_requests(raw_trace):
            raw_ids = request.get("hash_ids") or []
            if not raw_ids:
                continue
            for raw_id in raw_ids:
                if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0:
                    raise ValueError(
                        f"trace {trace_id}: hash_ids must be non-negative integers"
                    )
                if max_raw_id is None or raw_id > max_raw_id:
                    max_raw_id = raw_id
            arrival_ms = float(request.get("t", 0.0)) * 1000.0
            sessions.setdefault(session_id, []).append((arrival_ms, order, request))
            order += 1

        if max_raw_id is None:
            continue

        use_compact_blocks = compact and namespace_base + max_raw_id <= 0xFFFFFFFF

        main_id = trace_id
        ordered_session_ids: list[str] = []
        if main_id in sessions:
            ordered_session_ids.append(main_id)
        ordered_session_ids.extend(
            session_id for session_id in sessions if session_id != main_id
        )

        # Reconstruct the order that the pre-sessionization loader would have
        # used for equal arrival timestamps: explicit session order first, then
        # that session's sorted turn index.  The resulting replay_sequence keeps
        # cache hit-rate evidence stable after flat-agent session splitting.
        legacy_meta_by_order: dict[int, tuple[int, int]] = {}
        for base_session_id in ordered_session_ids:
            group_entries = sorted(
                sessions[base_session_id], key=lambda item: (item[0], item[1])
            )
            legacy_conv_index = legacy_conversation_counter
            legacy_conversation_counter += 1
            for local_turn_index, entry in enumerate(group_entries):
                legacy_meta_by_order[entry[1]] = (legacy_conv_index, local_turn_index)

        def normalize_requests(
            entries: list[tuple[float, int, Mapping[str, Any]]], sid: str
        ) -> tuple[Turn, ...]:
            entries = sorted(entries, key=lambda item: (item[0], item[1]))
            turns: list[Turn] = []
            for turn_index, (arrival_ms, order, request) in enumerate(entries):
                if use_compact_blocks:
                    blocks: Sequence[int] = array(
                        "I",
                        (namespace_base + int(x) for x in request["hash_ids"]),
                    )
                else:
                    blocks = tuple(namespace_base + int(x) for x in request["hash_ids"])
                prompt_tokens = int(request.get("in", len(blocks) * block_size))
                if prompt_tokens > len(blocks) * block_size:
                    raise ValueError(
                        f"trace {trace_id}: in={prompt_tokens} exceeds "
                        f"{len(blocks)} returned blocks"
                    )
                think = request.get("think_time")
                turn = Turn(
                    session_id=sid,
                    turn_index=turn_index,
                    input_blocks=blocks,
                    prompt_tokens=prompt_tokens,
                    arrival_ms=arrival_ms,
                    output_tokens=int(request.get("out", 0) or 0),
                    tool_wait_ms=float(think) * 1000.0 if think is not None else 0.0,
                    priority=int(request.get("priority", 0) or 0),
                    model=request.get("model"),
                    api_time_ms=(
                        float(request["api_time"]) * 1000.0
                        if request.get("api_time") is not None
                        else None
                    ),
                    ttft_ms=(
                        float(request["ttft"]) * 1000.0
                        if request.get("ttft") is not None
                        else None
                    ),
                )
                legacy_conv_index, legacy_turn_index = legacy_meta_by_order[order]
                ordering_records.append((turn, legacy_conv_index, legacy_turn_index))
                turns.append(turn)
            return tuple(turns)

        sessionized: list[tuple[str, list[tuple[float, int, Mapping[str, Any]]]]] = []
        for base_session_id in ordered_session_ids:
            sessionized.extend(
                segment_sessions(
                    sessions[base_session_id], base_session_id=base_session_id
                )
            )
        explicit_session_groups += len(ordered_session_ids)
        derived_flat_sessions += len(sessionized) - len(ordered_session_ids)

        for session_id, entries in sessionized:
            conv = normalize_requests(entries, session_id)
            conversations.append(conv)
            total_prompt += sum(t.prompt_tokens for t in conv)
            total_output += sum(t.output_tokens for t in conv)

        namespace_base += max_raw_id + 1

    if not conversations:
        raise ValueError(f"{path}: no usable Weka traces found")

    ordering_records.sort(
        key=lambda record: (
            record[0].arrival_ms,
            record[1],
            record[2],
        )
    )
    sequence_by_turn_id = {
        id(turn): sequence
        for sequence, (turn, _legacy_conv, _legacy_turn) in enumerate(ordering_records)
    }
    conversations = [
        tuple(
            replace(turn, replay_sequence=sequence_by_turn_id[id(turn)])
            for turn in conversation
        )
        for conversation in conversations
    ]

    metadata.update(
        {
            "source_path": str(path),
            "trace_count": read,
            "conversation_count": len(conversations),
            "explicit_session_groups": explicit_session_groups,
            "derived_flat_agent_sessions": derived_flat_sessions,
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_output,
        }
    )
    return Trace(metadata=metadata, conversations=tuple(conversations))


def load_trace(path: str | Path, *, require_cache_keys: bool = True) -> Trace:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return load_weka_jsonl(path)
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and "requests" in raw and "conversations" not in raw:
        # A single Weka trace saved as .json; support it for quick debugging.
        temp_path = path.with_suffix(".jsonl")
        temp_path.write_text(json.dumps(raw, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            return load_weka_jsonl(temp_path, limit=1)
        finally:
            temp_path.unlink(missing_ok=True)
    return trace_from_dict(raw, require_cache_keys=require_cache_keys)


def write_trace_json(trace: Trace, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(trace.to_json_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
