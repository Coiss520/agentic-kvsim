from __future__ import annotations

from array import array
from pathlib import Path

import pytest

from agentic_kvsim.trace import Turn, Trace, load_trace, load_weka_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_weka_fixture_normalizes_main_and_subagent_sessions() -> None:
    trace = load_weka_jsonl(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    assert trace.metadata["trace_count"] == 3
    assert len(trace.conversations) == 4
    assert trace.metadata["block_size"] == 64
    assert len(list(trace.iter_turns())) == 13

    sessions = {
        turn.session_id for conv in trace.conversations for turn in conv
    }
    assert sessions == {"demo-a", "demo-a::a1", "demo-b", "demo-c"}

    a_main = next(conv for conv in trace.conversations if conv[0].session_id == "demo-a")
    assert [len(t.input_blocks) for t in a_main] == [2, 4, 6, 8]
    assert a_main[0].arrival_ms == 0.0
    assert a_main[1].arrival_ms == 1000.0
    assert a_main[1].tool_wait_ms == 0.0
    assert a_main[2].tool_wait_ms == 500.0


def test_local_hash_ids_are_namespaced_across_traces() -> None:
    trace = load_weka_jsonl(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    blocks_by_session: dict[str, set[int]] = {}
    for conv in trace.conversations:
        for turn in conv:
            blocks_by_session.setdefault(turn.session_id, set()).update(turn.input_blocks)
    a_blocks = blocks_by_session["demo-a"] | blocks_by_session["demo-a::a1"]
    b_blocks = blocks_by_session["demo-b"]
    c_blocks = blocks_by_session["demo-c"]
    assert a_blocks.isdisjoint(b_blocks)
    assert b_blocks.isdisjoint(c_blocks)


def test_weka_blocks_use_compact_array_storage() -> None:
    trace = load_weka_jsonl(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    turn = trace.conversations[0][0]
    assert isinstance(turn.input_blocks, array)
    assert turn.input_blocks.typecode == "I"
    serialized = trace.to_json_dict()["conversations"][0][0]["cache_keys"]
    assert isinstance(serialized, list)
    assert serialized == list(turn.input_blocks)


def test_extended_json_round_trip() -> None:
    trace = load_trace(ROOT / "data/fixtures/extended_agentic_trace.json")
    assert trace.text_available is True
    assert len(trace.conversations) == 2
    assert len(list(trace.iter_turns())) == 3
    assert trace.metadata["block_size"] == 64
    ordered = trace.ordered_requests()
    assert [turn.arrival_ms for turn in ordered] == [0.0, 100.0, 1500.0]
    assert ordered[2].messages[0]["role"] == "user"
    assert ordered[0].assistant_response == (
        "I will inspect the failing test and report the cause."
    )


def test_session_arrival_order_is_enforced() -> None:
    turns = (
        Turn("s", 0, (1,), 64, arrival_ms=10.0),
        Turn("s", 1, (1, 2), 128, arrival_ms=5.0),
    )
    trace = Trace({"block_size": 64}, (turns,))
    with pytest.raises(ValueError, match="arrivals must be non-decreasing"):
        trace.ordered_requests()
