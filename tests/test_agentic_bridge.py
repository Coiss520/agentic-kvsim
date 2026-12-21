from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from agentic_kvsim.agentic_bridge import build_agentic_trace
from agentic_kvsim.trace import load_trace

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    """Whitespace word-level tokenizer with exact encode/decode round-trip."""

    all_special_ids: list[int] = []

    def __init__(self, size: int = 256) -> None:
        self.vocab = {f"w{i}": i for i in range(size)}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.vocab[token] for token in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"w{i}" for i in ids)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)


def main_record() -> dict[str, Any]:
    return {
        "id": "trace-a",
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": [
            {
                "t": 1.0,
                "type": "s",
                "in": 64,
                "out": 4,
                "model": "test-model",
                "think_time": 0.5,
                "hash_ids": [10],
            },
            {
                "t": 2.0,
                "type": "s",
                "in": 128,
                "out": 6,
                "model": "test-model",
                "hash_ids": [10, 11],
            },
        ],
    }


def test_message_bridge_preserves_planned_lengths_and_timing() -> None:
    tokenizer = FakeTokenizer()
    document, stats = build_agentic_trace([main_record()], tokenizer)

    assert stats.num_conversations == 1
    assert stats.num_turns == 2
    assert stats.total_prompt_tokens == 64 + 128
    assert stats.max_prompt_tokens == 128
    assert stats.total_output_tokens == 10
    assert stats.mean_output_len == 5.0

    turns = document["conversations"][0]
    assert [turn["prompt_tokens"] for turn in turns] == [64, 128]
    assert [turn["output_tokens"] for turn in turns] == [4, 6]
    assert [turn["arrival_ts_ms"] for turn in turns] == [1000.0, 2000.0]
    assert turns[0]["tool_wait_ms"] == 500.0
    assert all(turn["session_id"] == "trace-a" for turn in turns)
    assert all(turn["model"] == "test-model" for turn in turns)
    assert [
        len(tokenizer.encode(turn["messages"][0]["content"], add_special_tokens=False))
        for turn in turns
    ] == [64, 60]
    assert "SGLang PR #38812" in document["metadata"]["generator"]


def test_message_bridge_can_add_subagents_as_separate_conversations() -> None:
    record = main_record()
    record["requests"].append(
        {
            "t": 3.0,
            "type": "subagent",
            "agent_id": "sub-1",
            "requests": [
                {"t": 3.0, "type": "n", "in": 200, "out": 7, "model": "test-model"},
                {"t": 4.0, "type": "n", "in": 256, "out": 3, "model": "test-model"},
            ],
        }
    )
    tokenizer = FakeTokenizer()

    without_subagents, stats = build_agentic_trace([record], tokenizer)
    assert stats.num_conversations == 1
    assert stats.num_turns == 2

    with_subagents, stats = build_agentic_trace(
        [record], tokenizer, include_subagents=True
    )
    assert stats.num_conversations == 2
    assert stats.num_turns == 4
    assert stats.total_prompt_tokens == 64 + 128 + 200 + 256
    assert stats.total_output_tokens == 4 + 6 + 7 + 3
    assert {turn["session_id"] for turn in with_subagents["conversations"][1]} == {
        "trace-a::sub-1"
    }
    # Main-only is the default conversion used by SGLang's AgentX recipe.
    assert len(without_subagents["conversations"]) == 1
    assert len(without_subagents["conversations"][0]) == 2


def test_message_bridge_splits_context_resets_into_new_conversations() -> None:
    tokenizer = FakeTokenizer()
    record = {
        "id": "trace-reset",
        "requests": [
            {"t": 1.0, "type": "s", "in": 40960, "out": 256},
            {"t": 2.0, "type": "s", "in": 41984, "out": 128},
            {"t": 3.0, "type": "s", "in": 3840, "out": 64},
            {"t": 4.0, "type": "s", "in": 5120, "out": 32},
        ],
    }
    document, stats = build_agentic_trace([record], tokenizer)
    assert stats.num_conversations == 2
    assert [len(conversation) for conversation in document["conversations"]] == [2, 2]
    assert [
        [turn["prompt_tokens"] for turn in conversation]
        for conversation in document["conversations"]
    ] == [[40960, 41984], [3840, 5120]]


def test_message_bridge_splits_flat_agents_and_keeps_main_n_turns() -> None:
    tokenizer = FakeTokenizer()
    record = {
        "id": "flat-bridge",
        "requests": [
            {
                "t": 0.0, "type": "s", "in": 64, "out": 4,
                "api_time": 1.0, "model": "demo", "hash_ids": [0],
            },
            {
                "t": 0.25, "type": "n", "in": 64, "out": 4,
                "api_time": 1.0, "model": "demo", "hash_ids": [10, 11],
            },
            {
                "t": 2.0, "type": "s", "in": 128, "out": 4,
                "api_time": 1.0, "model": "demo", "hash_ids": [0, 1],
            },
            {
                "t": 2.25, "type": "n", "in": 128, "out": 4,
                "api_time": 1.0, "model": "demo", "hash_ids": [10, 11, 12],
            },
            {
                "t": 4.0, "type": "n", "in": 192, "out": 4,
                "api_time": 1.0, "model": "demo", "hash_ids": [0, 1, 2],
            },
        ],
    }
    document, stats = build_agentic_trace([record], tokenizer)
    assert stats.num_conversations == 2
    assert stats.num_turns == 5
    assert stats.total_prompt_tokens == 576
    assert stats.total_output_tokens == 20
    assert [len(conversation) for conversation in document["conversations"]] == [3, 2]
    assert [
        conversation[0]["session_id"] for conversation in document["conversations"]
    ] == ["flat-bridge", "flat-bridge::fa:000"]
    assert document["metadata"]["main_agent_request_types"] == ["n", "s"]

    filtered, filtered_stats = build_agentic_trace(
        [record],
        tokenizer,
        session_prefixes=("flat-bridge::fa:000",),
    )
    assert filtered_stats.num_conversations == 1
    assert filtered_stats.num_turns == 2
    assert filtered["conversations"][0][0]["session_id"] == "flat-bridge::fa:000"
    assert filtered["metadata"]["session_prefixes"] == ["flat-bridge::fa:000"]


def test_committed_agentx_message_sample_is_loadable() -> None:
    path = ROOT / "data" / "samples" / "agentx_agentic_trace_sample.json"
    trace = load_trace(path, require_cache_keys=False)
    assert len(trace.conversations) == 3
    assert len(list(trace.iter_turns())) == 11
    assert {conv[0].session_id for conv in trace.conversations} == {
        "002001296e8a8c38ad9d7cc436d691afc602::fa:000",
        "03e110ac6921c2fe9ac7772a9654314a2beb::fa:001",
        "0196085d85d2075a50b74cd8795ffbdcea9a::fa:003",
    }
    assert trace.metadata["session_prefixes"] == [
        "002001296e8a8c38ad9d7cc436d691afc602::fa:000",
        "03e110ac6921c2fe9ac7772a9654314a2beb::fa:001",
        "0196085d85d2075a50b74cd8795ffbdcea9a::fa:003",
    ]
    assert all(turn.messages for turn in trace.iter_turns())


def test_generated_message_trace_is_loadable_by_the_live_replayer() -> None:
    tokenizer = FakeTokenizer()
    document, _ = build_agentic_trace([main_record()], tokenizer)
    artifact_dir = ROOT / "results" / "runs" / f"test-agentic-bridge-{uuid.uuid4().hex}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / "agentic-trace.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    try:
        trace = load_trace(path, require_cache_keys=False)
        turns = list(trace.iter_turns())
        assert len(trace.conversations) == 1
        assert len(turns) == 2
        assert turns[0].messages[0]["role"] == "user"
        assert turns[0].output_tokens == 4
        assert turns[0].arrival_ms == 1000.0
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
