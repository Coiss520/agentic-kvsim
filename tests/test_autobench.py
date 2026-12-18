from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

from agentic_kvsim.autobench import (
    build_block_token_map,
    build_requests,
    export_autobench,
    flat_simulation_trace,
    select_turns,
)
from agentic_kvsim.cache import CacheConfig
from agentic_kvsim.simulator import simulate
from agentic_kvsim.trace import Trace, Turn

ROOT = Path(__file__).resolve().parents[1]


def test_block_mapping_has_unique_first_tokens_and_is_deterministic() -> None:
    first = build_block_token_map(
        [10, 20, 30, 10],
        block_size=8,
        vocab_size=1000,
        token_base=10,
        seed="x",
    )
    second = build_block_token_map(
        [30, 10, 20],
        block_size=8,
        vocab_size=1000,
        token_base=10,
        seed="x",
    )
    assert first == second
    assert set(first) == {10, 20, 30}
    first_tokens = [value[0] for value in first.values()]
    assert len(set(first_tokens)) == 3
    assert all(len(value) == 8 and max(value) < 1000 for value in first.values())
    assert first[10][1:] != first[20][1:] or first[10][0] != first[20][0]

    with pytest.raises(ValueError, match="unique first tokens"):
        build_block_token_map([1, 2, 3], block_size=4, vocab_size=12, token_base=10)


def test_flat_trace_and_requests_preserve_prefix_structure() -> None:
    turns = (
        Turn("s", 0, (1, 2, 3), 192, 0.0),
        Turn("s", 1, (1, 2, 4), 192, 1000.0),
        Turn("t", 0, (5,), 64, 2000.0),
    )
    trace = Trace({"block_size": 64}, (turns,))
    selected = select_turns(trace)
    mapping = build_block_token_map(
        [block for turn in selected for block in turn.input_blocks],
        block_size=64,
        vocab_size=1000,
        token_base=10,
    )
    requests = build_requests(
        selected,
        mapping,
        block_size=64,
        output_len=2,
        timestamp_mode="sequential",
        start_ms=10.0,
        gap_ms=5.0,
    )
    assert [request.timestamp for request in requests] == [10.0, 15.0, 20.0]
    assert [request.prompt_len for request in requests] == [192, 192, 64]
    assert [request.output_len for request in requests] == [2, 2, 2]
    assert requests[0].prompt[:128] == requests[1].prompt[:128]
    assert requests[0].prompt[128] != requests[1].prompt[128]

    flat = flat_simulation_trace(
        selected,
        block_size=64,
        timestamps=[request.timestamp for request in requests],
    )
    result = simulate(
        flat,
        CacheConfig(
            capacity_blocks=100,
            block_size=64,
            policy="lru",
            mode="radix",
            cache_scope="global",
        ),
    )
    # 2 shared blocks (128 tokens) out of 192 + 192 + 64 prompt tokens.
    assert result["summary"]["cache_hit_rate"] == pytest.approx(128 / 448)


def test_export_writes_jsonl_manifest_and_flat_trace() -> None:
    artifact_dir = ROOT / "results" / "runs" / f"test-autobench-{uuid.uuid4().hex}"
    try:
        from agentic_kvsim.trace import load_weka_jsonl

        trace = load_weka_jsonl(ROOT / "data/fixtures/synthetic_agentx.jsonl")
        output = artifact_dir / "workload.jsonl"
        manifest_path = artifact_dir / "manifest.json"
        flat_path = artifact_dir / "flat-trace.json"
        manifest = export_autobench(
            trace,
            output,
            max_requests=5,
            max_prompt_tokens=2000,
            output_len=1,
            manifest_out=manifest_path,
            simulation_trace_out=flat_path,
        )
        lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == manifest["selection"]["selected_requests"] == 5
        assert all(set(line) == {"prompt", "prompt_len", "output_len", "timestamp"} for line in lines)
        assert all(line["prompt_len"] == len(line["prompt"]) for line in lines)
        assert manifest["mapping"]["unique_blocks"] > 0
        assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
        flat = json.loads(flat_path.read_text(encoding="utf-8"))
        assert len(flat["conversations"]) == 5
        assert all(len(conversation) == 1 for conversation in flat["conversations"])

        first_bytes = output.read_bytes()
        export_autobench(
            trace,
            output,
            max_requests=5,
            max_prompt_tokens=2000,
            output_len=1,
        )
        assert output.read_bytes() == first_bytes
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
