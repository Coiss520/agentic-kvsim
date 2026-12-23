from __future__ import annotations

import json

import pytest

from agentic_kvsim.cli import main
from agentic_kvsim.request_compare import compare_request_records


def rows(cached: list[int]) -> list[dict]:
    return [
        {
            "conversation_index": 0,
            "session_id": "s1",
            "turn_index": index,
            "prompt_tokens": 4 if index == 0 else 13,
            "cached_tokens": value,
        }
        for index, value in enumerate(cached)
    ]


def test_compare_requests_reports_first_cached_divergence() -> None:
    result = compare_request_records(rows([0, 8]), rows([0, 4]))
    assert result["aligned_requests"] == 2
    assert result["cached_mismatches"] == 1
    first = result["first_cached_divergence"]
    assert first is not None
    assert first["turn_index"] == 1
    assert first["real_cached_tokens"] == 8
    assert first["sim_cached_tokens"] == 4
    assert first["cached_delta"] == -4


def test_compare_requests_handles_missing_rows() -> None:
    result = compare_request_records(rows([0, 8]), rows([0]))
    assert result["aligned_requests"] == 1
    assert result["missing_simulated"] == 1
    assert result["aligned_requests"] + result["missing_simulated"] == 2


def test_compare_requests_rejects_duplicate_keys() -> None:
    duplicated = rows([0, 8])
    duplicated[1]["turn_index"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        compare_request_records(duplicated, rows([0, 8]))


def test_compare_requests_cli(tmp_path) -> None:
    real_path = tmp_path / "real.json"
    sim_path = tmp_path / "sim.json"
    out_path = tmp_path / "comparison.json"
    real_path.write_text(
        json.dumps({"requests": rows([0, 8])}), encoding="utf-8"
    )
    sim_path.write_text(
        json.dumps({"requests": rows([0, 8])}), encoding="utf-8"
    )
    assert (
        main(
            [
                "compare-requests",
                "--real",
                str(real_path),
                "--sim",
                str(sim_path),
                "--output",
                str(out_path),
            ]
        )
        == 0
    )
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["cached_mismatches"] == 0
    assert payload["first_cached_divergence"] is None
