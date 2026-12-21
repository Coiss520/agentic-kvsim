from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from agentic_kvsim.cli import main
from agentic_kvsim.error_grid import (
    ErrorGridError,
    compute_error_grid,
)

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ["lru", "slru", "tlru", "priority"]


def _row(policy: str, simulated: float, real: float) -> dict:
    return {
        "policy": policy,
        "capacity_tokens": 1024,
        "simulated_hit_rate": simulated,
        "real_hit_rate": real,
    }


def test_error_grid_excellent_threshold() -> None:
    summary = compute_error_grid(
        [
            _row("lru", 0.80, 0.81),
            _row("slru", 0.80, 0.805),
            _row("tlru", 0.80, 0.793),
            _row("priority", 0.80, 0.792),
        ],
        required_policies=POLICIES,
        required_capacities_tokens=[1024],
    )
    assert summary["n_combos"] == 4
    assert summary["mean_abs_error_pp"] == pytest.approx(0.75)
    assert summary["max_abs_error_pp"] == pytest.approx(1.0)
    assert summary["mean_signed_error_pp"] == pytest.approx(0.0)
    assert summary["threshold_pass"] is True
    assert summary["threshold_excellent"] is True
    assert summary["grid_complete"] is True
    assert summary["pass"] is True
    assert summary["excellent"] is True


def test_error_grid_pass_without_excellent_and_max_failure() -> None:
    just_pass = compute_error_grid(
        [_row(policy, 0.80, 0.815) for policy in POLICIES],
        required_policies=POLICIES,
        required_capacities_tokens=[1024],
    )
    assert just_pass["mean_abs_error_pp"] == pytest.approx(1.5)
    assert just_pass["threshold_pass"] is True
    assert just_pass["threshold_excellent"] is False
    assert just_pass["pass"] is True
    assert just_pass["excellent"] is False

    max_failure = compute_error_grid(
        [
            _row("lru", 0.80, 0.80),
            _row("slru", 0.80, 0.80),
            _row("tlru", 0.80, 0.80),
            _row("priority", 0.86, 0.80),
        ],
        required_policies=POLICIES,
        required_capacities_tokens=[1024],
    )
    assert max_failure["mean_abs_error_pp"] == pytest.approx(1.5)
    assert max_failure["max_abs_error_pp"] == pytest.approx(6.0)
    assert max_failure["threshold_pass"] is False
    assert max_failure["pass"] is False


def test_error_grid_detects_missing_and_duplicate_combinations() -> None:
    incomplete = compute_error_grid(
        [_row("lru", 0.8, 0.8)],
        required_policies=POLICIES,
        required_capacities_tokens=[1024, 2048],
    )
    assert incomplete["grid_complete"] is False
    assert len(incomplete["missing_combinations"]) == 7
    assert incomplete["pass"] is False

    with pytest.raises(ErrorGridError, match="duplicate"):
        compute_error_grid(
            [
                _row("lru", 0.8, 0.8),
                _row("lru", 0.7, 0.7),
            ]
        )
    with pytest.raises(ErrorGridError, match="hit-rate fraction"):
        compute_error_grid([_row("lru", 1.2, 0.8)])


def test_error_grid_csv_and_cli_round_trip() -> None:
    artifact_dir = ROOT / "results" / "runs" / "test-error-grid"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    input_path = artifact_dir / "input.csv"
    output_csv = artifact_dir / "error-grid.csv"
    output_json = artifact_dir / "error-grid-summary.json"
    rows = [
        _row("lru", 0.80, 0.81),
        _row("slru", 0.80, 0.805),
        _row("tlru", 0.80, 0.793),
        _row("priority", 0.80, 0.792),
    ]
    try:
        with input_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        exit_code = main(
            [
                "error-grid",
                "--input",
                str(input_path),
                "--output-csv",
                str(output_csv),
                "--output-json",
                str(output_json),
                "--require-policies",
                *POLICIES,
                "--require-capacities-tokens",
                "1024",
            ]
        )
        assert exit_code == 0
        summary = json.loads(output_json.read_text(encoding="utf-8"))
        assert summary["pass"] is True
        assert summary["excellent"] is True
        assert summary["grid_complete"] is True
        assert "abs_error_pp" in output_csv.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
