from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import pytest

from agentic_kvsim.split import split_weka_jsonl

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/fixtures/synthetic_agentx.jsonl"


def _ids(path: Path) -> set[str]:
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["id"])
    return ids


def test_split_is_trace_level_byte_preserving_and_reproducible() -> None:
    artifact_dir = ROOT / "results" / "runs" / f"test-split-{uuid.uuid4().hex}"
    try:
        manifest = split_weka_jsonl(
            FIXTURE,
            artifact_dir,
            holdout_fraction=1 / 3,
            seed=7,
        )
        assert manifest["total"]["traces"] == 3
        assert manifest["total"]["requests"] == 13
        assert manifest["total"]["input_tokens"] == 5376
        assert manifest["splits"]["holdout"]["traces"] == 1
        assert manifest["splits"]["train"]["traces"] == 2
        assert manifest["source"]["sha256"] == hashlib.sha256(
            FIXTURE.read_bytes()
        ).hexdigest()

        train_ids = _ids(artifact_dir / "train.jsonl")
        holdout_ids = _ids(artifact_dir / "holdout.jsonl")
        assert train_ids.isdisjoint(holdout_ids)
        assert train_ids | holdout_ids == _ids(FIXTURE)

        expected_holdout = sorted(
            _ids(FIXTURE),
            key=lambda trace_id: (
                hashlib.sha256(f"7:{trace_id}".encode()).hexdigest(),
                trace_id,
            ),
        )[0]
        assert holdout_ids == {expected_holdout}

        second_dir = Path(str(artifact_dir) + "-second")
        second = split_weka_jsonl(
            FIXTURE,
            second_dir,
            holdout_fraction=1 / 3,
            seed=7,
        )
        assert second["holdout_trace_ids"] == manifest["holdout_trace_ids"]

        original_lines = {
            line for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line
        }
        split_lines = {
            line
            for path in (artifact_dir / "train.jsonl", artifact_dir / "holdout.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        }
        assert split_lines == original_lines
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        shutil.rmtree(Path(str(artifact_dir) + "-second"), ignore_errors=True)


def test_split_rejects_invalid_fraction() -> None:
    artifact_dir = ROOT / "results" / "runs" / f"test-split-{uuid.uuid4().hex}"
    try:
        with pytest.raises(ValueError, match="holdout_fraction"):
            split_weka_jsonl(FIXTURE, artifact_dir, holdout_fraction=0.0)
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
