"""Deterministic trace-level splits for AgentX/Weka JSONL.

The split never separates turns of one trace/session, which would leak future
prefixes into the evaluation set.  Assignment is by a stable hash of
``seed:trace_id``; the source lines are copied byte-for-byte into the output
JSONL files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .trace import _iter_weka_trace_lines, _raw_requests


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _holdout_key(seed: str, trace_id: str) -> tuple[str, str]:
    return (hashlib.sha256(f"{seed}:{trace_id}".encode("utf-8")).hexdigest(), trace_id)


def split_weka_jsonl(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    holdout_fraction: float = 0.2,
    seed: str | int = 0,
) -> dict[str, Any]:
    """Split a Weka JSONL corpus by trace and write a manifest + two JSONL files."""

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in (0, 1)")

    meta_traces: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, raw_trace in _iter_weka_trace_lines(input_path, None):
        trace_id = raw_trace.get("id")
        if not isinstance(trace_id, str) or not trace_id:
            raise ValueError(f"{input_path}:{line_number}: missing non-empty trace id")
        if trace_id in seen_ids:
            raise ValueError(f"{input_path}:{line_number}: duplicate trace id {trace_id!r}")
        seen_ids.add(trace_id)

        requests = []
        input_tokens = 0
        output_tokens = 0
        for _session_id, request in _raw_requests(raw_trace):
            requests.append(request)
            input_tokens += int(request.get("in", 0) or 0)
            output_tokens += int(request.get("out", 0) or 0)
        meta_traces.append(
            {
                "line_number": line_number,
                "trace_id": trace_id,
                "requests": len(requests),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        )

    total = len(meta_traces)
    if total < 2:
        raise ValueError("need at least two traces to make a non-empty split")
    n_holdout = max(1, min(total - 1, round(total * holdout_fraction)))
    ordered = sorted(
        meta_traces,
        key=lambda item: _holdout_key(str(seed), item["trace_id"]),
    )
    holdout_ids = {item["trace_id"] for item in ordered[:n_holdout]}

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    holdout_path = output_dir / "holdout.jsonl"
    assignment = {
        item["line_number"]: (
            "holdout" if item["trace_id"] in holdout_ids else "train"
        )
        for item in meta_traces
    }
    source_bytes = input_path.stat().st_size
    source_sha256 = sha256_file(input_path)
    written = {"train": 0, "holdout": 0}

    with (
        input_path.open("rb") as source,
        train_path.open("wb") as train_out,
        holdout_path.open("wb") as holdout_out,
    ):
        for line_number, raw_line in enumerate(source, start=1):
            if not raw_line.strip():
                continue
            split = assignment.get(line_number)
            if split is None:
                raise ValueError(
                    f"source changed during split: unexpected line {line_number}"
                )
            target = train_out if split == "train" else holdout_out
            target.write(raw_line)
            written[split] += 1

    for split, count in written.items():
        expected = (
            sum(1 for item in meta_traces if item["trace_id"] in holdout_ids)
            if split == "holdout"
            else total - len(holdout_ids)
        )
        if count != expected:
            raise RuntimeError(
                f"{split} split wrote {count} traces, expected {expected}"
            )

    def summarize(trace_ids: set[str]) -> dict[str, Any]:
        selected = [item for item in meta_traces if item["trace_id"] in trace_ids]
        path = holdout_path if trace_ids == holdout_ids else train_path
        return {
            "file": path.name,
            "traces": len(selected),
            "requests": sum(item["requests"] for item in selected),
            "input_tokens": sum(item["input_tokens"] for item in selected),
            "output_tokens": sum(item["output_tokens"] for item in selected),
            "bytes": path.stat().st_size,
        }

    train_ids = seen_ids - holdout_ids
    manifest = {
        "schema_version": "agentx-split.v1",
        "split_rule": "trace-level; sorted by sha256('<seed>:<trace_id>'); first N to holdout",
        "seed": str(seed),
        "holdout_fraction": holdout_fraction,
        "source": {
            "file": input_path.name,
            "bytes": source_bytes,
            "sha256": source_sha256,
        },
        "total": {
            "traces": total,
            "requests": sum(item["requests"] for item in meta_traces),
            "input_tokens": sum(item["input_tokens"] for item in meta_traces),
            "output_tokens": sum(item["output_tokens"] for item in meta_traces),
        },
        "splits": {
            "train": summarize(train_ids),
            "holdout": summarize(holdout_ids),
        },
        "holdout_trace_ids": sorted(holdout_ids),
        "train_trace_ids": sorted(train_ids),
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
