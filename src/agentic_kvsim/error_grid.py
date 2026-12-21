"""Acceptance error-grid calculation for simulation-vs-real hit rates.

The official Track 3.2 gate is in percentage points (pp):

* mean absolute error <= 2 pp and worst combination <= 5 pp (pass);
* mean absolute error <= 1 pp (excellent, after passing).

Input and output hit rates are fractions in ``[0, 1]``.  Error columns are in
percentage points: ``abs(simulated - real) * 100``.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PASS_MEAN_ABS_ERROR_PP = 2.0
PASS_MAX_ABS_ERROR_PP = 5.0
EXCELLENT_MEAN_ABS_ERROR_PP = 1.0

REQUIRED_INPUT_FIELDS = (
    "policy",
    "capacity_tokens",
    "simulated_hit_rate",
    "real_hit_rate",
)
OUTPUT_FIELDS = (
    "policy",
    "capacity_tokens",
    "capacity_blocks",
    "page_size",
    "simulated_hit_rate",
    "real_hit_rate",
    "signed_error_pp",
    "abs_error_pp",
    "simulation_source",
    "real_source",
    "note",
)


class ErrorGridError(ValueError):
    """The error-grid input or calculation is invalid."""


def _rate(value: Any, *, field: str, row: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ErrorGridError(f"row {row}: {field} must be a number") from exc
    if not math.isfinite(result):
        raise ErrorGridError(f"row {row}: {field} must be finite")
    if not 0.0 <= result <= 1.0:
        raise ErrorGridError(
            f"row {row}: {field} must be a hit-rate fraction in [0, 1], got {result}"
        )
    return result


def _positive_int(value: Any, *, field: str, row: int) -> int:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ErrorGridError(f"row {row}: {field} must be an integer") from exc
    if not math.isfinite(result) or not result.is_integer() or result <= 0:
        raise ErrorGridError(f"row {row}: {field} must be a positive integer")
    return int(result)


def _optional_positive_int(value: Any, *, field: str, row: int) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _positive_int(value, field=field, row=row)


def _normalize_row(raw: Mapping[str, Any], row_number: int) -> dict[str, Any]:
    policy = str(raw.get("policy") or "").strip().lower()
    if not policy:
        raise ErrorGridError(f"row {row_number}: policy must not be empty")
    capacity_tokens = _positive_int(
        raw.get("capacity_tokens"), field="capacity_tokens", row=row_number
    )
    capacity_blocks = _optional_positive_int(
        raw.get("capacity_blocks"), field="capacity_blocks", row=row_number
    )
    page_size = _optional_positive_int(
        raw.get("page_size"), field="page_size", row=row_number
    )
    simulated = _rate(
        raw.get("simulated_hit_rate"),
        field="simulated_hit_rate",
        row=row_number,
    )
    real = _rate(
        raw.get("real_hit_rate"),
        field="real_hit_rate",
        row=row_number,
    )
    signed_error_pp = (simulated - real) * 100.0
    return {
        "policy": policy,
        "capacity_tokens": capacity_tokens,
        "capacity_blocks": capacity_blocks,
        "page_size": page_size,
        "simulated_hit_rate": simulated,
        "real_hit_rate": real,
        "signed_error_pp": signed_error_pp,
        "abs_error_pp": abs(signed_error_pp),
        "simulation_source": str(raw.get("simulation_source") or ""),
        "real_source": str(raw.get("real_source") or ""),
        "note": str(raw.get("note") or ""),
    }


def _group_summary(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    buckets: dict[Any, list[Mapping[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(row[field], []).append(row)
    summary: dict[str, Any] = {}
    for key, members in sorted(buckets.items(), key=lambda item: str(item[0])):
        summary[str(key)] = {
            "n_combos": len(members),
            "mean_abs_error_pp": sum(r["abs_error_pp"] for r in members) / len(members),
            "max_abs_error_pp": max(r["abs_error_pp"] for r in members),
        }
    return summary


def compute_error_grid(
    input_rows: Iterable[Mapping[str, Any]],
    *,
    required_policies: Sequence[str] | None = None,
    required_capacities_tokens: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Normalize rows, compute percentage-point errors, and apply gates."""

    rows = [
        _normalize_row(raw, row_number)
        for row_number, raw in enumerate(input_rows, start=1)
    ]
    if not rows:
        raise ErrorGridError("error grid must contain at least one row")

    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        key = (
            row["policy"],
            row["capacity_tokens"],
            row["capacity_blocks"],
            row["page_size"],
        )
        if key in seen:
            raise ErrorGridError(f"duplicate policy/capacity row: {key}")
        seen.add(key)

    required_policy_values: list[str] = []
    required_capacity_values: list[int] = []
    grid_complete: bool | None = None
    missing: list[dict[str, Any]] = []
    if (required_policies is None) != (required_capacities_tokens is None):
        raise ErrorGridError(
            "required_policies and required_capacities_tokens must be provided together"
        )
    if required_policies is not None and required_capacities_tokens is not None:
        required_policy_values = sorted(
            {str(policy).strip().lower() for policy in required_policies}
        )
        required_capacity_values = sorted(
            {_positive_int(capacity, field="required_capacities_tokens", row=0)
             for capacity in required_capacities_tokens}
        )
        present = {(row["policy"], row["capacity_tokens"]) for row in rows}
        for policy in required_policy_values:
            for capacity in required_capacity_values:
                if (policy, capacity) not in present:
                    missing.append(
                        {"policy": policy, "capacity_tokens": capacity}
                    )
        grid_complete = not missing

    mean_abs = sum(row["abs_error_pp"] for row in rows) / len(rows)
    max_abs = max(row["abs_error_pp"] for row in rows)
    mean_signed = sum(row["signed_error_pp"] for row in rows) / len(rows)
    worst = max(rows, key=lambda row: row["abs_error_pp"])
    threshold_pass = (
        mean_abs <= PASS_MEAN_ABS_ERROR_PP
        and max_abs <= PASS_MAX_ABS_ERROR_PP
    )
    threshold_excellent = threshold_pass and mean_abs <= EXCELLENT_MEAN_ABS_ERROR_PP
    completeness_gate = grid_complete is not False
    passed = threshold_pass and completeness_gate
    excellent = threshold_excellent and completeness_gate

    return {
        "n_combos": len(rows),
        "mean_abs_error_pp": mean_abs,
        "max_abs_error_pp": max_abs,
        "mean_signed_error_pp": mean_signed,
        "worst_combo": {
            "policy": worst["policy"],
            "capacity_tokens": worst["capacity_tokens"],
            "capacity_blocks": worst["capacity_blocks"],
            "page_size": worst["page_size"],
            "abs_error_pp": worst["abs_error_pp"],
        },
        "thresholds": {
            "pass_mean_abs_error_pp": PASS_MEAN_ABS_ERROR_PP,
            "pass_max_abs_error_pp": PASS_MAX_ABS_ERROR_PP,
            "excellent_mean_abs_error_pp": EXCELLENT_MEAN_ABS_ERROR_PP,
        },
        "threshold_pass": threshold_pass,
        "threshold_excellent": threshold_excellent,
        "required_policies": required_policy_values,
        "required_capacities_tokens": required_capacity_values,
        "grid_complete": grid_complete,
        "missing_combinations": missing,
        "pass": passed,
        "excellent": excellent,
        "rows": rows,
        "by_policy": _group_summary(rows, "policy"),
        "by_capacity": _group_summary(rows, "capacity_tokens"),
    }


def read_error_grid_csv(path: str | Path) -> list[dict[str, str]]:
    """Read the flat input CSV."""

    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = [field for field in REQUIRED_INPUT_FIELDS if field not in fields]
        if missing:
            raise ErrorGridError(
                f"{path}: missing required columns: {', '.join(missing)}"
            )
        return [dict(row) for row in reader]


def write_error_grid_csv(
    rows: Sequence[Mapping[str, Any]], path: str | Path
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in OUTPUT_FIELDS})


def write_error_grid_json(summary: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
