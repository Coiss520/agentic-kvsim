"""Compare per-request cached-token series from real and simulated runs.

The official 3.2 check asks for the first request where simulated and real
``cached_tokens`` diverge, then an inspection of the cache state at that point.
This module provides the deterministic alignment and first-divergence report;
full cache-content dumps are a separate simulator diagnostic.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _request_key(row: Mapping[str, Any], index: int) -> tuple[Any, ...]:
    conversation = row.get("conversation_index")
    turn = row.get("turn_index")
    if isinstance(conversation, int) and isinstance(turn, int):
        return ("ct", conversation, turn)
    session = row.get("session_id")
    if session is not None and turn is not None:
        return ("st", str(session), turn)
    return ("index", index)


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def compare_request_records(
    real_records: Sequence[Mapping[str, Any]],
    sim_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Align two request series and report count differences.

    Both inputs are ordered row lists from replay/simulation artifacts.  Rows
    are aligned by (conversation_index, turn_index) when available, otherwise
    by session id/turn index, otherwise by position.
    """

    real_keys = [_request_key(row, index) for index, row in enumerate(real_records)]
    sim_keys = [_request_key(row, index) for index, row in enumerate(sim_records)]
    real_index = {key: index for index, key in enumerate(real_keys)}
    sim_index = {key: index for index, key in enumerate(sim_keys)}
    if len(real_index) != len(real_keys):
        raise ValueError("real request records contain duplicate alignment keys")
    if len(sim_index) != len(sim_keys):
        raise ValueError("simulated request records contain duplicate alignment keys")

    rows: list[dict[str, Any]] = []
    cached_mismatches = 0
    prompt_mismatches = 0
    first_cached_divergence: dict[str, Any] | None = None
    first_prompt_divergence: dict[str, Any] | None = None
    for key, real_row in zip(real_keys, real_records):
        sim_at = sim_index.get(key)
        if sim_at is None:
            rows.append(
                {
                    "key": list(key),
                    "status": "missing_sim",
                    "real": dict(real_row),
                    "sim": None,
                }
            )
            continue
        sim_row = sim_records[sim_at]
        real_cached = _as_int(real_row.get("cached_tokens"))
        sim_cached = _as_int(sim_row.get("cached_tokens"))
        real_prompt = _as_int(real_row.get("prompt_tokens"))
        sim_prompt = _as_int(sim_row.get("prompt_tokens"))
        cached_match = real_cached == sim_cached
        prompt_match = real_prompt == sim_prompt
        if not cached_match:
            cached_mismatches += 1
        if not prompt_match:
            prompt_mismatches += 1
        row = {
            "key": list(key),
            "session_id": real_row.get("session_id", sim_row.get("session_id")),
            "turn_index": real_row.get("turn_index", sim_row.get("turn_index")),
            "model": real_row.get("model", sim_row.get("model")),
            "real_prompt_tokens": real_prompt,
            "sim_prompt_tokens": sim_prompt,
            "prompt_match": prompt_match,
            "real_cached_tokens": real_cached,
            "sim_cached_tokens": sim_cached,
            "cached_match": cached_match,
            "cached_delta": (
                sim_cached - real_cached
                if sim_cached is not None and real_cached is not None
                else None
            ),
            "status": "compared",
        }
        rows.append(row)
        if not cached_match and first_cached_divergence is None:
            first_cached_divergence = {
                "row_index": len(rows) - 1,
                **row,
            }
        if not prompt_match and first_prompt_divergence is None:
            first_prompt_divergence = {
                "row_index": len(rows) - 1,
                **row,
            }

    missing_real = [
        key for key in sim_keys if key not in real_index
    ]
    return {
        "real_requests": len(real_records),
        "simulated_requests": len(sim_records),
        "aligned_requests": sum(1 for row in rows if row["status"] == "compared"),
        "missing_simulated": sum(1 for row in rows if row["status"] == "missing_sim"),
        "missing_real": len(missing_real),
        "prompt_mismatches": prompt_mismatches,
        "cached_mismatches": cached_mismatches,
        "first_cached_divergence": first_cached_divergence,
        "first_prompt_divergence": first_prompt_divergence,
        "rows": rows,
    }
