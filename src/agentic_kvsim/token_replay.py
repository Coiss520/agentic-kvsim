"""Replay a timestamped Autobench token-ID workload against a live server.

This is the token-exact companion to the chat replayer.  It uses SGLang's
native ``/generate`` endpoint and the same Autobench JSONL format produced by
``export-autobench`` / ``simulate-hisim``, so a real server can be compared
with the official CPU simulator on the exact same input token IDs.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .replay import ReplayError, _post_json, extract_usage


@dataclass(frozen=True)
class TokenReplayConfig:
    base_url: str
    endpoint: str = "/generate"
    max_tokens: int | None = None
    temperature: float = 0.0
    timeout_s: float = 300.0
    limit: int | None = None
    respect_arrival: bool = False
    continue_on_error: bool = False
    api_key: str | None = None

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must not be empty")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be > 0 when supplied")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit must be > 0 when supplied")


def iter_autobench_requests(
    path: str | Path, *, limit: int | None = None
) -> Iterator[dict[str, Any]]:
    """Yield validated Autobench records without loading the full file."""

    input_path = Path(path)
    emitted = 0
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReplayError(
                    f"{input_path}:{line_number}: invalid JSON"
                ) from exc
            if not isinstance(record, dict):
                raise ReplayError(f"{input_path}:{line_number}: record is not an object")
            prompt = record.get("prompt")
            if not isinstance(prompt, list) or any(
                isinstance(token, bool) or not isinstance(token, int)
                for token in prompt
            ):
                raise ReplayError(
                    f"{input_path}:{line_number}: prompt must be a list of integer token IDs"
                )
            prompt_len = int(record.get("prompt_len", len(prompt)))
            if prompt_len != len(prompt):
                raise ReplayError(
                    f"{input_path}:{line_number}: prompt_len={prompt_len} "
                    f"does not match len(prompt)={len(prompt)}"
                )
            output_len = int(record.get("output_len", 1))
            if output_len < 0:
                raise ReplayError(
                    f"{input_path}:{line_number}: output_len must be >= 0"
                )
            timestamp = float(record.get("timestamp", 0.0))
            yield {
                "index": emitted,
                "prompt": prompt,
                "prompt_len": prompt_len,
                "output_len": output_len,
                "timestamp": timestamp,
            }
            emitted += 1
            if limit is not None and emitted >= limit:
                break


def _endpoint_url(config: TokenReplayConfig) -> str:
    if config.endpoint.startswith(("http://", "https://")):
        return config.endpoint
    return config.base_url.rstrip("/") + "/" + config.endpoint.lstrip("/")


def _public_config(config: TokenReplayConfig) -> dict[str, Any]:
    data = asdict(config)
    data.pop("api_key", None)
    return data


def replay_autobench(
    workload_path: str | Path,
    config: TokenReplayConfig,
) -> dict[str, Any]:
    """Send every Autobench prompt to a live server in file order."""

    url = _endpoint_url(config)
    run_start = time.monotonic()
    first_timestamp: float | None = None
    records: list[dict[str, Any]] = []
    attempts = 0
    successful = 0
    total_prompt_tokens = 0
    total_cached_tokens = 0
    cached_prompt_tokens = 0
    cached_missing = 0
    total_server_prompt_tokens = 0
    total_completion_tokens = 0

    for record in iter_autobench_requests(workload_path, limit=config.limit):
        attempts += 1
        if config.respect_arrival:
            if first_timestamp is None:
                first_timestamp = record["timestamp"]
            target_s = (record["timestamp"] - first_timestamp) / 1000.0
            delay = target_s - (time.monotonic() - run_start)
            if delay > 0:
                time.sleep(delay)
        request_output_len = (
            config.max_tokens
            if config.max_tokens is not None
            else max(1, record["output_len"])
        )
        payload = {
            "input_ids": record["prompt"],
            "sampling_params": {
                "max_new_tokens": request_output_len,
                "temperature": config.temperature,
            },
        }
        started = time.monotonic()
        try:
            response = _post_json(
                url,
                payload,
                timeout_s=config.timeout_s,
                api_key=config.api_key,
            )
            usage = extract_usage(response)
        except Exception as exc:
            if not config.continue_on_error:
                raise
            records.append(
                {
                    "request_index": record["index"],
                    "prompt_tokens": record["prompt_len"],
                    "output_len": request_output_len,
                    "timestamp_ms": record["timestamp"],
                    "latency_ms": (time.monotonic() - started) * 1000.0,
                    "status": "error",
                    "error": str(exc),
                }
            )
            continue

        successful += 1
        total_prompt_tokens += record["prompt_len"]
        server_prompt = usage["prompt_tokens"]
        cached = usage["cached_tokens"]
        if server_prompt is not None:
            total_server_prompt_tokens += int(server_prompt)
        if usage["completion_tokens"] is not None:
            total_completion_tokens += int(usage["completion_tokens"])
        if cached is None:
            cached_missing += 1
        else:
            total_cached_tokens += int(cached)
            cached_prompt_tokens += record["prompt_len"]
        records.append(
            {
                "request_index": record["index"],
                "prompt_tokens": record["prompt_len"],
                "server_prompt_tokens": server_prompt,
                "output_len": request_output_len,
                "completion_tokens": usage["completion_tokens"],
                "cached_tokens": cached,
                "cache_hit_rate": (
                    cached / record["prompt_len"]
                    if cached is not None and record["prompt_len"]
                    else None
                ),
                "timestamp_ms": record["timestamp"],
                "latency_ms": (time.monotonic() - started) * 1000.0,
                "status": "ok",
            }
        )
        if config.limit is not None and attempts >= config.limit:
            break

    if attempts == 0:
        raise ReplayError(f"workload has no requests: {workload_path}")

    successful_records = [r for r in records if r.get("status") == "ok"]
    failed_records = [r for r in records if r.get("status") != "ok"]
    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": _public_config(config),
        "workload": {
            "path": str(workload_path),
            "requests": attempts,
        },
        "summary": {
            "requests": attempts,
            "successful": len(successful_records),
            "failed": len(failed_records),
            "prompt_tokens": total_prompt_tokens,
            "cached_tokens": total_cached_tokens,
            "cache_hit_rate": (
                total_cached_tokens / cached_prompt_tokens
                if cached_prompt_tokens
                else None
            ),
            "cached_prompt_tokens": cached_prompt_tokens,
            "cached_tokens_missing": cached_missing,
            "server_prompt_tokens": total_server_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "wall_time_ms": (time.monotonic() - run_start) * 1000.0,
        },
        "requests": records,
    }
