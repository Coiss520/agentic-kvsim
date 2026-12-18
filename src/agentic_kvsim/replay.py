"""Closed-loop multi-turn replay against an OpenAI-compatible chat server.

The replayer is intentionally small and dependency-free.  Each session sends
one turn, waits for the response, appends an assistant message to its own
history, optionally waits for the tool interval, and only then sends the next
turn.  It does not conflate sessions or continue a turn before the previous
response has arrived.

It records the server-reported OpenAI usage fields, including
``usage.prompt_tokens_details.cached_tokens`` when the server runs with cache
reporting enabled.  Request/response bodies can be large; the durable records
store scalar metrics and hashes/lengths rather than full assistant text.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .trace import Trace, Turn


class ReplayError(RuntimeError):
    """A replay request failed or the server returned an unusable payload."""


@dataclass(frozen=True)
class ReplayConfig:
    base_url: str
    model: str = "default"
    endpoint: str = "/v1/chat/completions"
    max_tokens: int = 16
    temperature: float = 0.0
    timeout_s: float = 120.0
    max_concurrency: int = 1
    respect_arrival_offsets: bool = False
    use_recorded_assistant: bool = False
    api_key: str | None = None
    return_cached_tokens_details: bool = True
    use_recorded_output_len: bool = False

    def __post_init__(self) -> None:
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be > 0")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")


def _numeric(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_usage(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract prompt/completion/cached token usage from several SGLang shapes."""

    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        usage = {}
    meta_info = payload.get("meta_info")
    if not isinstance(meta_info, Mapping):
        meta_info = {}

    prompt_tokens = _numeric(usage.get("prompt_tokens"))
    if prompt_tokens is None:
        prompt_tokens = _numeric(meta_info.get("prompt_tokens"))
    completion_tokens = _numeric(usage.get("completion_tokens"))
    if completion_tokens is None:
        completion_tokens = _numeric(meta_info.get("completion_tokens"))

    cached_tokens: int | None = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping):
        cached_tokens = _numeric(details.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _numeric(usage.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _numeric(payload.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _numeric(meta_info.get("cached_tokens"))

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "raw_usage": copy.deepcopy(dict(usage)) if usage else {},
    }


def _assistant_message(payload: Mapping[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ReplayError("response has no choices")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ReplayError("response choice is not an object")
    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ReplayError("response choice has no message")
    normalized = copy.deepcopy(dict(message))
    normalized.setdefault("role", "assistant")
    return normalized


def _message_chars(message: Mapping[str, Any]) -> int:
    content = message.get("content")
    if isinstance(content, str):
        return len(content)
    if content is None:
        return 0
    return len(json.dumps(content, ensure_ascii=False))


def _chat_completion_url(config: ReplayConfig) -> str:
    if config.endpoint.startswith(("http://", "https://")):
        return config.endpoint
    return config.base_url.rstrip("/") + "/" + config.endpoint.lstrip("/")


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float,
    api_key: str | None,
) -> Mapping[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise ReplayError(f"HTTP {exc.code}: {detail}") from exc
    except Exception as exc:  # network/timeout errors
        raise ReplayError(f"request failed: {exc}") from exc
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReplayError("server returned non-JSON response") from exc
    if not isinstance(decoded, Mapping):
        raise ReplayError("server response is not a JSON object")
    return decoded


def _public_config(config: ReplayConfig) -> dict[str, Any]:
    data = asdict(config)
    data.pop("api_key", None)
    return data


def _wait_until_schedule(
    target_elapsed_ms: float,
    *,
    run_start: float,
    sleep: Any = time.sleep,
) -> None:
    delay = target_elapsed_ms / 1000.0 - (time.monotonic() - run_start)
    if delay > 0:
        sleep(delay)


def _replay_session(
    conversation: Sequence[Turn],
    *,
    conversation_index: int,
    config: ReplayConfig,
    run_start: float,
    initial_offset_ms: float,
    stop_event: threading.Event,
) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    url = _chat_completion_url(config)

    if config.respect_arrival_offsets:
        _wait_until_schedule(initial_offset_ms, run_start=run_start)

    for turn_index, turn in enumerate(conversation):
        if turn_index > 0:
            if turn.tool_wait_ms > 0:
                time.sleep(turn.tool_wait_ms / 1000.0)
            if stop_event.is_set():
                break

        history.extend(copy.deepcopy(list(turn.messages)))
        request_started = time.monotonic()
        model = turn.model or config.model
        request_max_tokens = config.max_tokens
        if config.use_recorded_output_len and turn.output_tokens > 0:
            request_max_tokens = turn.output_tokens
        payload = {
            "model": model,
            "messages": copy.deepcopy(history),
            "max_tokens": request_max_tokens,
            "temperature": config.temperature,
            "stream": False,
        }
        if config.return_cached_tokens_details:
            # SGLang's OpenAI routes emit usage.prompt_tokens_details.cached_tokens
            # only when the caller asks for cache details.
            payload["return_cached_tokens_details"] = True
        record: dict[str, Any] = {
            "conversation_index": conversation_index,
            "session_id": turn.session_id,
            "turn_index": turn.turn_index,
            "model": model,
            "requested_max_tokens": request_max_tokens,
            "status": "ok",
        }
        try:
            response = _post_json(
                url,
                payload,
                timeout_s=config.timeout_s,
                api_key=config.api_key,
            )
            assistant = _assistant_message(response)
            usage = extract_usage(response)
            choice = response.get("choices", [{}])[0]  # type: ignore[index]
            reply_content = assistant.get("content")
            reply_text = reply_content if isinstance(reply_content, str) else ""
            record.update(
                {
                    "latency_ms": (time.monotonic() - request_started) * 1000.0,
                    "finish_reason": choice.get("finish_reason")
                    if isinstance(choice, Mapping)
                    else None,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "cached_tokens": usage["cached_tokens"],
                    "cache_hit_rate": (
                        usage["cached_tokens"] / usage["prompt_tokens"]
                        if usage["prompt_tokens"]
                        and usage["cached_tokens"] is not None
                        else None
                    ),
                    "assistant_chars": _message_chars(assistant),
                    "assistant_sha256": hashlib.sha256(
                        reply_text.encode("utf-8")
                    ).hexdigest(),
                    "raw_usage": usage["raw_usage"],
                    "recorded_assistant_used": False,
                }
            )
        except Exception as exc:  # record one failed turn, stop this session
            record.update(
                {
                    "status": "error",
                    "latency_ms": (time.monotonic() - request_started) * 1000.0,
                    "error": str(exc),
                }
            )
            records.append(record)
            break

        if config.use_recorded_assistant and turn.assistant_response is not None:
            assistant = {"role": "assistant", "content": turn.assistant_response}
            record["recorded_assistant_used"] = True
        history.append(copy.deepcopy(assistant))
        records.append(record)

    return records


def replay_trace(
    trace: Trace,
    config: ReplayConfig,
    *,
    max_concurrency: int | None = None,
) -> dict[str, Any]:
    """Replay all conversations; each session stays closed-loop and independent."""

    conversations = list(trace.conversations)
    if not conversations:
        raise ValueError("trace has no conversations")
    for turn in trace.iter_turns():
        if not turn.messages:
            raise ValueError(
                f"session {turn.session_id} turn {turn.turn_index} has no messages; "
                "a text/token bridge is required before live chat replay"
            )

    effective_concurrency = max_concurrency or config.max_concurrency
    if effective_concurrency <= 0:
        raise ValueError("max_concurrency must be > 0")
    config = replace(config, max_concurrency=effective_concurrency)

    first_arrivals = [
        conv[0].arrival_ms if conv else 0.0 for conv in conversations
    ]
    arrival_base = min(first_arrivals)
    run_start = time.monotonic()
    stop_event = threading.Event()
    by_conversation: dict[int, list[dict[str, Any]]] = {}

    with ThreadPoolExecutor(max_workers=effective_concurrency) as pool:
        futures = {
            pool.submit(
                _replay_session,
                conv,
                conversation_index=index,
                config=config,
                run_start=run_start,
                initial_offset_ms=max(0.0, first_arrivals[index] - arrival_base),
                stop_event=stop_event,
            ): index
            for index, conv in enumerate(conversations)
        }
        for future, index in futures.items():
            try:
                by_conversation[index] = future.result()
            except Exception as exc:
                by_conversation[index] = [
                    {
                        "conversation_index": index,
                        "session_id": conversations[index][0].session_id,
                        "turn_index": 0,
                        "status": "error",
                        "error": str(exc),
                    }
                ]

    flat_records: list[dict[str, Any]] = []
    for index in range(len(conversations)):
        flat_records.extend(by_conversation.get(index, []))
    wall_ms = (time.monotonic() - run_start) * 1000.0

    successful = [r for r in flat_records if r.get("status") == "ok"]
    failed = [r for r in flat_records if r.get("status") != "ok"]
    prompt_tokens = sum(
        r.get("prompt_tokens") or 0 for r in successful if r.get("prompt_tokens") is not None
    )
    cached_tokens = sum(
        r.get("cached_tokens") or 0
        for r in successful
        if r.get("cached_tokens") is not None
    )
    with_cached = [r for r in successful if r.get("cached_tokens") is not None]
    missing_cached = len(successful) - len(with_cached)
    cache_hit_rate = None
    cached_prompt_tokens = sum(
        r.get("prompt_tokens") or 0
        for r in with_cached
        if r.get("prompt_tokens") is not None
    )
    if with_cached and cached_prompt_tokens > 0:
        cache_hit_rate = cached_tokens / cached_prompt_tokens

    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": _public_config(config),
        "trace": {
            "metadata": trace.metadata,
            "conversations": len(conversations),
            "turns": len(list(trace.iter_turns())),
        },
        "summary": {
            "sessions": len(conversations),
            "requests": len(flat_records),
            "successful": len(successful),
            "failed": len(failed),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "cache_hit_rate": cache_hit_rate,
            "cached_tokens_missing": missing_cached,
            "wall_time_ms": wall_ms,
        },
        "requests": flat_records,
    }
