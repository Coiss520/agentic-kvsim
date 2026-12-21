#!/usr/bin/env python3
"""Record real assistant replies into a message-format agentic trace.

The offline simulator and replayer need recorded assistant histories so that
both a real server and an offline simulation see the same token history.  This
script sequentially calls a live chat endpoint, records each assistant reply
into its turn's ``assistant_response`` field, and optionally writes a result
JSON with observed token/cache counts.

It is intentionally a standalone helper (like the Docker calibration scripts)
rather than part of the dependency-free package.  Run it only against a server
whose model/tokenizer you have pinned.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="message-format agentic-trace JSON")
    parser.add_argument("--output", required=True, help="annotated trace JSON to write")
    parser.add_argument("--result-out", default=None, help="optional observed-usage JSON")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--endpoint", default="/v1/chat/completions")
    parser.add_argument(
        "--model",
        default=None,
        help="model id to send; default: turn.model or '/model'",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="fixed max_tokens; default: per-turn output_tokens, else --default-max-tokens",
    )
    parser.add_argument("--default-max-tokens", type=int, default=8)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument(
        "--assistant-model-label",
        default="unspecified",
        help="recorded provenance label for the assistant generator",
    )
    parser.add_argument(
        "--server-label",
        default="unspecified",
        help="recorded provenance label for the server/runtime",
    )
    return parser.parse_args()


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    api_key: str | None,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:2000]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(str(exc)) from exc


def main() -> int:
    args = parse_args()
    source_path = Path(args.input)
    document = json.loads(source_path.read_text(encoding="utf-8-sig"))
    conversations = document.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise SystemExit("input must contain a non-empty top-level conversations list")

    base_url = args.base_url.rstrip("/")
    url = base_url + (args.endpoint if args.endpoint.startswith("/") else "/" + args.endpoint)
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    started = dt.datetime.now(dt.timezone.utc)

    requests: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "sessions": len(conversations),
        "requests": 0,
        "successful": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
    }

    for conversation in conversations:
        if not isinstance(conversation, list):
            raise SystemExit("each conversation must be a list of turns")
        history: list[dict[str, Any]] = []
        for turn in conversation:
            if not isinstance(turn, dict):
                raise SystemExit("each turn must be an object")
            new_messages = turn.get("messages") or []
            history.extend(new_messages)
            if args.max_tokens is not None:
                max_tokens = args.max_tokens
            else:
                max_tokens = int(turn.get("output_tokens") or args.default_max_tokens)
            model = args.model or turn.get("model") or "/model"
            payload = {
                "model": model,
                "messages": history,
                "max_tokens": max_tokens,
                "temperature": args.temperature,
                "stream": False,
                "return_cached_tokens_details": True,
            }
            request_record: dict[str, Any] = {
                "session_id": turn.get("session_id"),
                "turn_index": turn.get("turn_index"),
                "model": model,
                "requested_max_tokens": max_tokens,
                "status": "ok",
            }
            try:
                response = post_json(
                    url, payload, timeout=args.timeout, api_key=api_key
                )
                choices = response.get("choices") or []
                message = (choices[0].get("message") if choices else {}) or {}
                content = message.get("content")
                if not isinstance(content, str):
                    content = ""
                usage = response.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens", usage.get("cached_tokens"))
                completion = usage.get("completion_tokens")
                prompt_tokens = usage.get("prompt_tokens")
                turn["assistant_response"] = content
                if completion is not None:
                    turn["output_tokens"] = int(completion)
                else:
                    completion = turn.get("output_tokens")
                turn["observed_prompt_tokens"] = int(prompt_tokens or 0)
                turn["observed_completion_tokens"] = int(completion or 0)
                if cached is not None:
                    turn["observed_cached_tokens"] = int(cached)
                history.append({"role": "assistant", "content": content})
                request_record.update(
                    {
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached,
                        "completion_tokens": completion,
                        "finish_reason": (
                            choices[0].get("finish_reason") if choices else None
                        ),
                        "assistant_chars": len(content),
                        "assistant_sha256": hashlib.sha256(
                            content.encode("utf-8")
                        ).hexdigest(),
                    }
                )
                summary["successful"] += 1
                summary["prompt_tokens"] += int(prompt_tokens or 0)
                summary["cached_tokens"] += int(cached or 0)
                summary["completion_tokens"] += int(completion or 0)
            except Exception as exc:  # keep the error in the result and stop this conversation
                request_record.update({"status": "error", "error": str(exc)})
                summary["failed"] += 1
                requests.append(request_record)
                summary["requests"] += 1
                print(
                    f"recording failed at session={turn.get('session_id')} "
                    f"turn={turn.get('turn_index')}: {exc}",
                    file=sys.stderr,
                )
                break
            requests.append(request_record)
            summary["requests"] += 1
        if summary["failed"]:
            break

    if isinstance(document.get("metadata"), dict):
        stats = document["metadata"].get("statistics")
        if isinstance(stats, dict):
            total_output = sum(
                int(turn.get("output_tokens") or 0)
                for conversation in conversations
                for turn in conversation
            )
            total_turns = sum(len(conversation) for conversation in conversations)
            stats["total_output_tokens"] = total_output
            stats["mean_output_len"] = total_output / total_turns if total_turns else 0.0
        document["metadata"]["recorded_assistant_generation"] = {
            "recorded_on_utc": started.isoformat(),
            "assistant_model_label": args.assistant_model_label,
            "server_label": args.server_label,
            "base_url": args.base_url,
            "endpoint": args.endpoint,
            "temperature": args.temperature,
            "max_tokens_mode": (
                f"fixed={args.max_tokens}"
                if args.max_tokens is not None
                else f"per-turn output_tokens, default={args.default_max_tokens}"
            ),
            "successful_requests": summary["successful"],
            "failed_requests": summary["failed"],
            "total_prompt_tokens_observed": summary["prompt_tokens"],
            "total_completion_tokens_observed": summary["completion_tokens"],
            "total_cached_tokens_observed": summary["cached_tokens"],
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.result_out:
        result = {
            "tool": "scripts/record_message_assistants.py",
            "started_at_utc": started.isoformat(),
            "input": args.input,
            "output_trace": args.output,
            "config": {
                "base_url": args.base_url,
                "endpoint": args.endpoint,
                "temperature": args.temperature,
                "max_tokens_mode": (
                    f"fixed={args.max_tokens}"
                    if args.max_tokens is not None
                    else f"per-turn output_tokens, default={args.default_max_tokens}"
                ),
                "assistant_model_label": args.assistant_model_label,
                "server_label": args.server_label,
            },
            "summary": summary,
            "requests": requests,
        }
        result_path = Path(args.result_out)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(
        f"sessions={summary['sessions']} requests={summary['requests']} "
        f"successful={summary['successful']} failed={summary['failed']} "
        f"prompt_tokens={summary['prompt_tokens']} "
        f"cached_tokens={summary['cached_tokens']}"
    )
    print(f"wrote {args.output}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
