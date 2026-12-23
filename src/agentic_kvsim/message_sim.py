"""Offline page-cache simulation for message-format agentic traces.

The cache-level simulator consumes pre-tokenized block IDs.  The SGLang
``agentic-trace`` format instead carries per-turn message deltas and, for
reconciliation runs, recorded assistant replies.  This module reconstructs the
actual chat prompt with a HuggingFace chat template, models full-page prefix
matches, and then inserts the recorded assistant-message tokens into the cache
after each request.

The implementation is intentionally narrow and explicit:

* pages are matched only as complete prompts (page-granular matching);
* recorded assistant replies are required for every turn except the final turn;
* assistant tokens are derived by rendering the recorded assistant message with
  the same chat template used for the next prompt (this includes end-of-turn
  template tokens);
* request order follows ``Trace.ordered_requests`` (arrival order with stable
  ties); the active request's complete pages are pinned during its cache
  accesses;
* there is no concurrent session interleaving inside this module and no
  SGLang scheduler/admission/preemption model.

This is the message-level reference path that bridges the replayer and the
official HiSim engine.  The official target is a HiSim extension for message
and session replay; see the track README for the remaining upstream gap.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any, Mapping, Sequence

from .cache import CacheConfig, PrefixCache
from .radix_cache import RadixPrefixCache
from .trace import Trace


def _extract_token_ids(encoded: Any) -> tuple[int, ...]:
    """Normalize the return shapes of HF ``apply_chat_template``."""

    value = encoded
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, Mapping) and "input_ids" in value:
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if value and isinstance(value[0], Sequence) and not isinstance(
            value[0], (str, bytes)
        ):
            if len(value) != 1:
                raise ValueError(
                    "apply_chat_template returned a batch; pass a single message list"
                )
            value = value[0]
        tokens = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(
                    "apply_chat_template returned non-integer token IDs; "
                    "use tokenize=True on a chat tokenizer"
                )
            tokens.append(int(item))
        return tuple(tokens)
    raise ValueError(
        "could not extract input_ids from apply_chat_template; "
        "use tokenize=True on a chat tokenizer"
    )


def _render_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> tuple[int, ...]:
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("the supplied tokenizer has no apply_chat_template method")
    try:
        encoded = tokenizer.apply_chat_template(
            list(messages),
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
        )
    except TypeError as exc:
        raise ValueError(
            "the tokenizer chat template does not accept tokenize/add_generation_prompt"
        ) from exc
    return _extract_token_ids(encoded)


def _page_keys(token_ids: Sequence[int], *, page_size: int) -> tuple[tuple[int, ...], ...]:
    if page_size < 1:
        raise ValueError("page_size must be >= 1")
    return tuple(
        tuple(token_ids[index : index + page_size])
        for index in range(0, len(token_ids) - page_size + 1, page_size)
    )


def _starts_with(prefix: Sequence[int], whole: Sequence[int]) -> bool:
    return len(prefix) <= len(whole) and tuple(whole[: len(prefix)]) == tuple(prefix)


def _make_cache(config: CacheConfig) -> Any:
    if config.mode == "block":
        return PrefixCache(config)
    if config.mode == "radix":
        return RadixPrefixCache(config)
    raise ValueError(f"unsupported cache mode: {config.mode}")


def simulate_messages(
    trace: Trace,
    tokenizer: Any,
    config: CacheConfig,
    *,
    collect_requests: bool = False,
) -> dict[str, Any]:
    """Run one policy/capacity configuration over recorded message histories.

    The trace must contain message-only turns.  Any non-final turn whose
    ``assistant_response`` is missing raises ``ValueError`` because the next
    prompt cannot be reconstructed consistently.  A final turn may omit its
    assistant reply; its output pages then cannot be inserted.
    """

    conversations = list(trace.conversations)
    if not conversations:
        raise ValueError("trace has no conversations")
    conversation_lengths = [len(conversation) for conversation in conversations]
    conversation_index_by_turn: dict[int, int] = {}
    for conversation_index, conversation in enumerate(conversations):
        for turn in conversation:
            conversation_index_by_turn[id(turn)] = conversation_index
    histories: dict[int, list[dict[str, Any]]] = {
        index: [] for index in range(len(conversations))
    }
    previous_full_ids: dict[int, tuple[int, ...]] = {}
    processed_turns: dict[int, int] = {index: 0 for index in range(len(conversations))}

    caches: dict[str, Any] = {}
    by_model: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    prompt_tokens = 0
    hit_tokens = 0
    assistant_output_tokens = 0
    request_count = 0
    page_size = config.block_size

    for request_id, turn in enumerate(trace.ordered_requests(), start=1):
        conversation_index = conversation_index_by_turn.get(id(turn))
        if conversation_index is None:
            raise ValueError("ordered_requests returned a turn outside the trace")
        conversation_length = conversation_lengths[conversation_index]
        turn_index = int(turn.turn_index)
        if turn_index != processed_turns[conversation_index]:
            raise ValueError(
                f"session {turn.session_id}: turns must be processed in order; "
                f"expected turn {processed_turns[conversation_index]}, got {turn_index}"
            )
        if turn_index < conversation_length - 1 and turn.assistant_response is None:
            raise ValueError(
                f"session {turn.session_id} turn {turn_index}: a recorded "
                "assistant_response is required before a later turn"
            )

        history = histories[conversation_index]
        history.extend(copy.deepcopy(list(turn.messages)))
        if not history:
            raise ValueError(
                f"session {turn.session_id} turn {turn.turn_index}: no messages in "
                "conversation history"
            )
        prompt_ids = _render_ids(
            tokenizer, history, add_generation_prompt=True
        )
        previous = previous_full_ids.get(conversation_index)
        if previous is not None and not _starts_with(previous, prompt_ids):
            raise ValueError(
                f"session {turn.session_id} turn {turn.turn_index}: chat template "
                "is not prefix-stable across recorded assistant history"
            )

        output_ids: tuple[int, ...] = ()
        output_source = "none"
        if turn.assistant_response is not None:
            assistant_message = {
                "role": "assistant",
                "content": turn.assistant_response,
            }
            full_history = history + [assistant_message]
            full_ids = _render_ids(
                tokenizer, full_history, add_generation_prompt=False
            )
            if not _starts_with(prompt_ids, full_ids):
                raise ValueError(
                    f"session {turn.session_id} turn {turn.turn_index}: rendering "
                    "the assistant message did not preserve the prompt prefix"
                )
            output_ids = tuple(full_ids[len(prompt_ids) :])
            output_source = "recorded_text_chat_template"
            history.append(copy.deepcopy(assistant_message))
            previous_full_ids[conversation_index] = full_ids

        model_label = turn.model or "<unknown>"
        cache_key = "__global__" if config.cache_scope == "global" else model_label
        cache = caches.get(cache_key)
        if cache is None:
            cache = _make_cache(config)
            caches[cache_key] = cache

        prompt_pages = _page_keys(prompt_ids, page_size=page_size)
        combined_pages = _page_keys(
            tuple(prompt_ids) + output_ids, page_size=page_size
        )
        access_time = float(request_id)
        cache.pin_blocks(combined_pages)
        try:
            prompt_result = cache.access(
                prompt_pages,
                prompt_tokens=len(prompt_ids),
                access_time=access_time,
                priority=turn.priority,
            )
            output_evicted = 0
            if len(combined_pages) > len(prompt_pages):
                # The second access inserts pages completed by the recorded
                # assistant tokens.  It must not count a second request match or
                # touch matched-node hit counters.
                output_result = cache.access(
                    combined_pages,
                    prompt_tokens=0,
                    access_time=access_time,
                    priority=turn.priority,
                    count_match=False,
                )
                output_evicted = output_result["evicted_blocks"]
        except RuntimeError as exc:
            raise ValueError(
                f"session {turn.session_id} turn {turn.turn_index}: "
                f"capacity_blocks={config.capacity_blocks} cannot hold the "
                f"active request's {len(combined_pages)} full pages"
            ) from exc
        finally:
            cache.unpin_blocks(combined_pages)

        hit_tokens_this = prompt_result["hit_tokens"]
        prompt_tokens += len(prompt_ids)
        hit_tokens += hit_tokens_this
        assistant_output_tokens += len(output_ids)
        request_count = request_id
        model_stats = by_model.setdefault(
            model_label,
            {
                "model": model_label,
                "requests": 0,
                "prompt_tokens": 0,
                "hit_tokens": 0,
                "assistant_output_tokens": 0,
            },
        )
        model_stats["requests"] += 1
        model_stats["prompt_tokens"] += len(prompt_ids)
        model_stats["hit_tokens"] += hit_tokens_this
        model_stats["assistant_output_tokens"] += len(output_ids)
        if collect_requests:
            rows.append(
                {
                    "request_id": request_id,
                    "request_index": request_id - 1,
                    "conversation_index": conversation_index,
                    "session_id": turn.session_id,
                    "turn_index": turn.turn_index,
                    "model": turn.model,
                    "prompt_tokens": len(prompt_ids),
                    "cached_tokens": hit_tokens_this,
                    "hit_tokens": hit_tokens_this,
                    "miss_tokens": len(prompt_ids) - hit_tokens_this,
                    "assistant_output_tokens": len(output_ids),
                    "assistant_output_source": output_source,
                    "evicted_blocks": prompt_result["evicted_blocks"] + output_evicted,
                    "cached_blocks_after": cache.total_blocks,
                    "status": "ok",
                }
            )
        processed_turns[conversation_index] = turn_index + 1

    by_model_rows = []
    for stats in sorted(by_model.values(), key=lambda item: item["model"]):
        by_model_rows.append(
            {
                **stats,
                "cache_hit_rate": (
                    stats["hit_tokens"] / stats["prompt_tokens"]
                    if stats["prompt_tokens"]
                    else 0.0
                ),
            }
        )
    summary: dict[str, Any] = {
        "backend": "message-tokenizer-page-cache",
        "policy": config.policy,
        "policy_config": dict(config.policy_config),
        "capacity_blocks": config.capacity_blocks,
        "capacity_tokens": config.capacity_blocks * config.block_size,
        "page_size": config.block_size,
        "cache_mode": config.mode,
        "cache_scope": config.cache_scope,
        "eviction_granularity": config.eviction_granularity,
        "requests": request_count,
        "prompt_tokens": prompt_tokens,
        "hit_tokens": hit_tokens,
        "miss_tokens": prompt_tokens - hit_tokens,
        "cache_hit_rate": hit_tokens / prompt_tokens if prompt_tokens else 0.0,
        "assistant_output_tokens": assistant_output_tokens,
        "assistant_output_mode": "recorded assistant text tokenized through the chat template",
        "evicted_blocks": sum(cache.evictions for cache in caches.values()),
        "cache_blocks_after": sum(cache.total_blocks for cache in caches.values()),
        "by_model": by_model_rows,
    }
    result: dict[str, Any] = {
        "backend": "message-tokenizer-page-cache",
        "cache": {
            **asdict(config),
            "policy_config": dict(config.policy_config),
        },
        "summary": summary,
    }
    if collect_requests:
        result["requests"] = rows
    return result


__all__ = ["simulate_messages"]
