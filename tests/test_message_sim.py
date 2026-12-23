from __future__ import annotations

import json
from typing import Any

import pytest

from agentic_kvsim.cache import CacheConfig
from agentic_kvsim.message_sim import simulate_messages
from agentic_kvsim.trace import Trace, Turn, write_trace_json


class FakeChatTokenizer:
    """Tiny prefix-stable chat template used to test page accounting."""

    ROLE_START = {"system": 900, "user": 901, "assistant": 902, "tool": 903}
    END = 904

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        tokenize: bool = True,
    ) -> list[int]:
        if not tokenize:
            raise ValueError("test tokenizer requires tokenize=True")
        ids: list[int] = []
        for message in messages:
            ids.append(self.ROLE_START[message["role"]])
            ids.extend(2000 + ord(char) for char in message["content"])
            ids.append(self.END)
        if add_generation_prompt:
            ids.append(self.ROLE_START["assistant"])
        return ids


def make_message_trace(
    *,
    final_assistant: str | None = None,
    first_assistant: str | None = "aaaa",
) -> Trace:
    first = Turn(
        "s1",
        0,
        (),
        4,
        arrival_ms=0.0,
        output_tokens=5,
        messages=({"role": "user", "content": "u"},),
        assistant_response=first_assistant,
    )
    second = Turn(
        "s1",
        1,
        (),
        13,
        arrival_ms=100.0,
        messages=({"role": "user", "content": "v"},),
        assistant_response=final_assistant,
    )
    return Trace(
        metadata={"block_size": 4},
        conversations=((first, second),),
    )


def make_config() -> CacheConfig:
    return CacheConfig(
        capacity_blocks=4,
        block_size=4,
        policy="lru",
        mode="radix",
        cache_scope="global",
    )


def test_message_simulator_matches_recorded_prefix_and_pages() -> None:
    result = simulate_messages(
        make_message_trace(),
        FakeChatTokenizer(),
        make_config(),
        collect_requests=True,
    )
    summary = result["summary"]
    assert summary["requests"] == 2
    assert summary["prompt_tokens"] == 17
    assert summary["hit_tokens"] == 8
    assert summary["cache_hit_rate"] == pytest.approx(8 / 17)
    assert summary["assistant_output_tokens"] == 5
    first, second = result["requests"]
    assert first["prompt_tokens"] == 4
    assert first["cached_tokens"] == 0
    assert first["assistant_output_tokens"] == 5
    assert second["prompt_tokens"] == 13
    assert second["cached_tokens"] == 8
    assert second["assistant_output_tokens"] == 0


def test_missing_non_final_assistant_reply_is_rejected() -> None:
    with pytest.raises(ValueError, match="recorded assistant_response"):
        simulate_messages(
            make_message_trace(first_assistant=None),
            FakeChatTokenizer(),
            make_config(),
        )


def test_final_assistant_reply_is_optional() -> None:
    result = simulate_messages(
        make_message_trace(final_assistant=None),
        FakeChatTokenizer(),
        make_config(),
    )
    assert result["summary"]["hit_tokens"] == 8


def test_simulate_messages_cli_writes_page_aligned_requests(
    tmp_path, monkeypatch
) -> None:
    from agentic_kvsim import cli

    trace_path = tmp_path / "message-trace.json"
    output_path = tmp_path / "simulation.json"
    write_trace_json(make_message_trace(), trace_path)
    monkeypatch.setattr(
        cli,
        "load_tokenizer",
        lambda _path, trust_remote_code=False: FakeChatTokenizer(),
    )
    code = cli.main(
        [
            "simulate-messages",
            "--trace",
            str(trace_path),
            "--tokenizer",
            "fake",
            "--page-size",
            "4",
            "--capacity-tokens",
            "16",
            "--details",
            "--output",
            str(output_path),
        ]
    )
    assert code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["summary"]["hit_tokens"] == 8
    assert payload["requests"][1]["cached_tokens"] == 8
