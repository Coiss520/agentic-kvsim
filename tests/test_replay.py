from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agentic_kvsim.cli import main
from agentic_kvsim.replay import ReplayConfig, extract_usage, replay_trace
from agentic_kvsim.trace import Trace, Turn, write_trace_json

ROOT = Path(__file__).resolve().parents[1]


class _Handler(BaseHTTPRequestHandler):
    server: "FakeServer"

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.requests.append(body)
        index = len(self.server.requests)
        payload = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": f"reply-{index}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        }
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


class FakeServer(ThreadingHTTPServer):
    requests: list[dict[str, Any]]


@pytest.fixture
def fake_server():
    server = FakeServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def make_trace(*, recorded: bool = False) -> Trace:
    first = Turn(
        "s1",
        0,
        (1,),
        64,
        arrival_ms=0.0,
        output_tokens=2,
        messages=({"role": "user", "content": "u0"},),
        assistant_response="recorded reply" if recorded else None,
    )
    second = Turn(
        "s1",
        1,
        (1, 2),
        128,
        arrival_ms=1000.0,
        output_tokens=2,
        tool_wait_ms=0.0,
        messages=({"role": "user", "content": "u1"},),
    )
    return Trace(
        metadata={"block_size": 64, "session_id": "s1"},
        conversations=((first, second),),
    )


def test_closed_loop_history_waits_for_and_appends_server_reply(fake_server: FakeServer) -> None:
    config = ReplayConfig(
        base_url=f"http://127.0.0.1:{fake_server.server_port}",
        model="fake",
        max_concurrency=1,
    )
    result = replay_trace(make_trace(), config)
    assert len(fake_server.requests) == 2
    first_messages = fake_server.requests[0]["messages"]
    second_messages = fake_server.requests[1]["messages"]
    assert first_messages == [{"role": "user", "content": "u0"}]
    assert fake_server.requests[0]["return_cached_tokens_details"] is True
    assert second_messages == [
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "reply-1"},
        {"role": "user", "content": "u1"},
    ]
    assert result["summary"]["successful"] == 2
    assert result["summary"]["requests"] == 2
    assert result["summary"]["cached_tokens"] == 8
    assert result["summary"]["cache_hit_rate"] == 0.4


def test_recorded_assistant_reply_is_used_for_next_history(fake_server: FakeServer) -> None:
    config = ReplayConfig(
        base_url=f"http://127.0.0.1:{fake_server.server_port}",
        model="fake",
        use_recorded_assistant=True,
    )
    result = replay_trace(make_trace(recorded=True), config)
    second_messages = fake_server.requests[1]["messages"]
    assert second_messages[1] == {"role": "assistant", "content": "recorded reply"}
    assert result["requests"][0]["recorded_assistant_used"] is True


def test_usage_extraction_handles_native_meta_info() -> None:
    usage = extract_usage(
        {
            "meta_info": {
                "prompt_tokens": 100,
                "completion_tokens": 7,
                "cached_tokens": 64,
            }
        }
    )
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 7
    assert usage["cached_tokens"] == 64


def test_replay_requires_messages() -> None:
    trace = Trace(
        metadata={"block_size": 64},
        conversations=(
            (
                Turn(
                    "s1",
                    0,
                    (1,),
                    64,
                    arrival_ms=0.0,
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match="text/token bridge"):
        replay_trace(
            trace,
            ReplayConfig(base_url="http://127.0.0.1:1"),
        )


def test_cli_replay_writes_a_record(fake_server: FakeServer) -> None:
    artifact_dir = ROOT / "results" / "runs" / "test-cli-replay"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    trace_path = artifact_dir / "trace.json"
    output_path = artifact_dir / "record.json"
    write_trace_json(make_trace(), trace_path)
    try:
        exit_code = main(
            [
                "replay",
                "--trace",
                str(trace_path),
                "--base-url",
                f"http://127.0.0.1:{fake_server.server_port}",
                "--model",
                "fake",
                "--max-tokens",
                "8",
                "--output",
                str(output_path),
            ]
        )
        assert exit_code == 0
        assert output_path.exists()
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        assert payload["summary"]["requests"] == 2
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_message_only_agentic_trace_and_recorded_output_lengths(
    fake_server: FakeServer,
) -> None:
    artifact_dir = ROOT / "results" / "runs" / "test-cli-replay-messages"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    trace_path = artifact_dir / "trace.json"
    output_path = artifact_dir / "record.json"
    trace_path.write_text(
        json.dumps(
            {
                "metadata": {"block_size": 64, "source": "message-only test"},
                "conversations": [
                    [
                        {
                            "session_id": "m1",
                            "messages": [{"role": "user", "content": "hello"}],
                            "prompt_tokens": 12,
                            "output_tokens": 3,
                            "arrival_ts_ms": 0.0,
                        },
                        {
                            "session_id": "m1",
                            "messages": [{"role": "user", "content": "again"}],
                            "prompt_tokens": 24,
                            "output_tokens": 5,
                            "arrival_ts_ms": 100.0,
                        },
                    ]
                ],
            }
        ),
        encoding="utf-8",
    )
    try:
        exit_code = main(
            [
                "replay",
                "--trace",
                str(trace_path),
                "--base-url",
                f"http://127.0.0.1:{fake_server.server_port}",
                "--model",
                "fake",
                "--max-tokens",
                "8",
                "--recorded-output-len",
                "--output",
                str(output_path),
            ]
        )
        assert exit_code == 0
        assert [r["max_tokens"] for r in fake_server.requests] == [3, 5]
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        assert payload["summary"]["requests"] == 2
        assert payload["summary"]["failed"] == 0
        assert payload["requests"][0]["requested_max_tokens"] == 3
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
