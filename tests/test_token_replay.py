from __future__ import annotations

import json
import shutil
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agentic_kvsim.cli import main
from agentic_kvsim.token_replay import TokenReplayConfig, replay_autobench

ROOT = Path(__file__).resolve().parents[1]


class _TokenHandler(BaseHTTPRequestHandler):
    server: "FakeTokenServer"

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.requests.append(body)
        input_ids = body["input_ids"]
        payload = {
            "text": "x",
            "meta_info": {
                "prompt_tokens": len(input_ids),
                "completion_tokens": 1,
                "cached_tokens": max(0, len(input_ids) - 2),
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


class FakeTokenServer(ThreadingHTTPServer):
    requests: list[dict[str, Any]]


@pytest.fixture
def fake_token_server():
    server = FakeTokenServer(("127.0.0.1", 0), _TokenHandler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def write_workload(directory: Path) -> Path:
    path = directory / "workload.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "prompt": [1, 2, 3, 4],
                        "prompt_len": 4,
                        "output_len": 1,
                        "timestamp": 0,
                    }
                ),
                json.dumps(
                    {
                        "prompt": [1, 2, 5],
                        "prompt_len": 3,
                        "output_len": 1,
                        "timestamp": 100,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_replay_autobench_sends_input_ids_and_cached_tokens(
    fake_token_server: FakeTokenServer,
) -> None:
    artifact_dir = ROOT / "results" / "runs" / f"test-token-replay-{uuid.uuid4().hex}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    try:
        workload = write_workload(artifact_dir)
        result = replay_autobench(
            workload,
            TokenReplayConfig(
                base_url=f"http://127.0.0.1:{fake_token_server.server_port}",
                max_tokens=1,
            ),
        )
        assert len(fake_token_server.requests) == 2
        assert fake_token_server.requests[0]["input_ids"] == [1, 2, 3, 4]
        assert fake_token_server.requests[1]["input_ids"] == [1, 2, 5]
        assert (
            fake_token_server.requests[0]["sampling_params"]["max_new_tokens"] == 1
        )
        assert result["summary"]["requests"] == 2
        assert result["summary"]["successful"] == 2
        assert result["summary"]["prompt_tokens"] == 7
        assert result["summary"]["cached_tokens"] == 3
        assert result["summary"]["cache_hit_rate"] == pytest.approx(3 / 7)
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_cli_replay_autobench_writes_record(
    fake_token_server: FakeTokenServer,
) -> None:
    artifact_dir = ROOT / "results" / "runs" / f"test-token-replay-cli-{uuid.uuid4().hex}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    try:
        workload = write_workload(artifact_dir)
        output_path = artifact_dir / "record.json"
        exit_code = main(
            [
                "replay-autobench",
                "--input",
                str(workload),
                "--base-url",
                f"http://127.0.0.1:{fake_token_server.server_port}",
                "--max-tokens",
                "1",
                "--output",
                str(output_path),
            ]
        )
        assert exit_code == 0
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        assert payload["summary"]["requests"] == 2
        assert payload["summary"]["cached_tokens"] == 3
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
