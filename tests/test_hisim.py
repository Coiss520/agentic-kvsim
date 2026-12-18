from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from agentic_kvsim.cli import main as cli_main
from agentic_kvsim.hisim import (
    HisimBackendError,
    HisimRunConfig,
    build_hisim_image,
    export_hisim_workload,
    materialize_hisim_workspace,
    parse_extra_server_args,
    read_hisim_asset,
    resolve_hisim_workdir,
    summarize_official_metrics,
)
from agentic_kvsim.trace import load_weka_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace_tmp() -> Path:
    path = ROOT / "results" / "runs" / f"test-hisim-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_workspace(tmp_path: Path, *, requests: int = 1) -> Path:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "docker_hisim_autobench.sh").write_text(
        "#!/usr/bin/env bash\n", encoding="utf-8"
    )
    runs = tmp_path / "results" / "runs"
    runs.mkdir(parents=True)
    (runs / "workload.jsonl").write_text(
        '{"prompt":[1],"prompt_len":1,"output_len":1,"timestamp":0}\n'
        * requests,
        encoding="utf-8",
    )
    return tmp_path


def make_config(tmp_path: Path, **overrides: object) -> HisimRunConfig:
    kwargs: dict[str, object] = {
        "workdir": tmp_path,
        "workload_name": "workload.jsonl",
        "run_name": "run1",
        "num_prompts": 1,
        "capacity_tokens": 65536,
        "policy": "lru",
        "page_size": 64,
        "dry_run": True,
    }
    kwargs.update(overrides)
    return HisimRunConfig(**kwargs)


def test_docker_command_contract_and_extra_server_args(
    workspace_tmp: Path,
) -> None:
    workspace = make_workspace(workspace_tmp)
    config = make_config(
        workspace,
        extra_server_args=parse_extra_server_args("--random-seed 42 --chunked-prefill-size 40960"),
    )
    config.write_policy_config()
    command = config.docker_command()

    assert command[:4] == ["docker", "run", "--rm", "--shm-size=2g"]
    assert command[command.index("-v") + 1] == f"{workspace.resolve()}:/workspace"
    assert "EVICTION_POLICY=lru" in command
    script_index = command.index("/workspace/scripts/docker_hisim_autobench.sh")
    assert command[script_index:] == [
        "/workspace/scripts/docker_hisim_autobench.sh",
        "workload.jsonl",
        "run1",
        "64",
        "1",
        "1",
        "65536",
        "/workspace/results/runs/run1.policy.json",
        "--random-seed",
        "42",
        "--chunked-prefill-size",
        "40960",
    ]


def test_policy_config_written_as_json_or_empty(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp)
    config = make_config(
        workspace,
        policy="slru",
        policy_config={"protected_threshold": 1},
    )
    path = config.write_policy_config()
    assert path == workspace.resolve() / "results" / "runs" / "run1.policy.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"protected_threshold": 1}

    empty = make_config(workspace)
    empty_path = empty.write_policy_config()
    assert empty_path.read_text(encoding="utf-8") == ""


def test_dry_run_returns_command_without_metrics(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp)
    config = make_config(workspace)
    result = config.run()
    assert result["dry_run"] is True
    assert result["summary"] is None
    assert result["command"][0] == "docker"
    assert not config.metrics_path.exists()


def test_request_count_mismatch_fails_before_docker(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp, requests=1)
    config = make_config(workspace, num_prompts=2)
    with pytest.raises(HisimBackendError, match="waits for the expected count"):
        config.run()


def test_official_metrics_are_mapped_to_custom_summary(
    workspace_tmp: Path,
) -> None:
    workspace = make_workspace(workspace_tmp)
    config = make_config(
        workspace,
        policy="slru",
        policy_config={"protected_threshold": 2},
        capacity_tokens=131072,
        num_prompts=2,
    )
    summary = summarize_official_metrics(
        {
            "num_requests": 2,
            "total_input": 1000,
            "total_new_input": 250,
            "prefix_cache_reused_ratio": 0.75,
            "max_concurrent_requests": 1,
        },
        config,
    )
    assert summary["backend"] == "hisim"
    assert summary["requests"] == 2
    assert summary["prompt_tokens"] == 1000
    assert summary["hit_tokens"] == 750
    assert summary["miss_tokens"] == 250
    assert summary["cache_hit_rate"] == pytest.approx(0.75)
    assert summary["policy"] == "slru"


def test_run_parses_metrics_and_returns_summary(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp)
    metrics = {
        "num_requests": 1,
        "total_input": 100,
        "total_new_input": 20,
        "prefix_cache_reused_ratio": 0.8,
        "max_concurrent_requests": 1,
    }
    metrics_path = workspace / "results" / "runs" / "run1" / "metrics.json"
    metrics_path.parent.mkdir(parents=True)
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    runner_calls: list[list[str]] = []

    def fake_runner(command: list[str], **_: object) -> subprocess.CompletedProcess:
        runner_calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    config = make_config(workspace, dry_run=False)
    result = config.run(subprocess_runner=fake_runner)
    assert result["dry_run"] is False
    assert result["summary"]["cache_hit_rate"] == pytest.approx(0.8)
    assert result["summary"]["hit_tokens"] == 80
    assert runner_calls


def test_invalid_configuration_is_rejected(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp)
    with pytest.raises(ValueError, match="unsupported policy"):
        make_config(workspace, policy="fifo")
    with pytest.raises(ValueError, match="single file/directory name"):
        make_config(workspace, run_name="../escape")
    with pytest.raises(ValueError, match="extra_server_args"):
        make_config(workspace, extra_server_args="--random-seed 42")


def test_export_hisim_workload_writes_manifest_under_results_runs(
    workspace_tmp: Path,
) -> None:
    trace = load_weka_jsonl(ROOT / "data/fixtures/synthetic_agentx.jsonl")
    exported = export_hisim_workload(
        trace,
        workspace_tmp,
        "workload.jsonl",
        max_requests=5,
        max_prompt_tokens=2000,
        output_len=1,
    )
    assert exported["requests"] == 5
    workload = Path(exported["workload_path"])
    manifest = Path(exported["manifest_path"])
    assert workload.is_file()
    assert manifest.is_file()
    assert len(workload.read_text(encoding="utf-8").splitlines()) == 5
    assert json.loads(manifest.read_text(encoding="utf-8"))["selection"][
        "selected_requests"
    ] == 5


def test_bundled_hisim_assets_match_repo_and_materialize(
    workspace_tmp: Path,
) -> None:
    script = read_hisim_asset("docker_hisim_autobench.sh")
    dockerfile = read_hisim_asset("HiSim.Dockerfile")
    assert script and dockerfile
    repo_script = ROOT / "scripts" / "docker_hisim_autobench.sh"
    repo_dockerfile = ROOT / "docker" / "HiSim.Dockerfile"
    if repo_script.exists():
        assert script == repo_script.read_bytes()
    if repo_dockerfile.exists():
        assert dockerfile == repo_dockerfile.read_bytes()

    workspace = workspace_tmp / "materialized"
    materialized = materialize_hisim_workspace(workspace)
    assert materialized == workspace.resolve()
    assert (workspace / "scripts" / "docker_hisim_autobench.sh").is_file()
    assert (workspace / "docker" / "HiSim.Dockerfile").is_file()
    assert (workspace / "results" / "runs").is_dir()


def test_resolve_hisim_workdir_falls_back_to_env_workspace(
    workspace_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = workspace_tmp / "plain"
    plain.mkdir()
    fallback = workspace_tmp / "fallback"
    monkeypatch.chdir(plain)
    monkeypatch.setenv("AGENTIC_KVSIM_HISIM_WORKSPACE", str(fallback))
    resolved = resolve_hisim_workdir()
    assert resolved == fallback.resolve()
    assert (fallback / "scripts" / "docker_hisim_autobench.sh").is_file()
    assert (fallback / "docker" / "HiSim.Dockerfile").is_file()


def test_build_hisim_image_dry_run_uses_bundled_assets(
    workspace_tmp: Path,
) -> None:
    workspace = make_workspace(workspace_tmp)
    result = build_hisim_image(
        "agentic-kvsim-hisim:test",
        workdir=workspace,
        dry_run=True,
    )
    assert result["dry_run"] is True
    assert result["command"][:3] == ["docker", "build", "-t"]
    assert "agentic-kvsim-hisim:test" in result["command"]
    assert Path(result["dockerfile"]).is_file()
    assert Path(result["dockerfile"]).name == "HiSim.Dockerfile"


def test_build_hisim_image_accepts_injected_runner(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp)
    calls: list[list[str]] = []

    def fake_runner(command: list[str], **_: object) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    result = build_hisim_image(
        "agentic-kvsim-hisim:test",
        workdir=workspace,
        subprocess_runner=fake_runner,
    )
    assert result["returncode"] == 0
    assert calls and calls[0][0] == "docker"


def test_cli_simulate_hisim_dry_run(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp)
    output_path = workspace / "cli_hisim.json"
    return_code = cli_main(
        [
            "simulate-hisim",
            "--trace",
            str(ROOT / "data" / "fixtures" / "synthetic_agentx.jsonl"),
            "--workdir",
            str(workspace),
            "--workload-name",
            "cli_workload",
            "--max-requests",
            "2",
            "--policy",
            "lru",
            "--capacity-tokens",
            "65536",
            "--dry-run",
            "--output",
            str(output_path),
        ]
    )
    assert return_code == 0
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["dry_run"] is True
    assert result["workload"]["requests"] == 2
    assert result["summary"] is None


def test_cli_build_hisim_image_dry_run(workspace_tmp: Path) -> None:
    workspace = make_workspace(workspace_tmp)
    output_path = workspace / "build.json"
    return_code = cli_main(
        [
            "build-hisim-image",
            "--workdir",
            str(workspace),
            "--dry-run",
            "--output",
            str(output_path),
        ]
    )
    assert return_code == 0
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["dry_run"] is True
    assert result["command"][:3] == ["docker", "build", "-t"]
