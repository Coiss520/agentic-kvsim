"""Adapter for the official SGLang Simulator (HiSim) backend.

The dependency-free simulator in this package is useful for fast iteration,
but its eviction-policy hit accounting can drift from a specific SGLang
build.  This module is the accuracy path: it exports a trace to the official
Simulator's Autobench token-ID format and invokes the official engine inside
the Docker image prepared by this repository.

The custom simulator remains installable without Docker.  This backend needs
the repository checkout (Dockerfile and container runner), a built image, and
the Docker CLI.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

from .autobench import export_autobench
from .trace import Trace

DEFAULT_HISIM_IMAGE = "agentic-kvsim-hisim:v1.0.0"
DEFAULT_HISIM_SCRIPT = Path("scripts") / "docker_hisim_autobench.sh"
DEFAULT_HISIM_DOCKERFILE = Path("docker") / "HiSim.Dockerfile"
SUPPORTED_POLICIES = frozenset({"lru", "slru", "priority", "tlru"})


class HisimBackendError(RuntimeError):
    """The official HiSim backend could not be invoked or failed."""


def parse_extra_server_args(value: str) -> tuple[str, ...]:
    """Split a shell-like string into individual SGLang server arguments."""

    if not value.strip():
        return ()
    return tuple(shlex.split(value, posix=True))


def read_hisim_asset(name: str) -> bytes:
    """Read a bundled HiSim container asset from the installed package."""

    try:
        return (
            resources.files("agentic_kvsim")
            .joinpath("hisim_assets")
            .joinpath(name)
            .read_bytes()
        )
    except (FileNotFoundError, OSError) as exc:
        raise HisimBackendError(
            f"bundled HiSim asset {name!r} is missing; reinstall agentic-kvsim"
        ) from exc


def materialize_hisim_workspace(workdir: str | Path) -> Path:
    """Create a self-contained Docker workspace for the official backend.

    The workspace gets the container runner, the pinned Dockerfile, and the
    results/runs directory.  Existing files are never overwritten, so a source
    checkout keeps its own tracked copies.
    """

    workspace = Path(workdir).expanduser().resolve()
    script_path = workspace / DEFAULT_HISIM_SCRIPT
    dockerfile_path = workspace / DEFAULT_HISIM_DOCKERFILE
    script_path.parent.mkdir(parents=True, exist_ok=True)
    dockerfile_path.parent.mkdir(parents=True, exist_ok=True)
    (workspace / "results" / "runs").mkdir(parents=True, exist_ok=True)
    if not script_path.is_file():
        script_path.write_bytes(read_hisim_asset(script_path.name))
    if not dockerfile_path.is_file():
        dockerfile_path.write_bytes(read_hisim_asset(dockerfile_path.name))
    return workspace


def _default_hisim_workspace_path() -> Path:
    override = os.environ.get("AGENTIC_KVSIM_HISIM_WORKSPACE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".agentic-kvsim" / "hisim"


def resolve_hisim_workdir(requested: str | Path | None = None) -> Path:
    """Resolve/checkout-or-cache workspace and materialize missing assets.

    With no explicit argument, a source checkout at the current directory wins;
    otherwise the package uses a persistent per-user workspace.
    """

    if requested is not None:
        return materialize_hisim_workspace(requested)
    cwd = Path.cwd().resolve()
    if (cwd / DEFAULT_HISIM_SCRIPT).is_file():
        return materialize_hisim_workspace(cwd)
    return materialize_hisim_workspace(_default_hisim_workspace_path())


def build_hisim_image(
    image: str | None = None,
    *,
    workdir: str | Path | None = None,
    docker_binary: str = "docker",
    build_args: Sequence[str] = (),
    dry_run: bool = False,
    subprocess_runner: Any | None = None,
) -> dict[str, Any]:
    """Build the pinned official HiSim image from the bundled Dockerfile."""

    image = image or os.environ.get("AGENTIC_KVSIM_HISIM_IMAGE", DEFAULT_HISIM_IMAGE)
    if not str(image).strip():
        raise ValueError("image must not be empty")
    workspace = resolve_hisim_workdir(workdir)
    dockerfile = workspace / DEFAULT_HISIM_DOCKERFILE
    binary = docker_binary or "docker"
    command = [
        binary,
        "build",
        "-t",
        str(image),
        "-f",
        str(dockerfile),
        str(dockerfile.parent),
        *build_args,
    ]
    result: dict[str, Any] = {
        "backend": "hisim",
        "action": "build_image",
        "image": str(image),
        "workdir": str(workspace),
        "dockerfile": str(dockerfile),
        "dry_run": dry_run,
        "command": command,
    }
    if dry_run:
        return result
    if subprocess_runner is None and shutil.which(binary) is None:
        raise HisimBackendError(
            "Docker was not found in PATH. Install Docker, then rerun "
            "`agentic-kvsim build-hisim-image`."
        )
    runner = subprocess_runner or subprocess.run
    try:
        completed = runner(
            command,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
    except subprocess.TimeoutExpired as exc:
        raise HisimBackendError(
            "official HiSim image build timed out after 1800s"
        ) from exc
    if completed.returncode != 0:
        stdout = (completed.stdout or "")[-3000:]
        stderr = (completed.stderr or "")[-3000:]
        raise HisimBackendError(
            f"official HiSim image build failed with exit code "
            f"{completed.returncode}\n--- stdout tail ---\n{stdout}\n"
            f"--- stderr tail ---\n{stderr}"
        )
    result["returncode"] = 0
    return result


def _single_component(value: str, *, what: str) -> str:
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or Path(value).name != value
    ):
        raise ValueError(f"{what} must be a single file/directory name")
    return value


@dataclass(frozen=True)
class HisimRunConfig:
    """One official Simulator invocation on an already exported workload."""

    workdir: Path
    workload_name: str
    run_name: str
    num_prompts: int
    capacity_tokens: int
    policy: str = "lru"
    policy_config: Mapping[str, Any] = field(default_factory=dict)
    page_size: int = 64
    max_running_requests: int = 1
    image: str = field(
        default_factory=lambda: os.environ.get(
            "AGENTIC_KVSIM_HISIM_IMAGE", DEFAULT_HISIM_IMAGE
        )
    )
    bench_timeout_s: int = 900
    extra_server_args: Sequence[str] = ()
    dry_run: bool = False

    def __post_init__(self) -> None:
        workdir = Path(self.workdir).expanduser().resolve()
        object.__setattr__(self, "workdir", workdir)
        for field_name in ("workload_name", "run_name"):
            object.__setattr__(
                self,
                field_name,
                _single_component(getattr(self, field_name), what=field_name),
            )
        if self.num_prompts < 1:
            raise ValueError("num_prompts must be >= 1")
        if self.capacity_tokens < 1:
            raise ValueError("capacity_tokens must be >= 1")
        if self.page_size < 1:
            raise ValueError("page_size must be >= 1")
        if self.max_running_requests < 1:
            raise ValueError("max_running_requests must be >= 1")
        if self.bench_timeout_s < 1:
            raise ValueError("bench_timeout_s must be >= 1")
        policy = self.policy.strip().lower()
        if policy not in SUPPORTED_POLICIES:
            raise ValueError(
                f"unsupported policy {self.policy!r}; choose one of "
                f"{sorted(SUPPORTED_POLICIES)}"
            )
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "policy_config", dict(self.policy_config or {}))
        if isinstance(self.extra_server_args, str):
            raise ValueError(
                "extra_server_args must be a sequence; use parse_extra_server_args()"
            )
        object.__setattr__(
            self, "extra_server_args", tuple(self.extra_server_args)
        )
        if not self.image.strip():
            raise ValueError("image must not be empty")

    @property
    def runs_dir(self) -> Path:
        return self.workdir / "results" / "runs"

    @property
    def workload_path(self) -> Path:
        return self.runs_dir / self.workload_name

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.run_name

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.json"

    @property
    def policy_config_path(self) -> Path:
        return self.runs_dir / f"{self.run_name}.policy.json"

    @property
    def container_policy_config_path(self) -> str:
        return f"/workspace/results/runs/{self.policy_config_path.name}"

    @property
    def script_path(self) -> Path:
        return self.workdir / DEFAULT_HISIM_SCRIPT

    def write_policy_config(self) -> Path:
        """Write the JSON policy config (or an empty file for defaults)."""

        path = self.policy_config_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.policy_config:
            text = json.dumps(
                self.policy_config, ensure_ascii=False, separators=(",", ":")
            )
        else:
            # The container runner treats an empty config as "do not pass
            # --radix-eviction-policy-config", preserving the policy defaults.
            text = ""
        path.write_text(text, encoding="utf-8")
        return path

    def docker_command(self, docker_binary: str = "docker") -> list[str]:
        """Build the Docker command without executing it."""

        return [
            docker_binary,
            "run",
            "--rm",
            "--shm-size=2g",
            "-e",
            f"BENCH_TIMEOUT={self.bench_timeout_s}",
            "-e",
            f"EVICTION_POLICY={self.policy}",
            "--entrypoint",
            "bash",
            "-v",
            f"{self.workdir}:/workspace",
            self.image,
            "/workspace/scripts/docker_hisim_autobench.sh",
            self.workload_name,
            self.run_name,
            str(self.page_size),
            str(self.num_prompts),
            str(self.max_running_requests),
            str(self.capacity_tokens),
            self.container_policy_config_path,
            *self.extra_server_args,
        ]

    def _check_runtime_inputs(self) -> None:
        if not self.workdir.is_dir():
            raise HisimBackendError(f"workdir does not exist: {self.workdir}")
        if not self.script_path.is_file():
            raise HisimBackendError(
                f"container runner not found: {self.script_path}. "
                "Run from the repository checkout or pass --workdir."
            )
        if not self.workload_path.is_file():
            raise HisimBackendError(
                f"Autobench workload not found: {self.workload_path}. "
                "Run `agentic-kvsim export-autobench` or use the HiSim CLI."
            )
        with self.workload_path.open("r", encoding="utf-8") as handle:
            rows = sum(1 for line in handle if line.strip())
        if rows != self.num_prompts:
            raise HisimBackendError(
                f"workload has {rows} requests but num_prompts={self.num_prompts}; "
                "the simulator waits for the expected count and would hang"
            )

    def _config_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "policy_config": dict(self.policy_config),
            "capacity_tokens": self.capacity_tokens,
            "page_size": self.page_size,
            "max_running_requests": self.max_running_requests,
            "image": self.image,
            "bench_timeout_s": self.bench_timeout_s,
            "extra_server_args": list(self.extra_server_args),
        }

    def run(
        self,
        *,
        subprocess_runner: Any | None = None,
        docker_binary: str | None = None,
    ) -> dict[str, Any]:
        """Invoke the official simulator and return its parsed metrics.

        ``subprocess_runner`` is an injection point for tests.  In normal use
        it is ``subprocess.run``.
        """

        self._check_runtime_inputs()
        self.write_policy_config()
        binary = docker_binary or "docker"
        command = self.docker_command(binary)
        if self.dry_run:
            return {
                "backend": "hisim",
                "dry_run": True,
                "config": self._config_dict(),
                "command": command,
                "summary": None,
            }
        if subprocess_runner is None and shutil.which(binary) is None:
            raise HisimBackendError(
                "Docker was not found in PATH. Install Docker, or use the "
                "dependency-free custom simulator."
            )
        runner = subprocess_runner or subprocess.run
        try:
            completed = runner(
                command,
                cwd=str(self.workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.bench_timeout_s + 240,
            )
        except subprocess.TimeoutExpired as exc:
            raise HisimBackendError(
                f"official simulator timed out after "
                f"{self.bench_timeout_s + 240}s; see {self.run_dir}"
            ) from exc
        if completed.returncode != 0:
            stdout = (completed.stdout or "")[-3000:]
            stderr = (completed.stderr or "")[-3000:]
            raise HisimBackendError(
                "official simulator failed with exit code "
                f"{completed.returncode}; logs: {self.run_dir}\n"
                f"--- stdout tail ---\n{stdout}\n"
                f"--- stderr tail ---\n{stderr}"
            )
        if not self.metrics_path.is_file():
            raise HisimBackendError(
                f"official simulator finished but {self.metrics_path} is missing; "
                f"see {self.run_dir}"
            )
        metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        if not isinstance(metrics, dict):
            raise HisimBackendError(
                f"unexpected metrics JSON in {self.metrics_path}"
            )
        return {
            "backend": "hisim",
            "dry_run": False,
            "config": self._config_dict(),
            "command": command,
            "summary": summarize_official_metrics(metrics, self),
            "metrics": metrics,
            "metrics_file": str(self.metrics_path),
            "benchmark_log": str(self.run_dir / "benchmark.log"),
            "server_log": str(self.run_dir / "server.log"),
        }


def summarize_official_metrics(
    metrics: Mapping[str, Any], config: HisimRunConfig
) -> dict[str, Any]:
    """Map official Simulator metrics onto the custom simulator's summary."""

    total_input = int(metrics["total_input"])
    total_new_input = int(metrics["total_new_input"])
    hit_tokens = total_input - total_new_input
    return {
        "backend": "hisim",
        "policy": config.policy,
        "policy_config": dict(config.policy_config),
        "capacity_tokens": config.capacity_tokens,
        "page_size": config.page_size,
        "max_running_requests": config.max_running_requests,
        "image": config.image,
        "run_name": config.run_name,
        "requests": int(metrics["num_requests"]),
        "prompt_tokens": total_input,
        "hit_tokens": hit_tokens,
        "miss_tokens": total_new_input,
        "cache_hit_rate": float(metrics["prefix_cache_reused_ratio"]),
        "max_concurrent_requests": metrics.get("max_concurrent_requests"),
        "metrics_file": str(config.metrics_path),
    }


def export_hisim_workload(
    trace: Trace,
    workdir: str | Path,
    workload_name: str,
    **autobench_kwargs: Any,
) -> dict[str, Any]:
    """Export a trace to ``results/runs`` for the official backend.

    ``autobench_kwargs`` are passed through to :func:`export_autobench`.
    """

    workdir_path = Path(workdir).expanduser().resolve()
    workload_name = _single_component(workload_name, what="workload_name")
    runs_dir = workdir_path / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    output_path = runs_dir / workload_name
    manifest_path = runs_dir / f"{Path(workload_name).stem}.manifest.json"
    manifest = export_autobench(
        trace,
        output_path,
        manifest_out=manifest_path,
        **autobench_kwargs,
    )
    return {
        "workload_path": str(output_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "requests": int(manifest["selection"]["selected_requests"]),
    }
