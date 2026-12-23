"""Command-line entry points for the v0 reference simulator."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .agentic_bridge import (
    DEFAULT_CONTEXT_RESET_RATIO,
    DEFAULT_MIN_DELTA_TOKENS,
    DEFAULT_SEED as AGENTIC_DEFAULT_SEED,
    DEFAULT_SOURCE as AGENTIC_DEFAULT_SOURCE,
    build_agentic_trace,
    iter_weka_records,
    load_tokenizer,
)
from .autobench import (
    DEFAULT_SEED,
    DEFAULT_TOKEN_BASE,
    DEFAULT_VOCAB_SIZE,
)
from .cache import CacheConfig
from .error_grid import (
    ErrorGridError,
    compute_error_grid,
    read_error_grid_csv,
    write_error_grid_csv,
    write_error_grid_json,
)
from .hisim import (
    HisimBackendError,
    HisimRunConfig,
    build_hisim_image,
    export_hisim_workload,
    parse_extra_server_args,
    resolve_hisim_workdir,
)
from .message_sim import simulate_messages
from .request_compare import compare_request_records
from .replay import ReplayConfig, ReplayError, replay_trace
from .simulator import simulate, sweep
from .token_replay import TokenReplayConfig, replay_autobench
from .trace import load_trace, write_trace_json


def _parse_json_object(value: str | None, *, what: str) -> dict[str, Any]:
    if value is None:
        return {}
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(f"{what} must be a JSON object")
    return parsed


def _load_json_object(
    value: str | None, file_name: str | None, *, what: str
) -> dict[str, Any]:
    if file_name:
        return _parse_json_object(
            Path(file_name).read_text(encoding="utf-8"), what=what
        )
    return _parse_json_object(value, what=what)


def _write_json(payload: dict[str, Any], output: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    else:
        print(text, end="")


def _print_rows(rows: list[dict[str, Any]]) -> None:
    header = f"{'policy':<10} {'capacity':>12} {'requests':>10} {'hit_rate':>10} {'evicted':>10}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['policy']:<10} {row['capacity_tokens']:>12} "
            f"{row['requests']:>10} {row['cache_hit_rate']:>10.4f} "
            f"{row['evicted_blocks']:>10}"
        )


def _print_hisim_rows(rows: list[dict[str, Any]]) -> None:
    header = f"{'policy':<10} {'capacity_tokens':>16} {'requests':>10} {'hit_rate':>10} {'run':<32}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['policy']:<10} {row['capacity_tokens']:>16} "
            f"{row['requests']:>10} {row['cache_hit_rate']:>10.4f} "
            f"{row['run_name']:<32}"
        )


def _add_autobench_selection_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument("--max-prompt-tokens", type=int, default=None)
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--token-base", type=int, default=DEFAULT_TOKEN_BASE)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument(
        "--timestamp-mode",
        choices=("sequential", "original"),
        default="sequential",
    )
    parser.add_argument("--start-ms", type=float, default=0.0)
    parser.add_argument("--gap-ms", type=float, default=50.0)


def _add_hisim_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trace", required=True)
    parser.add_argument(
        "--workdir",
        default=None,
        help=(
            "persistent HiSim workspace (a checkout or a directory to "
            "materialize); omitted uses the current checkout or a per-user cache"
        ),
    )
    parser.add_argument("--workload-name", default=None)
    parser.add_argument("--page-size", type=int, default=None)
    parser.add_argument("--max-running-requests", type=int, default=1)
    parser.add_argument("--image", default=None)
    parser.add_argument("--bench-timeout", type=int, default=900)
    parser.add_argument(
        "--extra-server-args",
        default="",
        help="extra SGLang server arguments (shell-like string)",
    )
    parser.add_argument("--dry-run", action="store_true")
    _add_autobench_selection_arguments(parser)
    parser.add_argument("--output", default=None)


def _trace_info(trace: Any) -> dict[str, Any]:
    return {
        "metadata": trace.metadata,
        "requests": len(list(trace.iter_turns())),
        "conversations": len(trace.conversations),
    }


def _hisim_workload_name(trace_path: str, requested: str | None) -> str:
    name = requested or f"{Path(trace_path).stem}_hisim.jsonl"
    if not name.endswith(".jsonl"):
        name += ".jsonl"
    return name


def _hisim_selection_kwargs(args: Any) -> dict[str, Any]:
    return {
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_requests": args.max_requests,
        "block_size": args.block_size,
        "output_len": args.output_len,
        "vocab_size": args.vocab_size,
        "token_base": args.token_base,
        "seed": args.seed,
        "timestamp_mode": args.timestamp_mode,
        "start_ms": args.start_ms,
        "gap_ms": args.gap_ms,
    }


def _hisim_page_size(args: Any, trace: Any) -> int:
    if args.page_size is not None:
        return args.page_size
    return int(args.block_size or trace.block_size)


def _hisim_extra_server_args(args: Any) -> tuple[str, ...]:
    return parse_extra_server_args(args.extra_server_args)


def _hisim_image_kwargs(args: Any) -> dict[str, str]:
    return {"image": args.image} if args.image else {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-kvsim",
        description="Agentic KV-cache trace, replay, and simulation tools",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("simulate", help="run one policy/capacity configuration")
    one.add_argument("--trace", required=True)
    one.add_argument("--policy", default="lru")
    one.add_argument("--capacity-blocks", type=int, required=True)
    one.add_argument("--policy-config", default=None, help="JSON object")
    one.add_argument("--policy-config-file", default=None, help="JSON file")
    one.add_argument("--mode", choices=("block", "radix"), default="radix")
    one.add_argument(
        "--eviction-granularity",
        choices=("node", "page"),
        default="page",
    )
    one.add_argument(
        "--schedule",
        choices=("serialized", "recorded"),
        default="serialized",
        help="recorded pins prompt blocks until arrival + api_time",
    )
    one.add_argument(
        "--cache-scope",
        choices=("global", "per_model"),
        default="per_model",
    )
    one.add_argument("--details", action="store_true")
    one.add_argument("--output", default=None)

    grid = sub.add_parser("sweep", help="run a policy x capacity grid")
    grid.add_argument("--trace", required=True)
    grid.add_argument("--policies", nargs="+", required=True)
    grid.add_argument("--capacities", nargs="+", type=int, required=True)
    grid.add_argument(
        "--policy-configs",
        default=None,
        help='JSON object, e.g. \'{"tlru":{"threshold":4096,"next_prompt_estimate":512}}\'',
    )
    grid.add_argument("--policy-configs-file", default=None, help="JSON file")
    grid.add_argument("--mode", choices=("block", "radix"), default="radix")
    grid.add_argument(
        "--eviction-granularity",
        choices=("node", "page"),
        default="page",
    )
    grid.add_argument(
        "--schedule",
        choices=("serialized", "recorded"),
        default="serialized",
        help="recorded pins prompt blocks until arrival + api_time",
    )
    grid.add_argument(
        "--cache-scope",
        choices=("global", "per_model"),
        default="per_model",
    )
    grid.add_argument("--details", action="store_true")
    grid.add_argument("--output", default=None)

    messages = sub.add_parser(
        "simulate-messages",
        help=(
            "offline page-cache simulation from message-format traces with "
            "recorded assistant replies"
        ),
    )
    messages.add_argument("--trace", required=True)
    messages.add_argument("--tokenizer", required=True)
    messages.add_argument("--policy", default="lru")
    messages.add_argument("--capacity-blocks", type=int, default=None)
    messages.add_argument("--capacity-tokens", type=int, default=None)
    messages.add_argument("--page-size", type=int, default=None)
    messages.add_argument("--policy-config", default=None, help="JSON object")
    messages.add_argument("--policy-config-file", default=None, help="JSON file")
    messages.add_argument("--mode", choices=("block", "radix"), default="radix")
    messages.add_argument(
        "--eviction-granularity",
        choices=("node", "page"),
        default="page",
    )
    messages.add_argument(
        "--cache-scope",
        choices=("global", "per_model"),
        default="per_model",
    )
    messages.add_argument("--trust-remote-code", action="store_true")
    messages.add_argument("--details", action="store_true")
    messages.add_argument("--output", default=None)

    live = sub.add_parser(
        "replay",
        help="closed-loop multi-turn replay against an OpenAI-compatible server",
    )
    live.add_argument("--trace", required=True)
    live.add_argument("--base-url", required=True)
    live.add_argument("--model", default="default")
    live.add_argument("--endpoint", default="/v1/chat/completions")
    live.add_argument("--max-tokens", type=int, default=16)
    live.add_argument("--temperature", type=float, default=0.0)
    live.add_argument("--timeout", type=float, default=120.0)
    live.add_argument("--max-concurrency", type=int, default=1)
    live.add_argument("--respect-arrival", action="store_true")
    live.add_argument("--recorded-assistant", action="store_true")
    live.add_argument("--recorded-output-len", action="store_true")
    live.add_argument(
        "--api-key-env",
        default=None,
        help="name of an environment variable holding a bearer token",
    )
    live.add_argument("--output", default=None)

    token_live = sub.add_parser(
        "replay-autobench",
        help="replay an Autobench token-ID workload against SGLang /generate",
    )
    token_live.add_argument("--input", required=True)
    token_live.add_argument("--base-url", required=True)
    token_live.add_argument("--endpoint", default="/generate")
    token_live.add_argument("--max-tokens", type=int, default=None)
    token_live.add_argument("--temperature", type=float, default=0.0)
    token_live.add_argument("--timeout", type=float, default=300.0)
    token_live.add_argument("--limit", type=int, default=None)
    token_live.add_argument("--respect-arrival", action="store_true")
    token_live.add_argument("--continue-on-error", action="store_true")
    token_live.add_argument("--api-key-env", default=None)
    token_live.add_argument("--output", default=None)

    bridge = sub.add_parser(
        "export-agentic-trace",
        help="convert AgentX Weka JSONL to SGLang agentic-trace message JSON",
    )
    bridge.add_argument("--input", required=True)
    bridge.add_argument("--output", required=True)
    bridge.add_argument("--tokenizer", required=True)
    bridge.add_argument("--source", default=AGENTIC_DEFAULT_SOURCE)
    bridge.add_argument(
        "--session-prefix",
        action="append",
        default=None,
        help="only convert sessions whose id starts with this prefix; repeatable",
    )
    bridge.add_argument("--max-conversations", type=int, default=None)
    bridge.add_argument("--max-turns", type=int, default=None)
    bridge.add_argument("--output-len", type=int, default=None)
    bridge.add_argument("--include-subagents", action="store_true")
    bridge.add_argument("--limit-records", type=int, default=None)
    bridge.add_argument("--seed", type=int, default=AGENTIC_DEFAULT_SEED)
    bridge.add_argument(
        "--min-delta-tokens", type=int, default=DEFAULT_MIN_DELTA_TOKENS
    )
    bridge.add_argument(
        "--context-reset-ratio",
        type=float,
        default=DEFAULT_CONTEXT_RESET_RATIO,
    )
    bridge.add_argument("--trust-remote-code", action="store_true")

    split = sub.add_parser(
        "split",
        help="deterministic trace-level split of a Weka JSONL corpus",
    )
    split.add_argument("--input", required=True)
    split.add_argument("--output-dir", required=True)
    split.add_argument("--holdout-fraction", type=float, default=0.2)
    split.add_argument("--seed", default="0")

    error_grid = sub.add_parser(
        "error-grid",
        help="compute simulation-vs-real hit-rate errors and pass gates",
    )
    error_grid.add_argument(
        "--input",
        required=True,
        help=(
            "CSV with policy, capacity_tokens, simulated_hit_rate, "
            "real_hit_rate and optional capacity_blocks/page_size/sources/note"
        ),
    )
    error_grid.add_argument("--output-csv", default=None)
    error_grid.add_argument("--output-json", default=None)
    error_grid.add_argument("--require-policies", nargs="+", default=None)
    error_grid.add_argument(
        "--require-capacities-tokens", nargs="+", type=int, default=None
    )
    error_grid.add_argument("--require-complete", action="store_true")

    compare = sub.add_parser(
        "compare-requests",
        help="find per-request cached-token divergences between real and simulated runs",
    )
    compare.add_argument("--real", required=True, help="real replay result JSON")
    compare.add_argument("--sim", required=True, help="simulator result JSON")
    compare.add_argument("--output", default=None)

    conv = sub.add_parser("convert", help="load a trace and write the extended JSON form")
    conv.add_argument("--input", required=True)
    conv.add_argument("--output", required=True)
    conv.add_argument("--limit", type=int, default=None)

    autobench = sub.add_parser(
        "export-autobench",
        help="expand a cache trace to SGLang Simulator Autobench token IDs",
    )
    autobench.add_argument("--trace", required=True)
    autobench.add_argument("--output", required=True)
    autobench.add_argument("--manifest-out", default=None)
    autobench.add_argument("--simulation-trace-out", default=None)
    _add_autobench_selection_arguments(autobench)

    build = sub.add_parser(
        "build-hisim-image",
        help="build the pinned official HiSim Docker image",
    )
    build.add_argument("--image", default=None)
    build.add_argument("--workdir", default=None)
    build.add_argument("--docker-binary", default="docker")
    build.add_argument("--dry-run", action="store_true")
    build.add_argument("--output", default=None)

    hisim_one = sub.add_parser(
        "simulate-hisim",
        help="run one policy/capacity configuration with the official HiSim engine",
    )
    _add_hisim_common_arguments(hisim_one)
    hisim_one.add_argument("--policy", default="lru")
    hisim_one.add_argument("--policy-config", default=None, help="JSON object")
    hisim_one.add_argument("--policy-config-file", default=None, help="JSON file")
    hisim_one.add_argument("--capacity-tokens", type=int, required=True)
    hisim_one.add_argument("--run-name", default=None)

    hisim_grid = sub.add_parser(
        "sweep-hisim",
        help="run a policy x capacity grid with the official HiSim engine",
    )
    _add_hisim_common_arguments(hisim_grid)
    hisim_grid.add_argument("--policies", nargs="+", required=True)
    hisim_grid.add_argument(
        "--capacities-tokens", nargs="+", type=int, required=True
    )
    hisim_grid.add_argument(
        "--policy-configs",
        default=None,
        help='JSON object, e.g. \'{"tlru":{"threshold":4096,"next_prompt_estimate":512}}\'',
    )
    hisim_grid.add_argument("--policy-configs-file", default=None, help="JSON file")
    hisim_grid.add_argument("--run-prefix", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "convert":
        if Path(args.input).suffix.lower() == ".jsonl" and args.limit is not None:
            from .trace import load_weka_jsonl

            trace = load_weka_jsonl(args.input, limit=args.limit)
        elif Path(args.input).suffix.lower() == ".jsonl":
            from .trace import load_weka_jsonl

            trace = load_weka_jsonl(args.input)
        else:
            trace = load_trace(args.input)
        write_trace_json(trace, args.output)
        print(f"wrote {args.output} ({len(trace.conversations)} conversations)")
        return 0

    if args.command == "split":
        from .split import split_weka_jsonl

        manifest = split_weka_jsonl(
            args.input,
            args.output_dir,
            holdout_fraction=args.holdout_fraction,
            seed=args.seed,
        )
        print(
            f"train={manifest['splits']['train']['traces']} "
            f"holdout={manifest['splits']['holdout']['traces']} "
            f"requests={manifest['total']['requests']}"
        )
        return 0

    if args.command == "build-hisim-image":
        try:
            result = build_hisim_image(
                args.image,
                workdir=args.workdir,
                docker_binary=args.docker_binary,
                dry_run=args.dry_run,
            )
        except (HisimBackendError, ValueError) as exc:
            parser.error(str(exc))
        print(
            f"image={result['image']} workdir={result['workdir']} "
            f"dry_run={result['dry_run']}"
        )
        _write_json(result, args.output)
        return 0

    if args.command == "replay-autobench":
        api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
        try:
            result = replay_autobench(
                args.input,
                TokenReplayConfig(
                    base_url=args.base_url,
                    endpoint=args.endpoint,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    timeout_s=args.timeout,
                    limit=args.limit,
                    respect_arrival=args.respect_arrival,
                    continue_on_error=args.continue_on_error,
                    api_key=api_key,
                ),
            )
        except (ReplayError, ValueError) as exc:
            parser.error(str(exc))
        summary = result["summary"]
        print(
            f"requests={summary['requests']} successful={summary['successful']} "
            f"failed={summary['failed']} prompt_tokens={summary['prompt_tokens']} "
            f"cached_tokens={summary['cached_tokens']} "
            f"cache_hit_rate={summary['cache_hit_rate']}"
        )
        _write_json(result, args.output)
        return 0

    if args.command == "export-agentic-trace":
        try:
            tokenizer = load_tokenizer(
                args.tokenizer, trust_remote_code=args.trust_remote_code
            )
            document, stats = build_agentic_trace(
                iter_weka_records(args.input, limit=args.limit_records),
                tokenizer,
                output_len=args.output_len,
                max_turns=args.max_turns,
                max_conversations=args.max_conversations,
                include_subagents=args.include_subagents,
                min_delta_tokens=args.min_delta_tokens,
                context_reset_ratio=args.context_reset_ratio,
                seed=args.seed,
                source=args.source,
                session_prefixes=args.session_prefix,
            )
        except (ImportError, ValueError, OSError) as exc:
            parser.error(str(exc))
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"conversations={stats.num_conversations} turns={stats.num_turns} "
            f"prompt_tokens={stats.total_prompt_tokens} "
            f"output_tokens={stats.total_output_tokens} "
            f"max_prompt_tokens={stats.max_prompt_tokens}"
        )
        return 0

    if args.command == "error-grid":
        if args.require_complete and (
            args.require_policies is None
            or args.require_capacities_tokens is None
        ):
            parser.error(
                "--require-complete needs both --require-policies and "
                "--require-capacities-tokens"
            )
        try:
            rows = read_error_grid_csv(args.input)
            summary = compute_error_grid(
                rows,
                required_policies=args.require_policies,
                required_capacities_tokens=args.require_capacities_tokens,
            )
            if args.require_complete and summary["grid_complete"] is False:
                missing = summary["missing_combinations"]
                raise ErrorGridError(
                    f"error grid is incomplete; missing {len(missing)} "
                    f"policy/capacity combinations"
                )
        except ErrorGridError as exc:
            parser.error(str(exc))
        if args.output_csv:
            write_error_grid_csv(summary["rows"], args.output_csv)
        if args.output_json:
            write_error_grid_json(summary, args.output_json)
        print(
            f"n_combos={summary['n_combos']} "
            f"mean_abs_error_pp={summary['mean_abs_error_pp']:.6f} "
            f"max_abs_error_pp={summary['max_abs_error_pp']:.6f} "
            f"pass={summary['pass']} excellent={summary['excellent']}"
        )
        return 0

    if args.command == "simulate-messages":
        if args.capacity_blocks is None and args.capacity_tokens is None:
            parser.error("simulate-messages needs --capacity-blocks or --capacity-tokens")
        try:
            tokenizer = load_tokenizer(
                args.tokenizer, trust_remote_code=args.trust_remote_code
            )
            trace = load_trace(args.trace, require_cache_keys=False)
            page_size = int(args.page_size or trace.block_size)
            if page_size < 1:
                raise ValueError("page_size must be > 0")
            blocks_from_tokens = None
            if args.capacity_tokens is not None:
                if args.capacity_tokens < 1:
                    raise ValueError("capacity_tokens must be > 0")
                if args.capacity_tokens % page_size:
                    raise ValueError(
                        "capacity_tokens must be a multiple of page_size"
                    )
                blocks_from_tokens = args.capacity_tokens // page_size
            if args.capacity_blocks is None:
                capacity_blocks = blocks_from_tokens
            else:
                capacity_blocks = int(args.capacity_blocks)
                if (
                    blocks_from_tokens is not None
                    and blocks_from_tokens != capacity_blocks
                ):
                    raise ValueError(
                        "--capacity-blocks conflicts with --capacity-tokens"
                    )
            if capacity_blocks is None or capacity_blocks < 1:
                raise ValueError("capacity must be positive")
            policy_config = _load_json_object(
                args.policy_config,
                args.policy_config_file,
                what="policy-config",
            )
            config = CacheConfig(
                capacity_blocks=capacity_blocks,
                block_size=page_size,
                policy=args.policy.lower(),
                policy_config=policy_config,
                mode=args.mode,
                cache_scope=args.cache_scope,
                eviction_granularity=args.eviction_granularity,
            )
            result = simulate_messages(
                trace,
                tokenizer,
                config,
                collect_requests=args.details,
            )
        except (ImportError, ValueError, OSError) as exc:
            parser.error(str(exc))
        result["trace"] = _trace_info(trace)
        summary = result["summary"]
        print(
            f"policy={summary['policy']} capacity_tokens={summary['capacity_tokens']} "
            f"requests={summary['requests']} prompt_tokens={summary['prompt_tokens']} "
            f"cached_tokens={summary['hit_tokens']} "
            f"cache_hit_rate={summary['cache_hit_rate']}"
        )
        _write_json(result, args.output)
        return 0

    if args.command == "compare-requests":
        try:
            real_payload = json.loads(Path(args.real).read_text(encoding="utf-8"))
            sim_payload = json.loads(Path(args.sim).read_text(encoding="utf-8"))
            real_requests = real_payload.get("requests")
            sim_requests = sim_payload.get("requests")
            if not isinstance(real_requests, list) or not isinstance(sim_requests, list):
                raise ValueError("both inputs must contain a top-level requests list")
            result = compare_request_records(real_requests, sim_requests)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        print(
            f"aligned={result['aligned_requests']} "
            f"missing_sim={result['missing_simulated']} "
            f"missing_real={result['missing_real']} "
            f"prompt_mismatches={result['prompt_mismatches']} "
            f"cached_mismatches={result['cached_mismatches']}"
        )
        first = result["first_cached_divergence"]
        if first is None:
            print("first_cached_divergence=none")
        else:
            print(
                "first_cached_divergence="
                f"session={first['session_id']} turn={first['turn_index']} "
                f"real={first['real_cached_tokens']} sim={first['sim_cached_tokens']}"
            )
        _write_json(result, args.output)
        return 0

    trace = load_trace(
        args.trace, require_cache_keys=(args.command != "replay")
    )

    if args.command == "replay":
        api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
        result = replay_trace(
            trace,
            ReplayConfig(
                base_url=args.base_url,
                model=args.model,
                endpoint=args.endpoint,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout_s=args.timeout,
                max_concurrency=args.max_concurrency,
                respect_arrival_offsets=args.respect_arrival,
                use_recorded_assistant=args.recorded_assistant,
                api_key=api_key,
                use_recorded_output_len=args.recorded_output_len,
            ),
        )
        summary = result["summary"]
        print(
            f"sessions={summary['sessions']} requests={summary['requests']} "
            f"failed={summary['failed']} cached_tokens={summary['cached_tokens']} "
            f"cache_hit_rate={summary['cache_hit_rate']}"
        )
        _write_json(result, args.output)
        return 0

    if args.command == "export-autobench":
        from .autobench import export_autobench

        manifest = export_autobench(
            trace,
            args.output,
            max_prompt_tokens=args.max_prompt_tokens,
            max_requests=args.max_requests,
            block_size=args.block_size,
            output_len=args.output_len,
            vocab_size=args.vocab_size,
            token_base=args.token_base,
            seed=args.seed,
            timestamp_mode=args.timestamp_mode,
            start_ms=args.start_ms,
            gap_ms=args.gap_ms,
            manifest_out=args.manifest_out,
            simulation_trace_out=args.simulation_trace_out,
        )
        print(
            f"requests={manifest['selection']['selected_requests']} "
            f"input_tokens={manifest['output']['input_tokens']} "
            f"unique_blocks={manifest['mapping']['unique_blocks']} "
            f"wrote={args.output}"
        )
        return 0

    if args.command == "simulate-hisim":
        try:
            workspace = resolve_hisim_workdir(args.workdir)
            workload_name = _hisim_workload_name(args.trace, args.workload_name)
            exported = export_hisim_workload(
                trace,
                workspace,
                workload_name,
                **_hisim_selection_kwargs(args),
            )
            page_size = _hisim_page_size(args, trace)
            policy_config = _load_json_object(
                args.policy_config,
                args.policy_config_file,
                what="policy-config",
            )
            run_name = args.run_name or (
                f"{Path(workload_name).stem}_{args.policy.lower()}_"
                f"{args.capacity_tokens}"
            )
            config = HisimRunConfig(
                workdir=workspace,
                workload_name=workload_name,
                run_name=run_name,
                num_prompts=exported["requests"],
                capacity_tokens=args.capacity_tokens,
                policy=args.policy,
                policy_config=policy_config,
                page_size=page_size,
                max_running_requests=args.max_running_requests,
                bench_timeout_s=args.bench_timeout,
                extra_server_args=_hisim_extra_server_args(args),
                dry_run=args.dry_run,
                **_hisim_image_kwargs(args),
            )
            result = config.run()
        except (HisimBackendError, ValueError) as exc:
            parser.error(str(exc))
        result["trace"] = _trace_info(trace)
        result["workload"] = exported
        if result.get("summary"):
            summary = result["summary"]
            print(
                f"backend=hisim policy={summary['policy']} "
                f"capacity_tokens={summary['capacity_tokens']} "
                f"requests={summary['requests']} "
                f"cache_hit_rate={summary['cache_hit_rate']:.9f}"
            )
        elif result.get("dry_run"):
            print("dry-run: Docker command prepared; no simulation was run")
        _write_json(result, args.output)
        return 0

    if args.command == "sweep-hisim":
        try:
            workspace = resolve_hisim_workdir(args.workdir)
            workload_name = _hisim_workload_name(args.trace, args.workload_name)
            exported = export_hisim_workload(
                trace,
                workspace,
                workload_name,
                **_hisim_selection_kwargs(args),
            )
            page_size = _hisim_page_size(args, trace)
            policy_configs = _load_json_object(
                args.policy_configs,
                args.policy_configs_file,
                what="policy-configs",
            )
            normalized_policy_configs: dict[str, dict[str, Any]] = {}
            for policy_key, value in policy_configs.items():
                if not isinstance(value, dict):
                    raise ValueError(
                        f"policy config for {policy_key!r} must be a JSON object"
                    )
                normalized_policy_configs[str(policy_key).lower()] = value
            policies = [policy.lower() for policy in args.policies]
            run_prefix = args.run_prefix or Path(workload_name).stem
            runs: list[dict[str, Any]] = []
            for policy in policies:
                policy_config = normalized_policy_configs.get(policy, {})
                for capacity in args.capacities_tokens:
                    run_name = f"{run_prefix}_{policy}_{capacity}"
                    config = HisimRunConfig(
                        workdir=workspace,
                        workload_name=workload_name,
                        run_name=run_name,
                        num_prompts=exported["requests"],
                        capacity_tokens=capacity,
                        policy=policy,
                        policy_config=policy_config,
                        page_size=page_size,
                        max_running_requests=args.max_running_requests,
                        bench_timeout_s=args.bench_timeout,
                        extra_server_args=_hisim_extra_server_args(args),
                        dry_run=args.dry_run,
                        **_hisim_image_kwargs(args),
                    )
                    runs.append(config.run())
        except (HisimBackendError, ValueError) as exc:
            parser.error(str(exc))
        result = {
            "backend": "hisim",
            "dry_run": args.dry_run,
            "trace": _trace_info(trace),
            "grid": {
                "policies": policies,
                "capacities_tokens": [int(capacity) for capacity in args.capacities_tokens],
                "page_size": page_size,
                "policy_configs": normalized_policy_configs,
                "run_prefix": run_prefix,
            },
            "workload": exported,
            "runs": runs,
            "rows": [
                run["summary"] for run in runs if run.get("summary") is not None
            ],
        }
        if result["rows"]:
            _print_hisim_rows(result["rows"])
        elif args.dry_run:
            print(
                f"dry-run: prepared {len(runs)} official HiSim commands; "
                "no simulation was run"
            )
        _write_json(result, args.output)
        return 0

    if args.command == "simulate":
        config = CacheConfig(
            capacity_blocks=args.capacity_blocks,
            block_size=trace.block_size,
            policy=args.policy,
            policy_config=_load_json_object(
                args.policy_config,
                args.policy_config_file,
                what="policy-config",
            ),
            mode=args.mode,
            cache_scope=args.cache_scope,
            eviction_granularity=args.eviction_granularity,
        )
        result = simulate(
            trace,
            config,
            collect_requests=args.details,
            schedule=args.schedule,
        )
        _write_json(result, args.output)
        return 0

    if args.command == "sweep":
        policy_configs = _load_json_object(
            args.policy_configs,
            args.policy_configs_file,
            what="policy-configs",
        )
        result = sweep(
            trace,
            policies=args.policies,
            capacities=args.capacities,
            policy_configs=policy_configs,
            mode=args.mode,
            cache_scope=args.cache_scope,
            eviction_granularity=args.eviction_granularity,
            collect_requests=args.details,
            schedule=args.schedule,
        )
        _print_rows(result["rows"])
        _write_json(result, args.output)
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
