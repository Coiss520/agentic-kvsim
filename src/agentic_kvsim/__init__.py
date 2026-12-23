"""Agentic KV-cache trace/replay reference simulator.

This is the working scaffold for ModelScope AI Open 2027 Track 3.2.  The
published scope will widen as the simulator is calibrated against a real
SGLang server.
"""

from .cache import CacheConfig, PrefixCache
from .error_grid import (
    ErrorGridError,
    compute_error_grid,
    read_error_grid_csv,
    write_error_grid_csv,
    write_error_grid_json,
)
from .radix_cache import RadixPrefixCache
from .replay import ReplayConfig, replay_trace
from .split import split_weka_jsonl
from .autobench import (
    AutobenchRequest,
    build_block_token_map,
    build_requests,
    export_autobench,
    flat_simulation_trace,
    select_turns,
    write_autobench_jsonl,
)
from .hisim import (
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
from .message_sim import simulate_messages
from .request_compare import compare_request_records
from .simulator import simulate, sweep
from .token_replay import TokenReplayConfig, replay_autobench
from .trace import Turn, Trace, load_trace, load_weka_jsonl
from .agentic_bridge import build_agentic_trace, iter_weka_records, load_tokenizer

__version__ = "0.16.0"

__all__ = [
    "CacheConfig",
    "PrefixCache",
    "RadixPrefixCache",
    "ReplayConfig",
    "Trace",
    "Turn",
    "load_trace",
    "load_weka_jsonl",
    "simulate",
    "sweep",
    "replay_trace",
    "simulate_messages",
    "compare_request_records",
    "TokenReplayConfig",
    "replay_autobench",
    "build_agentic_trace",
    "iter_weka_records",
    "load_tokenizer",
    "ErrorGridError",
    "compute_error_grid",
    "read_error_grid_csv",
    "write_error_grid_csv",
    "write_error_grid_json",
    "split_weka_jsonl",
    "AutobenchRequest",
    "build_block_token_map",
    "build_requests",
    "export_autobench",
    "flat_simulation_trace",
    "select_turns",
    "write_autobench_jsonl",
    "HisimBackendError",
    "HisimRunConfig",
    "build_hisim_image",
    "export_hisim_workload",
    "materialize_hisim_workspace",
    "parse_extra_server_args",
    "read_hisim_asset",
    "resolve_hisim_workdir",
    "summarize_official_metrics",
]
