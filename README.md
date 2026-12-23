# AgenticKV-Sim

A CPU-first trace, replay, and KV-cache simulator for multi-turn agentic LLM
workloads. Built as an independent submission for **ModelScope AI Open 2027,
Track 3.2** — *Agentic trace set, replayer, and offline KV-cache simulator*.

> 中文定位：面向 Agentic 多轮负载的 trace 处理、闭环回放与离线 KV-cache
> 仿真器。当前 **v0.16** 已打通官方 HiSim 后端、四策略 CLI、页面级驱逐、token-ID 回放、长度合成 AgentX→agentic-trace 消息桥与消息式回放；并新增基于 hash 前缀链的 flat-agent 会话切分（主层 `n`/`s` 均纳入）、稳定重放顺序、可选的 recorded 固定调度下活跃请求 prompt-block pinning、可复现的 AgentX 派生 agentic-trace 样本，以及用于官方及格/优秀判定与 CSV/JSON 输出的 error-grid 计算工具。2026-12-18 已在本地真实 GPU SGLang v1.0.0 上完成 LRU token-ID 对齐与闭环聊天微验证；2026-12-21 又用 142-request AgentX 派生工作负载完成本地四策略×三容量真实 server 网格（均值误差 0.012319pp、最差 0.081126pp）。官方固定模型/转换协议/验收网格仍未确认，不能把本地验证当作官方验收成绩。

## Public links

- GitHub: **https://github.com/Coiss520/agentic-kvsim**
- ModelScope project page: **https://modelscope.cn/models/Coiss520/agentic-kvsim**
- ModelScope dataset: **https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace**

## Status (2026-12-23)

| Item | State |
| --- | --- |
| Package version | **0.16.0** |
| Packaging | v0.16.0 wheel built and clean-venv installed; error-grid + session filter + pinning schedule + frozen modules/assets bundled; see `results/packaging_verification_v0.16.0.json` |
| Official track/scope verified | done; see [docs/00-official-facts.md](docs/00-official-facts.md) |
| Event registration | **submitted 2026-12-15; signup page confirmed; track 3.2; awaiting review** |
| Personal homepage | **https://github.com/Coiss520** (published and linked) |
| Repository | GitHub public: **https://github.com/Coiss520/agentic-kvsim**; ModelScope project page: **https://modelscope.cn/models/Coiss520/agentic-kvsim**; ModelScope dataset: **https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace**; GitHub CI passed on 2026-12-21 |
| Project scaffold + design docs | done |
| AgentX/Weka loader | main + subagent sessions; AIPerf-inspired hash-prefix chain split for flattened agents; n/s main requests; local-hash namespacing; stable tie order via `replay_sequence` |
| Cache model | default `radix` matching (variable-length nodes + split) with page-granular eviction; `per_model` cache scope; `node`/`block`/`global` ablations; `lru`, `slru`, `priority`, `tlru` scoring |
| Active request pinning | optional `--schedule recorded`: prompt blocks pinned from arrival to `arrival + api_time`; default `serialized`; admission/queueing/preemption and output-token KV are not yet modeled, so over-pinned capacities fail cleanly |
| Replayer | closed-loop multi-turn chat client; accepts message-only agentic-trace input; optional per-turn recorded output length; live-validated against SGLang v1.0.0 with `Qwen2.5-0.5B-Instruct` (page_size 1/64) |
| Recorded-assistant replay | 2-turn synthetic fixture: fresh-server replay with `--recorded-assistant` matched generation pass (prompt tokens 93/167, cached 0/64) and used recorded history on both turns; HF chat-template prompts also matched server token counts; `scripts/record_message_assistants.py` records replies; local Qwen only |
| Message-format offline simulation | `simulate-messages` reconstructs chat prompts with recorded assistant replies, page-matches full pages, and inserts recorded assistant-token pages; 2-turn local-Qwen fixture matches real-server prompts/cached tokens (93/167, 0/64). Reference cache path, not yet an upstream HiSim extension |
| Per-request comparison | `compare-requests` aligns real/simulated request rows by session/turn and reports prompt mismatches, cached-token mismatches, and the first cached-token divergence |
| AgentX message bridge | optional `export-agentic-trace` based on closed PR #38812's length-synthetic design; now includes main n/s requests, flat-agent prefix-chain sessions, and `--session-prefix` selection; current SGLang AgentX benchmark uses InferenceX's hash-based harness (#49443/#49534); Track 3.2 protocol still unconfirmed |
| Derived trace sample | `data/samples/agentx_agentic_trace_sample.json`: 3 selected public AgentX sessions, 11 turns, message-only shape, Qwen2.5 generation tokenizer; sample only, full set generation documented |
| Derived trace release | `data/release/agentx_weka_6trace_agentic_trace_qwen.json`: all six public sample traces, **74 conversations / 658 turns**, 41,083,542 bytes; official v1.0.0 loader accepts it; raw 393-trace corpus not committed |
| Official message loader check | v1.0.0 `AgenticTraceDataset` loads the committed sample as 3 rows / 11 turns; per-turn output_tokens ignored, default output length 220; extra fields do not break loading |
| Upstream multi-turn Simulator | SGLang PR #38423 (open/unmerged, inspected 2026-12-21) adds offline chat simulation/session radix cache; not in our v1.0.0 image; target SGLang version still unconfirmed |
| Error grid | `error-grid` CLI computes signed/absolute pp errors, pass (mean ≤2pp and max ≤5pp) and excellent (mean ≤1pp) gates; final real-server 4-policy grid still needs official run data |
| Trace split | deterministic trace-level hash split with byte-preserving JSONL and manifest |
| Full corpus | 393 traces downloaded, checksum verified, 314/79 split; compact in-memory load ~0.8GB |
| Full-corpus simulation | v0.9 page-granular radix per-model LRU over 5 capacities; custom SLRU/TLRU are withheld pending policy calibration |
| Official HiSim | SGLang v1.0.0-xeon CPU image smoke passed; Autobench cache metrics available; v1.0.0 simulator serving adapter requires token-ID `--backend sglang`, while `agentic_trace` requires a chat backend; see [docs/11-hisim-runbook.md](docs/11-hisim-runbook.md) and docs/10 §9 |
| Official HiSim backend | `simulate-hisim` / `sweep-hisim` drive the official engine; container assets bundled; `build-hisim-image`; end-to-end LRU validation passed |
| HiSim alignment pilot | 16 AgentX requests, LRU, page_size 1/64, 0.0000pp error at default and 8192-token capacity (serialized) |
| Local four-policy grid | 142-request AgentX-derived Autobench workload, page_size64, capacities 65,536/131,072/183,360; local Qwen2.5 real server vs official CPU HiSim: mean 0.012319pp, worst 0.081126pp, pass + excellent; **local calibration, not official hidden model** |
| Real-server micro-validation | 2026-12-18: SGLang v1.0.0 GPU image + local Qwen2.5-0.5B; 16-request token-ID LRU 0.0000pp at page_size=1/64, including 8,192-token and 65,536-token real-server controls; live chat replay returned cached tokens. See [docs/13-real-server-calibration.md](docs/13-real-server-calibration.md) |
| Policy calibration | official 4×3 grid complete on v1.0.0; page-granular custom LRU/TLRU/priority close, custom SLRU still off; official version pin still required |
| Tests | 75 passing |
| AgentX sample run | 6 traces, 658 requests, 30 explicit session groups -> 74 sessionized conversations, 60.8M prompt tokens (smoke only) |
| Real SGLang alignment | local micro-validation passed; official fixed model, hidden protocol, and full policy grid still pending |
| Local compute | WSL2 Ubuntu + RTX 5060 8GB (sm_120); official HiSim CPU image and SGLang v1.0.0 GPU image working; 8GB is still insufficient for full AgentX 256K |
| Official acceptance target | mean absolute hit-rate error ≤2pp, max combo ≤5pp; stretch ≤1pp |

Read the current evidence and limitations in
[docs/03-experiment-log.md](docs/03-experiment-log.md).

## Why this track

The competition exposes 8 directions and 25 topics. Track 3.2 is the best fit
for a solo project because it has:

- a public trace corpus (`AgentX / Weka`, 393 traces, 64-token KV blocks);
- a clear acceptance metric against a real SGLang server;
- a CPU-only simulator path plus a small GPU calibration step;
- direct upstream references (`agentic_trace.py`, radix cache, eviction
  policies, SGLang Simulator/HiSim);
- a resume-friendly deliverable: trace format + replay + simulator + error
  analysis.

The rejected alternatives and the single-track decision are in
[docs/01-track-decision.md](docs/01-track-decision.md). The execution plan is in
[docs/02-execution-plan.md](docs/02-execution-plan.md).

## What works now

- Loads the official-style AgentX/Weka JSONL:
  - one trace per line;
  - main-agent `n`/`s` requests and nested subagent groups;
  - detects flattened/interleaved agents from hash-prefix chains and splits
    them into sessions (AIPerf-inspired simplified rules); spawned sessions are
    named `<base>::fa:NNN`;
  - `in`, `out`, `t`, `api_time`, `ttft`, `think_time`, model, 64-token
    `hash_ids`; equal-arrival ordering is preserved with `replay_sequence`;
  - converts requests to session-ordered turns.
- Treats `hash_id_scope: local` correctly: each trace gets its own block-id
  namespace. Ignoring this inflated block reuse in our 6-trace sample from
  **94.59% to 98.15%** — an error larger than the entire 2pp acceptance band.
- Loads the extended trace JSON (same top-level `metadata`/`conversations`
  shape as SGLang's agentic-trace, plus `cache_keys`, timing, and session
  metadata).
- Replays a trace through a deterministic leaf-only radix reference cache, in
  either:
  - `radix` (default): variable-length nodes, split-on-match, lifted from
    SGLang's observable `RadixCache` behavior; or
  - `block` (ablation): one node per 64-token block, kept for measuring how
    much node granularity changes hit rates.
- Keeps KV caches separate per served model by default (`cache_scope=per_model`)
  because a real server cannot share KV across different model weights.
- Eviction policies mirror SGLang's public scoring semantics:
  - `lru`: oldest `last_access`;
  - `slru`: probationary before protected, then LRU (`protected_threshold`);
  - `priority`: lowest request priority, then LRU;
  - `tlru`: TEL-safe tail first, then LRU (`threshold`,
    `next_prompt_estimate`).
  **These custom reimplementations are not automatically version-validated.**
  For four-policy accuracy, use the official HiSim backend described below.
- Models optional active-request prompt-block pinning for a fixed recorded
  schedule: a request protects its prefix from arrival until
  `arrival + api_time`; later requests can still evict other leaves. The
  default remains serialized. Admission/queueing and output-token KV are not
  modeled, so a capacity that cannot hold all pinned active prefixes raises a
  clear error rather than silently evicting them.
- Runs a policy × capacity sweep and writes machine-readable JSON.
- Exports prefix-faithful Autobench token-ID workloads for official SGLang
  Simulator (HiSim) comparisons (`export-autobench`).
- Runs the official SGLang Simulator inside Docker for one configuration or a
  policy × capacity grid (`simulate-hisim`, `sweep-hisim`), recording the
  official metrics and image tag.
- Includes a diagnostic for the difference between "any previously seen block"
  and true prefix-cache reuse.
- Runs a **closed-loop live replay** against an OpenAI-compatible chat server:
  each session waits for its own response, appends the assistant message (or a
  recorded reply), waits the tool interval, and only then sends the next turn.
  Live-validated against SGLang v1.0.0 on 2026-12-18 with a local small model;
  see [docs/13-real-server-calibration.md](docs/13-real-server-calibration.md).
- Simulates **message-format** agentic traces offline (`simulate-messages`):
  the tokenizer's chat template reconstructs full prompts from message deltas
  and recorded assistant replies, full pages are matched against the cache,
  and recorded assistant token pages are inserted after each turn.  A
  real-fixture comparison reports per-request cached tokens and first
  divergence (`compare-requests`).  The current engine is the package's
  reference page cache; extending official HiSim with the same message/session
  path is still a target.  See
  [docs/14-message-simulation.md](docs/14-message-simulation.md).
- Converts AgentX/Weka JSONL to a `bench_serving`-style agentic-trace JSON
  with an optional tokenizer bridge (`export-agentic-trace`), retaining
  arrival/tool-wait/session metadata and per-turn recorded output lengths.
  Message-only traces are accepted by live replay without synthetic cache
  keys; see [docs/10-agentx-replay-and-hisim.md](docs/10-agentx-replay-and-hisim.md).

## Quick start

Requires Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,data]"
python -m pytest -q
python scripts/run_demo.py
```

`run_demo.py` is a one-command minimal demo: a fixture simulation, the
message sample load, and the local 12-combination error-grid gate; it needs no
Docker, GPU, raw data, or tokenizer.

Check that no private/raw/registration paths or obvious secrets are tracked in
the public repository (also run by CI):

```powershell
python scripts/audit_public_release.py
```

Add `bridge` (`.[dev,data,bridge]`) to use `export-agentic-trace` or
`simulate-messages` with a HuggingFace tokenizer.

If editable installation is not possible in your environment, run with
`PYTHONPATH=src` (PowerShell):

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q
```

Run the synthetic smoke grid:

```powershell
python experiments/run_capacity_sweep.py --config experiments/configs/smoke_synthetic_radix.json
```

Fetch the first 6 complete AgentX traces (~5 MB of the 569 MB corpus) and run
the sample grid:

```powershell
python scripts/fetch_agentx_sample.py
python experiments/run_capacity_sweep.py --config experiments/configs/agentx_sample_radix.json
```

The fetch helper uses an HTTP Range request against the Hugging Face mirror.
The data is Apache-2.0 and is not committed to this repository.

Create a deterministic **trace-level** train/holdout split (turns from one trace
never cross the boundary):

```powershell
python -m agentic_kvsim.cli split `
  --input data/raw/agentx_weka_sample.jsonl `
  --output-dir results/runs/agentx_sample_split `
  --holdout-fraction 0.3333333333333333 `
  --seed 2027
```

The six-trace sample split produced 4 train / 2 holdout traces and
471 / 187 requests.  See
[results/agentx_weka_sample_split_manifest.json](results/agentx_weka_sample_split_manifest.json)
for the rule, source hash, per-split counts and trace IDs.

## Official HiSim backend (accuracy path)

The dependency-free Python simulator is fast but its SLRU/TLRU hit accounting
is not calibrated to a pinned SGLang build.  Use the official backend when
accuracy matters:

```powershell
python -m agentic_kvsim.cli build-hisim-image

python -m agentic_kvsim.cli simulate-hisim `
  --trace data/raw/agentx_weka_sample.jsonl `
  --max-prompt-tokens 40960 `
  --policy slru --capacity-tokens 65536 --page-size 64 `
  --output results/hisim_slru_65536.json

python -m agentic_kvsim.cli sweep-hisim `
  --trace data/raw/agentx_weka_sample.jsonl `
  --max-prompt-tokens 40960 `
  --policies lru slru priority tlru `
  --capacities-tokens 65536 131072 183360 `
  --policy-configs-file experiments/configs/hisim_policy_configs.json `
  --output results/hisim_grid.json
```

The backend exports the Autobench workload, checks its request count, runs
the official Simulator with server-side `--max-running-requests 1`, and maps
`prefix_cache_reused_ratio` to `cache_hit_rate`.  The container runner and
pinned Dockerfile are bundled in the installed package; Docker and a built
image are required.  See
[docs/12-hisim-backend.md](docs/12-hisim-backend.md).

## Live replay

The replayer needs turns with real `messages`. Message-only
`bench_serving`-style agentic traces are accepted directly; hash-only AgentX
Weka rows need the message bridge described below. `cache_keys` remain
required for the offline simulator but are optional for live replay. The
replayer records `usage.prompt_tokens_details.cached_tokens` when the server has
cache reporting enabled. The OpenAI-compatible request sends
`return_cached_tokens_details: true`; for SGLang, launch with
`--enable-cache-report` so the response includes that field. The native
`/generate` `meta_info.cached_tokens` shape is also parsed.

```powershell
python -m agentic_kvsim.cli replay `
  --trace data/fixtures/extended_agentic_trace.json `
  --base-url http://127.0.0.1:30000 `
  --model <served-model-name> `
  --max-concurrency 1 `
  --output results/runs/replay_baseline.json
```

`--recorded-assistant` makes the next prompt use each turn's
`assistant_response` instead of the server's generated reply, matching the
official requirement to keep the same token history. `--recorded-output-len`
uses each turn's recorded `output_tokens` as the request's `max_tokens`
(falling back to `--max-tokens` when it is absent); this is the behavior used
by SGLang's AgentX replay. `--respect-arrival` starts sessions at their
recorded initial arrival offsets; the per-turn closed-loop wait is always
enforced.

### AgentX → agentic-trace message bridge

Hash-only AgentX Weka rows can be converted to the message format consumed by
SGLang's `AgenticTraceDataset` with an optional tokenizer:

```powershell
python -m agentic_kvsim.cli export-agentic-trace `
  --input data/raw/agentx_weka_sample.jsonl `
  --tokenizer <local-tokenizer-or-HF-model> `
  --output results/runs/agentx_agentic_trace.json `
  --max-conversations 2 --max-turns 4
```

`--session-prefix <id>` (repeatable) restricts conversion to detected sessions
whose id starts with a prefix; this is how the three-session example under
`data/samples/` was selected. See
[data/samples/README.md](data/samples/README.md) for provenance/limits.

The conversion follows the length-synthetic design in [public SGLang PR
#38812](https://github.com/sgl-project/sglang/pull/38812) (Apache-2.0): filler text
is generated at deterministic token lengths so the replayed prompt history
tracks each recorded prompt length; every conversation gets a unique prefix;
`new_tokens = max(in_k - (in_{k-1} + out_{k-1}), 32)`; a prompt drop past 10%
starts a new conversation segment; both main-agent `n` and `s` requests are
included unless `--include-subagents` is supplied for child groups. Flattened
agents are first split by hash-prefix chains (session ids `<base>::fa:NNN`) and
each chain is converted independently. We additionally retain `arrival_ts_ms`,
`tool_wait_ms`, `session_id`, and `model` fields. The generated JSON is
compatible with the base `AgenticTraceDataset` (which ignores extra fields).

This bridge intentionally **does not preserve AgentX hash blocks or
cross-trajectory reuse**; that is the SGLang recipe's
`--cache-bust first_turn_prefix` design, not a general cache-policy model. The
hash-faithful path is `export-autobench` plus `simulate-hisim`/`replay-autobench`.

**Status update (2026-12-18):** PR #38812 is closed and was replaced by merged
SGLang PRs #49443/#49534, which run InferenceX's own AgentX harness (hash-based)
instead of this message bridge. This bridge is therefore an optional
`bench_serving` message-format compatibility path, not the current SGLang
AgentX benchmark recipe. The hidden Track 3.2 acceptance protocol is still
unconfirmed; do not present one conversion as the official benchmark without
Mentor confirmation. The bridge needs the optional dependency:

```powershell
pip install -e ".[bridge]"
```

### Token-ID Autobench replay

For real-server calibration on the exact Autobench token IDs used by the
official simulator:

```powershell
python -m agentic_kvsim.cli replay-autobench `
  --input results/runs/agentx_autobench_8192.jsonl `
  --base-url http://127.0.0.1:30000 `
  --max-tokens 1 `
  --output results/runs/autobench_replay.json
```

This uses SGLang's native `/generate` endpoint with `input_ids`, sends requests
in file order, and records per-request `cached_tokens` from
`meta_info`. The summary `cached_tokens / prompt_tokens` is directly
comparable to the official simulator's `prefix_cache_reused_ratio`.

The chat client has now been live-validated against SGLang v1.0.0 with
`Qwen2.5-0.5B-Instruct`. On the same 3-request fixture, `page_size=1` produced
65 cached tokens out of 131 prompt tokens, while `page_size=64` produced zero
hits because the short fixture prompts are below one 64-token page. See
[docs/13-real-server-calibration.md](docs/13-real-server-calibration.md) for
server setup and caveats. This is local micro-validation, not official
acceptance.

### Message-path offline simulation

`simulate-messages` closes the bridge between message-only `agentic-trace`
inputs and the page-level cache model.  It requires a chat tokenizer and
recorded assistant replies for every non-final turn:

```powershell
python -m agentic_kvsim.cli simulate-messages `
  --trace data/fixtures/message_recorded_smoke.json `
  --tokenizer <local-chat-tokenizer> `
  --policy lru --capacity-tokens 65536 --page-size 64 `
  --details --output results/message_simulator_recorded_smoke.json

python -m agentic_kvsim.cli compare-requests `
  --real results/real_server_recorded_assistant_replay.json `
  --sim results/message_simulator_recorded_smoke.json `
  --output results/message_simulator_replay_comparison.json
```

The local Qwen fixture gives prompt tokens `93/167` and cached tokens `0/64`,
matching the real-server replay.  Page matching uses only complete pages;
recorded assistant text is rendered through the same chat template and its
trailing template tokens count toward the inserted assistant pages.  This
differs from the server's reported completion-token count, which can exclude
end-of-turn tokens; the fixture therefore validates page accounting, not an
official output-token convention.  Sessions are processed in
`Trace.ordered_requests` order and active request pages are pinned; concurrent
session interleaving, queueing, and HiSim's message-serving adapter are not
modeled here.  The official target is still a HiSim extension.

## Trace format

The formal working draft (source Weka shape, session recovery, both derived
formats, token-ID workload, licenses, and open questions) is
[submissions/trace-format.md](submissions/trace-format.md).

The top-level object remains compatible with the current SGLang
`AgenticTraceDataset` shape:

```json
{
  "metadata": {"block_size": 64, "schema_version": "agentic-cache-trace.v0"},
  "conversations": [
    [
      {
        "messages": [{"role": "user", "content": "..."}],
        "prompt_tokens": 128,
        "cache_keys": [100, 101],
        "completion_tokens": 12,
        "arrival_ts_ms": 0.0,
        "tool_wait_ms": 0.0,
        "session_id": "session-a"
      }
    ]
  ]
}
```

`messages` / `prompt_tokens` are the SGLang-facing fields. `cache_keys`,
`arrival_ts_ms`, `tool_wait_ms`, `session_id`, per-turn `priority`, and optional
`replay_sequence` are the additive fields required or useful for Track 3.2.
**The current upstream loader ignores these extra fields.** Message-only traces
(no `cache_keys`) are accepted by live replay and by `simulate-messages` when
each non-final turn has a recorded `assistant_response`; the original
hash/cache-level simulator still requires `cache_keys`. The length-synthetic bridge can convert hash-only
AgentX rows to messages, but it does not preserve hash-block prefixes. A
hash-faithful on-wire bridge remains open; [public SGLang PR
#47050](https://github.com/sgl-project/sglang/pull/47050) (`timed-trace`) is a
candidate token-exact reference. SGLang's current AgentX benchmark routes
through InferenceX's hash-based harness (merged PRs #49443, #49534); this is
evidence for the hash-faithful direction, but is not a substitute for Track 3.2
Mentor confirmation.

`replay_sequence` breaks ties between requests with the same arrival timestamp.
The raw Weka loader assigns it from the pre-sessionization global session/turn
order, so splitting flattened agents does not silently change cache-simulation
hit rates. It is optional for other traces, which fall back to conversation and
turn index.

An optional `assistant_response` string can be attached to a turn for
deterministic replay via `--recorded-assistant`.

For hash-only AgentX rows, `cache_keys` are produced by
`load_weka_jsonl()` with a per-trace offset. This makes unrelated local hash
ids collide-free. Interleaved flattened agents are split into
`<base>::fa:NNN` sessions from hash-prefix evidence (a documented AIPerf-inspired
subset), while the legacy request ordering is retained through
`replay_sequence`. The trade-off is that the integer values are no longer the
original local ids; a faithful on-wire replay must carry the original mapping
and tokenizer bridge.

## Cache model

`src/agentic_kvsim/radix_cache.py` is the default mode. It models the observable
SGLang `RadixCache` behavior at 64-token block granularity:

- variable-length node keys; a request splits a node when it matches a prefix
  of that node's key;
- match = longest root-to-node prefix;
- eviction = leaf-only, so a prefix cannot survive through a missing child;
- eviction is **page-granular by default**: the selected leaf loses one
  trailing 64-token block at a time; `--eviction-granularity node` restores
  the older whole-node ablation;
- `hit_count`, `priority`, and `last_access` follow the upstream scoring
  inputs;
- new nodes start at `hit_count=1`, later reuse increments matched nodes;
- `priority` keeps the maximum priority seen on a shared prefix;
- `tlru` uses a branch high-water `history_tokens` and the current cached
  prefix length.

`src/agentic_kvsim/cache.py` remains the `block` ablation: one node per
64-token block. It is documented and reproducible, but it is **not** the
default because it does not model variable-length RadixCache nodes.

Both modes support block pin/unpin for an optional recorded-arrival schedule:
with `--schedule recorded`, an admitted request's prompt blocks remain pinned
until `arrival + api_time_ms`. This is an active-request approximation, not
full admission control. Both modes still omit request queueing/preemption,
chunked prefill, output-token insertion, partial pages, and a dynamic
closed-loop scheduler. Those are the error sources the next stages target.

`CacheConfig.cache_scope` defaults to `per_model`: each served model gets its
own cache/capacity because KV cache is not shareable across different models.
Use `global` only as an explicit ablation.

## Error-grid tool

`agentic-kvsim error-grid` consumes a CSV of simulation and real-server hit-rate
fractions and writes a per-combination CSV plus a JSON summary. Required input
columns are `policy`, `capacity_tokens`, `simulated_hit_rate`, `real_hit_rate`;
optional columns are `capacity_blocks`, `page_size`, `simulation_source`,
`real_source`, and `note`.

```powershell
python -m agentic_kvsim.cli error-grid `
  --input submissions/error-grid-input.csv `
  --output-csv submissions/error-grid.csv `
  --output-json submissions/error-grid-summary.json `
  --require-policies lru slru tlru priority `
  --require-capacities-tokens 65536 131072 183360
```

The tool computes `signed_error_pp = (simulated - real) * 100`,
`abs_error_pp`, mean absolute error, worst combination, and pass/fail gates:
pass requires mean absolute error ≤2pp and max ≤5pp (mean ≤1pp is `excellent`).
With `--require-policies` and `--require-capacities-tokens`, missing combinations
make `pass=false`; `--require-complete` fails the command instead of writing a
partial grid.

A local four-policy × three-capacity calibration grid (Qwen2.5-0.5B real GPU
server vs official CPU HiSim, 142-request AgentX-derived workload) is reported
in [submissions/error-grid.md](submissions/error-grid.md): mean absolute error
**0.012319pp**, worst combination **0.081126pp**, both pass and excellent
gates satisfied.  It is a local calibration result, not an official
hidden-model acceptance result.

## Results preview

On 6 complete AgentX traces (658 requests, 60,821,888 prompt tokens), with a
64-token block and no eviction (`lru`, 1M blocks):

```text
prefix-cache hit rate: 0.945870
unique blocks:         51,442
```

The same data, with local hash ids incorrectly shared across traces, gives
0.98155 "reuse". That is a namespace collision, not real reuse.

Eviction granularity changes results by more than the official tolerance.
The older whole-node radix mode produced lower hit rates than page-granular
LRU on the official workload; v0.9 therefore makes page-granular eviction the
default and keeps the node mode as `--eviction-granularity node`.  Prefer the
official HiSim backend for policy accuracy.

The older sample sweep files remain for audit; their results predate the v0.9
page-eviction default:
[results/agentx_weka_sample_any_block_baseline.json](results/agentx_weka_sample_any_block_baseline.json)
and the full tables in
[results/agentx_weka_sample_radix_capacity_sweep.json](results/agentx_weka_sample_radix_capacity_sweep.json)
and
[results/agentx_weka_sample_capacity_sweep.json](results/agentx_weka_sample_capacity_sweep.json).

These are smoke runs only. They have not been compared with a real SGLang
server and do not demonstrate the official acceptance thresholds.

### Full-corpus smoke (393 traces)

Full file size 568,864,747 bytes, downloaded and SHA-256 verified. Compact
in-memory loading took ~34s and ~0.8GB RSS; 68,266 requests / 2,090
conversations. 186 of 393 traces contain more than one model, so the default
`per_model` scope gives each model its own cache/capacity. Radix hit rate:

| capacity blocks | LRU |
| ---: | ---: |
| 32,768 | 0.6998 |
| 65,536 | 0.8078 |
| 131,072 | 0.9005 |
| 262,144 | 0.9414 |
| 524,288 | 0.9567 |

Custom SLRU/TLRU numbers from the earlier sweep are intentionally withheld
until the policy semantics are pinned (see the policy warning below).  The raw
historical files remain under `results/` for audit.

Priority equals LRU on this corpus because AgentX has no priority field. The
v0.9 page-granular LRU rerun is in
[results/agentx_weka_full_radix_per_model_page_lru_capacity_sweep.json](results/agentx_weka_full_radix_per_model_page_lru_capacity_sweep.json);
the older 4-policy node-granularity grid is in
[results/agentx_weka_full_radix_per_model_capacity_sweep.json](results/agentx_weka_full_radix_per_model_capacity_sweep.json)
(historical).
The earlier global-cache ablation is in
[results/agentx_weka_full_radix_capacity_sweep.json](results/agentx_weka_full_radix_capacity_sweep.json)
(LRU 0.5480→0.9443), showing the model-isolation effect is large.
TLru is not included yet because a real TTFT target / next-prompt estimate has
not been provided; its implementation is exercised by tests.

### Official HiSim validation (2026-12-17)

The official CPU image `lmsysorg/sglang:v1.0.0-xeon` (SGLang v1.0.0) was run
in Docker with the SGLang Simulator.  The official simulator's own 3-request
Autobench smoke reported:

```text
prefix_cache_reused_ratio = 0.25   # 3 cached tokens / 12 input tokens
request 2 before_adder_device_hit_len = 3
```

The server log for that run reported page size 1, `radix_eviction_policy=lru`,
and a Unified Radix Cache.  This gives us an authoritative CPU cache baseline
and a direct route to compare block-granular custom simulation with real
SGLang token/page behavior.  Reproduce with
[docs/11-hisim-runbook.md](docs/11-hisim-runbook.md).

One step further: `agentic-kvsim export-autobench` expands AgentX 64-token blocks into
prefix-faithful token IDs.  On 16 requests (67,840 input tokens), the custom
block-level LRU simulation and official HiSim both produced
**0.673584906** hit token ratio:

| setup | custom | HiSim | absolute diff |
| --- | ---: | ---: | ---: |
| page_size=64, default capacity | 0.673584906 | 0.673584906 | 0.0000pp |
| page_size=1, default capacity | 0.673584906 | 0.673584906 | 0.0000pp |
| page_size=64, 8192-token capacity | 0.673584906 | 0.673584906 | 0.0000pp |

The pilot used server-side `--max-running-requests 1`; client-side
`--max-concurrency 1` deadlocks against the simulator's expected-request
barrier.  This is an LRU, serialized, single-model pilot, not the final policy
grid.  Evidence:
[agentx_autobench_8192_manifest.json](results/agentx_autobench_8192_manifest.json)
and
[hisim_agentx_8192_lru_alignment.json](results/hisim_agentx_8192_lru_alignment.json).

### Real SGLang micro-validation (2026-12-18)

Using a local `Qwen2.5-0.5B-Instruct` and the
`lmsysorg/sglang:v1.0.0-cu130-runtime` GPU image, `replay-autobench`
reproduced the official CPU HiSim LRU ratio on the same 16-request token-ID
workload:

| page_size | official capacity | official HiSim | real capacity | real server | absolute diff |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 183,360 (default) | 0.673584906 | 65,536 | 0.673584906 | 0.0000pp |
| 1 | 183,385 (default) | 0.673584906 | 65,536 | 0.673584906 | 0.0000pp |
| 64 | 8,192 | 0.673584906 | 8,192 | 0.673584906 | 0.0000pp |

The official files are the v1.0.0-xeon CPU HiSim metrics; the real-server
files are in `results/real_server_agentx_8192_lru*.json`. The official
default p64/p1 capacities and the real 65,536-token capacities all hold the
22,144-token unique working set; a separate official backend probe at
page_size=64 with 65,536 tokens also reproduced the ratio. The 8,192-token
capacity is below the working set and therefore forces eviction (the CPU
alignment manifest records 15 evicted blocks). A live closed-loop chat replay
also returned online `usage.prompt_tokens_details.cached_tokens`: with the
short fixture, it cached 0 tokens at page_size=64 and 65/131 at page_size=1
while completing all three requests. These figures are local micro-validation,
not official acceptance: the model is not the official fixed model, the
workload is synthetic, and only LRU was tested. Server command, image/model
hashes, chat results, and limitations are in
[docs/13-real-server-calibration.md](docs/13-real-server-calibration.md).

### Local four-policy real-server grid (2026-12-21)

On the same 142-request AgentX-derived Autobench workload (`max_prompt<=40960`,
`page_size=64`, output length 1), the official v1.0.0 CPU HiSim and a local
real GPU SGLang v1.0.0 server (Qwen2.5-0.5B, context 40960 override,
`max_running_requests=1`) were run for four policies × capacities
65,536/131,072/183,360 tokens. Ten of twelve combinations match exactly; the
only differences are SLRU (0.066704pp) and TLRU (0.081126pp) at 183,360
tokens. Mean absolute error is **0.012319pp**, worst **0.081126pp**, which
passes the ≤2pp/≤5pp gate and meets the ≤1pp excellent threshold. This is a
local calibration, not the official hidden-model grid; see
[the result page](submissions/error-grid.md),
[error-grid.csv](submissions/error-grid.csv), and
[docs/13-real-server-calibration.md](docs/13-real-server-calibration.md).

### Calibration warnings (v0.9)

The default fast simulator now uses page-granular eviction inside variable
radix nodes. On the 142-request AgentX probe (page_size=64, serialized):

| policy | capacity (tokens) | custom page-granularity | official v1.0.0 |
| --- | ---: | ---: | ---: |
| LRU | 65,536 | 0.866303701 | 0.865240044 |
| SLRU | 65,536 | 0.175611603 | 0.866339757 |
| priority | 65,536 | 0.866303701 | 0.865240044 |
| TLRU | 65,536 | 0.854891922 | 0.856316141 |
| LRU | 131,072 | 0.884530098 | 0.884530098 |
| SLRU | 131,072 | 0.480538679 | 0.877895762 |
| TLRU | 131,072 | 0.873767329 | 0.873875498 |

LRU, priority and TLRU are now close to official v1.0.0 under page-granular
eviction, but custom **SLRU** still differs by tens of percentage points: the
official v1.0.0 node hit-count lifecycle does not match our later-match
accounting, and official SLRU `protected_threshold=1` equals LRU exactly.
The official pinned commit/release is still required; the four-policy path is
the official HiSim backend, not the custom SLRU implementation.  Evidence:
[hisim_agentx_40960_custom_page_policy_grid.json](results/hisim_agentx_40960_custom_page_policy_grid.json),
[hisim_agentx_40960_policy_grid.json](results/hisim_agentx_40960_policy_grid.json),
and [hisim_agentx_40960_policy_probe.json](results/hisim_agentx_40960_policy_probe.json)
(the last file is the earlier node-granularity probe).

All reported official numbers use page_size=64.  The official hidden page size
and SGLang commit are still to be confirmed.  A page_size=1 control at 65,536
on this block-aligned 142-request workload gave the same LRU
`0.865240044`, which reduces but does not eliminate the page-size risk.

The eviction-granularity evidence that motivated the v0.9 default (before the
change, whole-node eviction produced lower LRU at 131,072 tokens):

- official LRU at 131,072 = 0.884530098; node-granularity custom =
  0.882619121; page-granularity/block = 0.884530098;
- `--eviction-granularity node` remains available as an ablation.

### Official backend validation (v0.8)

`simulate-hisim` / `sweep-hisim` now automate the Autobench export, Docker
runner, and metrics parsing.  An end-to-end 16-request LRU run through the new
backend produced `cache_hit_rate=0.673584906`, matching the earlier manual
official run and the custom LRU exactly.  Evidence:
[hisim_backend_probe.json](results/hisim_backend_probe.json).
The Docker assets are bundled in the package; only Docker and a built image
are required; see
[docs/12-hisim-backend.md](docs/12-hisim-backend.md).

The first official four-policy grid (142 requests, page_size=64, serialized)
produced (SLRU defaults; TLRU `threshold=4096`, `next_prompt_estimate=512`):

| policy | 65,536 tokens | 131,072 tokens | 183,360 tokens |
| --- | ---: | ---: | ---: |
| LRU | 0.865240044 | 0.884530098 | 0.884530098 |
| SLRU | 0.866339757 | 0.877895762 | 0.877895762 |
| priority | 0.865240044 | 0.884530098 | 0.884530098 |
| TLRU | 0.856316141 | 0.873875498 | 0.873262543 |

Priority equals LRU because AgentX has no request-priority field.  This is
official-engine evidence, not the custom reimplementation.  Evidence:
[hisim_agentx_40960_policy_grid.json](results/hisim_agentx_40960_policy_grid.json)
and
[hisim_agentx_40960_policy_grid_131072_183360.json](results/hisim_agentx_40960_policy_grid_131072_183360.json).

## Repository layout

```text
src/agentic_kvsim/
  trace.py       AgentX + extended trace loading
  radix_cache.py default variable-length radix-node cache
  cache.py       one-node-per-block ablation cache
  replay.py      closed-loop live replayer and usage extraction
  message_sim.py message-format page-cache reconstruction with recorded replies
  request_compare.py real-vs-simulated per-request first-divergence report
  token_replay.py Autobench token-ID replay against SGLang /generate
  agentic_bridge.py optional AgentX -> SGLang agentic-trace message bridge
  sessionize.py  hash-prefix chain session recovery for flat AgentX agents
  split.py       deterministic trace-level JSONL split + manifest
  autobench.py   prefix-faithful block→token Autobench export
  policies.py    lru/slru/priority/tlru scoring
  error_grid.py  simulation-vs-real hit-rate error/gate calculator
  hisim.py       official SGLang Simulator Docker backend
  hisim_assets/  bundled container runner + pinned SGLang Dockerfile
  simulator.py   replay + sweep
  cli.py         command line
experiments/
  run_capacity_sweep.py
  any_block_baseline.py
  configs/
data/
  fixtures/      small synthetic inputs
  samples/       derived AgentX agentic-trace samples + provenance
  release/       full six-trace derived release + provenance
results/         tracked aggregate smoke results
docs/            official facts, plan, experiment log, HiSim runbook/backend
submissions/     final submission materials and working specs
docker/          official HiSim derived image
scripts/         fetch, demo, HiSim/loader/assistant-recording helpers, audit
notes/           mentor questions and weekly log
```

## Submission materials (working drafts)

- [Project abstract](submissions/project-abstract.md)
- [Results and failure analysis](submissions/results.md)
- [Reproduction guide](submissions/reproduction.md)
- [Demo and defense script](submissions/demo.md)
- [Defense deck (PPTX)](submissions/presentation/agentic-kvsim-track3.2-demo.pptx) / [PDF](submissions/presentation/agentic-kvsim-track3.2-demo.pdf)
- [Upstream SGLang proposal](submissions/upstream-pr.md) (not submitted)
- [Trace format and conversion spec](submissions/trace-format.md)
- [Local four-policy error grid](submissions/error-grid.md) / [CSV](submissions/error-grid.csv)
- [Architecture and result figures](submissions/assets/README.md)
- [Handoff and user-action guide](HANDOFF.md)
- [Submission index](submissions/README.md)

## Official context

- Event: <https://modelscope.cn/events/455>
- Dedicated site: <https://modelscope.cn/active/AIHT2027>
- Registration deadline: the logged-in signup page and dedicated site show
  **2027-01-10 18:00** (Asia/Shanghai); the event API had returned 10:00.
  Registration was submitted on 2026-12-15 and is now waiting for review.
- Solo entry is explicitly allowed (1–3 people per team).

Hardware and calibration constraints are recorded in
[docs/06-hardware-and-calibration.md](docs/06-hardware-and-calibration.md).

See [docs/00-official-facts.md](docs/00-official-facts.md) for the verified
details and [notes/mentor-questions.md](notes/mentor-questions.md) for the
open questions that must be confirmed before locking the modeling semantics.

## License

- New code: Apache-2.0 (see [LICENSE](LICENSE)).
- AgentX/Weka traces: Apache-2.0; not redistributed here.
- SGLang is Apache-2.0; we reference its public policy semantics and do not
  vendor its source in this scaffold.

See [NOTICE.md](NOTICE.md).
