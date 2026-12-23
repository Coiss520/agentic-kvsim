# Trace format and conversion spec (working draft, v0.16.0)

Status: **working draft**, 2026-12-21.  This document defines the trace shapes
implemented by this repository.  The official hidden protocol, fixed
model/tokenizer, and final acceptance granularity still need Mentor
confirmation; see the open questions at the end and
`notes/mentor-questions.md`.

The repository supports three related representations:

1. the public AgentX/Weka hash-only source;
2. an extended cache-level JSON trace used by the offline simulator;
3. a `bench_serving`-style `agentic-trace` message JSON used by the live
   replayer and by the optional trace bridge.

A fourth, derived token-ID workload is used by the official v1.0.0 Simulator
adapter.

## 1. Source: AgentX/Weka JSONL

The public source is `semianalysisai/cc-traces-weka-062126-256k`
(Apache-2.0), fetched by `scripts/fetch_agentx_sample.py` or
`scripts/download_agentx_full.py`.  Raw traces are not redistributed in this
repository; the committed sample under `data/samples/` is derived and contains
no raw hash rows.

One JSON object per line describes one trace:

```json
{
  "id": "trace-id",
  "models": ["model-a"],
  "block_size": 64,
  "hash_id_scope": "local",
  "requests": [
    {"t": 0.0, "type": "s", "model": "model-a",
     "in": 640, "out": 20, "hash_ids": [10, 11, ...],
     "api_time": 1.979, "ttft": 1.741},
    {"t": 4.0, "type": "subagent", "agent_id": "a1",
     "requests": [
       {"t": 4.0, "type": "n", "model": "model-a",
        "in": 128, "out": 20, "hash_ids": [10, 11]}
     ]}
  ]
}
```

Required/observed fields:

- `t`: request start time in seconds, in the root-trace time base;
- `type`: `n` (normal), `s` (streaming), or `subagent`;
- `in`, `out`: recorded input/output token counts (AgentX `in` is normally
  block-aligned at 64 tokens);
- `hash_ids`: trace-local 64-token block identifiers.  Never compare raw ids
  across traces; the loader adds a per-trace namespace offset;
- optional `model`, `api_time`, `ttft`, `think_time`, `priority`, `agent_id`,
  `input_types`, `tokens`, etc.

The loader accepts both `n` and `s` main requests.  Explicit `type: "subagent"`
groups are opt-in for the message bridge (`--include-subagents`).

### 1.1 Session recovery

A trace id names the root main session.  Each explicit subagent group gets a
base session id `<trace_id>::<agent_id>`.  Many captures also flatten parallel
agents into the top-level stream without a subagent marker.  The v0.13 loader
recovers those with a documented, simplified AIPerf-style hash-prefix-chain
rule:

- a request whose block-hash list fully extends a chain tail, starts after that
  tail's `api_time` interval, and uses the same model extends that chain;
- a request that keeps only a strict prefix of a tail is a *join seam* (same
  chain) iff no later request touches the longer state again; otherwise it is
  a *spawn* (new chain);
- otherwise it starts a new chain.

The first chain of each explicit group keeps the base session id; additional
chains use `<base>::fa:000`, `<base>::fa:001`, ... .  The loader records
`explicit_session_groups` and `derived_flat_agent_sessions` in trace metadata.

This is a subset of AIPerf's flat-agent logic.  Worker-group / auxiliary
classification and true parent/SPAWN/JOIN DAG waits are not implemented.  The
6-trace public sample has 30 explicit groups and 74 sessions after this
recovery (658 requests).

### 1.2 Deterministic request order

`ordered_requests()` sorts by `arrival_ms`; equal arrival timestamps are broken
by `replay_sequence` when present, otherwise by conversation index and turn
index.  Raw Weka loading assigns `replay_sequence` from the pre-sessionization
global session/turn order, so split flat agents do not silently change the
cache-simulation order.  A 658-turn fingerprint comparison against the old
loader was identical.

## 2. Output A: cache-level extended trace (offline simulator)

`convert` / `write_trace_json()` writes this form.  It is the shape consumed by
the dependency-free `simulate`/`sweep` simulator.

```json
{
  "metadata": {
    "block_size": 64,
    "schema_version": "agentic-cache-trace.v0",
    "source": "...",
    "hash_id_scope": "local",
    "sessionization": "hash-prefix-chain-v1",
    "conversation_count": 74,
    "total_prompt_tokens": 60821888
  },
  "conversations": [
    [
      {
        "session_id": "trace-id::fa:000",
        "turn_index": 0,
        "cache_keys": [100, 101],
        "prompt_tokens": 128,
        "completion_tokens": 12,
        "arrival_ts_ms": 0.0,
        "tool_wait_ms": 0.0,
        "priority": 0,
        "model": "model-a",
        "messages": [{"role": "user", "content": "..."}],
        "assistant_response": "...",
        "replay_sequence": 0
      }
    ]
  ]
}
```

Field semantics:

- `cache_keys` / `input_block_ids` / `hash_ids` (loader aliases): ordered cache
  blocks for the request; required for cache simulation.  The loader requires
  `prompt_tokens <= len(cache_keys) * block_size`.
- `prompt_tokens`, `completion_tokens` (alias `output_tokens`): token counts.
- `arrival_ts_ms`, `tool_wait_ms`, `priority`: track timing/priority fields.
- `messages`, `assistant_response`: live-replay and message-path simulation
  fields; message-only traces may omit `cache_keys` when loaded with
  `require_cache_keys=False` for replay or `simulate-messages`.  The message
  simulator requires the recorded `assistant_response` on every non-final turn.
- `session_id`, `turn_index`, `replay_sequence`: session and deterministic
  ordering metadata.
- `api_time_ms`, `ttft_ms`: optional timing measurements.

Message-only agentic traces are rejected by the cache-level `simulate`/`sweep`
simulator unless `cache_keys` are supplied.  It does not tokenize free text.
The separate `simulate-messages` path uses a chat tokenizer and recorded
assistant replies to construct full prompts and page keys; it is a message-path
prototype, not the upstream HiSim extension.

## 3. Output B: `bench_serving`-style agentic-trace message JSON

Produced by `export-agentic-trace` (the optional bridge).  The base shape is
consumed by SGLang's `AgenticTraceDataset` in v1.0.0:

```json
{
  "metadata": {
    "source": "semianalysisai/cc-traces-weka-062126-256k",
    "generator": "agentic_kvsim.agentic_bridge",
    "sessionization": "hash-prefix-chain-v1 (AIPerf-inspired simplified)",
    "session_prefixes": [],
    "statistics": {"num_conversations": 3, "num_turns": 11}
  },
  "conversations": [
    [
      {
        "messages": [{"role": "user", "content": "...filler..."}],
        "prompt_tokens": 84800,
        "output_tokens": 395,
        "session_id": "trace-id::fa:000",
        "turn_index": 0,
        "arrival_ts_ms": 0.0,
        "tool_wait_ms": 0.0,
        "api_time_ms": 0.0,
        "ttft_ms": 0.0,
        "model": "model-a"
      }
    ]
  ]
}
```

The bridge's length-synthetic rules, following closed public SGLang PR #38812:

- only new non-assistant messages are placed in each turn's `messages`;
- deterministic filler token text makes the accumulated conversation track
  recorded prompt lengths: `new_tokens = max(in_k - (in_{k-1} + out_{k-1}), 32)`;
- every conversation gets a unique first-turn filler prefix;
- a prompt drop past 10% starts a new segment;
- main-layer `n` and `s` requests are included; subagent groups are opt-in;
- flat-agent hash-prefix chains are converted as separate conversations;
- `--session-prefix` (repeatable) selects conversations by detected session id;
- `prompt_tokens`, `output_tokens`, timing/session fields are additive.

Important stock-loader behavior (SGLang v1.0.0 source inspection):

- `AgenticTraceDataset` expects chat messages and is documented for
  `--backend sglang-oai-chat`;
- it feeds the server's real assistant reply into the next turn and ignores
  per-turn `prompt_tokens`;
- it uses a fixed/default per-turn output length and does not consume our
  per-turn `output_tokens`;
- the stock v1.0.0 Simulator serving adapter requires `--backend sglang` and
  uses the token-ID Autobench path; direct message-based agentic-trace
  simulation is therefore not part of that adapter's documented path.  See
  `results/hisim_v1.0.0_agentic_trace_support.json` and docs/10 §9.

### 3.1 Committed derived sample

`data/samples/agentx_agentic_trace_sample.json` contains three selected
sessions (11 turns, 492,067 bytes, SHA-256
`f3161fc86050f37534d55375df9ec63680c0678ae9d7498087182bc7d15874e1`) generated
with the local `Qwen2.5-0.5B-Instruct` tokenizer.  It is a format/replay
example, not the full trace set or official calibration data.  See
`data/samples/README.md`.

The larger derived release
`data/release/agentx_weka_6trace_agentic_trace_qwen.json` covers all six
public sample traces: **74 conversations / 658 turns** (41,083,542 bytes;
SHA-256 `53b509337c8b9e94b693b83a72ae94307a25252f3f08343779799aee8c1556bb`).
The official SGLang v1.0.0 `AgenticTraceDataset` loads it as 74 rows / 658
turns (min/avg/max turns/conv 1/8.9/55; default output_len=220).  It is a
derived, Qwen-tokenizer-dependent artifact; the raw full 393-trace corpus is
still external.  See `data/release/README.md` and
`results/agentic_trace_full_release_official_load.json`.

## 4. Derived token-ID workload for the official v1.0.0 Simulator

`export-autobench` converts each selected turn into an Autobench row:

```json
{"prompt": [100, ...], "prompt_len": 640, "output_len": 20, "timestamp": 0.0}
```

- each 64-token block gets a deterministic, collision-free token tuple (unique
  first token per block) so block-prefix structure and page boundaries survive;
- token IDs are in a configurable vocabulary range (default 151,936);
- requests are emitted in replay order with deterministic session/turn
  metadata in the manifest;
- it is the input to the **v1.0.0 official Simulator adapter** (`--backend
  sglang --dataset-name autobench`), which supports four eviction policies and
  page sizes 1/64.

Known boundary: Autobench does not carry generated output token IDs.  The
official adapter's output generation and prefix-cache metrics therefore may
not reproduce real-server output-token KV effects; this remains an open
calibration item.

## 5. Replay and metric semantics

- The live replayer is closed-loop per session: send turn, wait for response,
  append assistant reply (or recorded `assistant_response`), wait
  `tool_wait_ms`, then send the next turn.  Sessions are independent by
  default; `--max-concurrency` controls session-level concurrency.
- SGLang cache reporting uses `return_cached_tokens_details: true` and
  `--enable-cache-report`.  The replayer records
  `usage.prompt_tokens_details.cached_tokens` (or the native `/generate`
  `meta_info.cached_tokens`).
- The token-weighted reference hit rate used by this project is
  `sum(cached_tokens) / sum(prompt_tokens)` over the completed turns, matching
  the public SGLang PR #38812 replay code; the official Track 3.2 definition
  still needs confirmation.
- Capacity is expressed in tokens or 64-token cache blocks depending on the
  interface (`--capacity-tokens` for the official backend, `capacity_blocks` in
  the custom simulator).  Page size is configurable (1/64 in the pilot).
- The default custom schedule is `serialized`.  `--schedule recorded` is an
  approximate fixed-arrival active-request-pinning mode: a request's prompt
  blocks are pinned until `arrival + api_time_ms`.  Admission/queueing and
  preemption are not modeled; if the active pinned set exceeds capacity, the
  simulator raises an error.  Output-token KV is not modeled.

## 6. Licenses and redaction

- New code: Apache-2.0 (`LICENSE`).
- AgentX/Weka source data: Apache-2.0; raw files are not redistributed here.
  Fetch scripts and the public dataset reference are provided.
- Derived message samples contain synthetic filler and derived metadata; no raw
  source hash rows or user text are included.  Attribution and source references
  are in `NOTICE.md`, `data/README.md`, and `data/samples/README.md`.
- No personal/registration data is part of any trace or sample.

## 7. Open questions that affect the final format

1. Official fixed model/tokenizer and SGLang commit/release — including whether
   the target includes main / open PR #38423's offline multi-turn chat
   Simulator support (not present in our v1.0.0 image).
2. Which replay protocol is evaluated: `bench_serving` message agentic-trace
   (chat) or token-ID/InferenceX-style hash replay, or our Autobench path?
3. Whether the v1.0.0 Simulator adapter must be extended to support message
   agentic-trace directly.
4. Exact hit-rate definition (weighted per-turn cached tokens vs other), output
   token KV inclusion, and priority/SLRU/TLRU parameters.
5. Official capacity grid, page size, concurrency/admission policy, and
   whether flat agents and parent/SPAWN/JOIN waits are included.
6. Official policy for redistributing the full derived trace set.

See `notes/mentor-questions.md` for the current question list.
