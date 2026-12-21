# AgentX replay / HiSim findings (2026-12-17)

This note records public upstream code that directly affects the track-3.2
design. It is not a set of assumptions about the hidden evaluation; it is a
list of concrete references and open questions for the mentor.

## 1. SGLang Simulator is the current "HiSim" implementation

The public SGLang repository has `tools/sglang-simulator`.  The SGLang roadmap
issue calls this simulator **HiSim**.

Current docs:

- <https://github.com/sgl-project/sglang/tree/main/tools/sglang-simulator>
- <https://docs.sglang.io/docs/advanced_features/sglang_simulator>

Key properties:

- reuses SGLang's real scheduler, request lifecycle, and KV-cache code while
  replacing model execution with a latency predictor;
- supports a CPU engine (`SGLANG_USE_CPU_ENGINE=1`, `CUDA_VISIBLE_DEVICES=""`);
- validated with SGLang v0.5.16, v0.5.17, v0.5.18, and main at the time this
  note was written;
- server output includes `metrics.json`, `request.jsonl`, `iteration.jsonl`
  with cache metrics.

This is a better reference for the official "真实命中率" than reimplementing
the scheduler ourselves.  The remaining question is the exact commit / model /
tokenizer that the track will use.

## 2. SGLang's AgentX bridge changes the cache workload

Public PR: <https://github.com/sgl-project/sglang/pull/38812>
(closed, not merged as of 2026-12-18; its implementation was still useful as a
public reference).

Added files (not in current `main` at the time of this note):

- `python/sglang/test/agentic_trace_utils.py`
- `python/sglang/test/agentic_trace_replay.py`

The helper converts the public AgentX/Weka skeleton into a `bench_serving`
`agentic-trace` document:

- it only uses per-turn `in` / `out` token counts; it does **not** use
  `hash_ids`;
- it creates synthetic user text of the planned token length in every turn;
- it uses synthetic text that is unique per conversation, so cross-trajectory
  prefix sharing is intentionally eliminated (the comment cites AgentX
  `--cache-bust first_turn_prefix`);
- it preserves within-conversation prefix reuse implicitly through history;
- it supports context-reset segmentation, subagent streams, and per-turn
  `output_tokens`;
- its replay driver sends the server-generated assistant reply back as
  history and reads `cached_tokens` via
  `return_cached_tokens_details: true`.

This is materially different from our current v0.6 simulator default, which
uses the original 64-token `hash_ids` prefix-reuse structure.  The upstream
bridge preserves prompt-length growth but not the original block-level prefix
sharing.  A real server fed the converted trace will therefore have a
different hit-rate curve than a raw-hash simulation.

Our current interpretation of the official wording ("真实命中率受 page 对齐、
并发共享前缀、逐出时机影响") is that the track wants more fidelity than the
PR bridge provides.  But we need the mentor to confirm the evaluated workload.

**2026-12-18 update:** PR #38812 is closed, not merged. Its author states it was
replaced by merged PR #49534 (and #49443), which runs InferenceX's own AgentX
harness rather than this synthetic-message harness. InferenceX's Weka replay
is hash-based and preserves input/output lengths, shared prefixes, subagent
fan-out, inter-turn waits, and KV reuse. This is evidence that SGLang's current
AgentX benchmark leans hash-faithful; it still does not prove which protocol
Track 3.2 uses.

## 3. AIPerf / InferenceX reference path

InferenceX drives AgentX through AIPerf, using the public loaders:

- `semianalysis_cc_traces_weka_062126`
- `semianalysis_cc_traces_weka_062126_256k`

AIPerf's Weka loader is more sophisticated than the SGLang PR bridge: it
reconstructs prompts from `hash_ids`, preserves within-trace LCP structure,
supports tool-shaped messages, subagent topology, delay caps, and a
first-turn cache-bust marker.  References:

- <https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/weka-trace.md>
- <https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/infx/bench/agentic>

This means there are at least two public protocols for "AgentX replay":

1. **hash-faithful**: reconstruct prefixes from `hash_ids` (our v0.6 mode;
   AIPerf-like);
2. **length-synthetic**: preserve per-turn prompt length / decode length and
   use unique synthetic conversations (SGLang PR #38812).

These produce different server hit rates.  Our simulator and trace extension
must be tested against the one the official holding set uses.

## 3b. Hash-expansion timed-trace path (2026-12-17 update)

SGLang PR #47050 adds a `timed-trace` dataset to the newer sglang-bench client:

- <https://github.com/sgl-project/sglang/pull/47050>
- follows vLLM's timed-trace format (`vllm-project/vllm#55937`);
- expands each `hash_ids` chunk to token IDs deterministically, with the last
  chunk partial so the prompt has the trace's exact `input_length`;
- shares a token prefix whenever rows share a hash prefix, and dispatches at
  each row's arrival timestamp;
- records per-request `cached_tokens` and `cached_tokens_details` through the
  prefix cache report.

This is a third, **hash-faithful token-exact** path and is close to our
`export-autobench` bridge.  The PR was still open when checked, so the hidden
evaluation may not use it.  It does support the direction of preserving
`hash_ids` rather than using only per-turn lengths.  Our bridge currently uses
unique first tokens per block rather than the PR's hash-seeded expansion; both
preserve block-prefix structure, but exact token IDs and page-boundary partial
matches may differ.  Confirm with the mentor which path is authoritative.

## 4. Metrics still need care

The SGLang replay driver asks for cache details through
`return_cached_tokens_details`.  `sglang:cache_hit_rate` is a Prometheus gauge
reported per prefill batch in SGLang and is not a run-wide weighted hit rate;
aggregating `cached_tokens` from per-request responses is the more defensible
reference.  In particular, PR #38812's `agentic_trace_replay.py` computes its
`cache_report` as `sum(cached_tokens) / sum(server-reported prompt_tokens)`
across completed turns, matching the weighted definition used here.  The
official metric definition still needs confirmation from the Mentor.

## 5. Local environment breakthrough

The user's WSL2 Ubuntu already has:

- Python 3.12.3;
- NVIDIA GeForce RTX 5060 8GB visible via `nvidia-smi`;
- working network to PyPI, GitHub, and Hugging Face mirrors;
- 7.6GB RAM and ~954GB free disk.

Docker Desktop was also started and its Linux engine works when the DSH
command is given the required permission.  The sandbox blocks both WSL and the
Docker named pipe in workspace-write mode.

We validated the official CPU image `lmsysorg/sglang:v1.0.0-xeon` with
`tools/sglang-simulator[aisimulate]` installed from the image's source tree.
Its Autobench smoke passed with `prefix_cache_reused_ratio=0.25` and per-request
cache-hit fields; the server used **page_size=1**, `radix_eviction_policy=lru`,
and a Unified Radix Cache.  The exact commands and metrics are in
[docs/11-hisim-runbook.md](11-hisim-runbook.md).

This gives us:

- an official CPU HiSim environment (no GPU required);
- a direct experiment path with Autobench prompt token IDs;
- the local RTX 5060 still available for a small-context real SGLang server.

The WSL source installation attempt for v0.5.18 was superseded by the official
v1.0.0 Docker image.  We still need the mentor to identify the exact track
version/model/tokenizer and the AgentX conversion protocol for the final
acceptance run.

## 6. Local implementation of the message bridge (2026-12-18)

SGLang PR #38812 is **closed, not merged** and has been replaced by merged PRs
#49443/#49534 (InferenceX's own AgentX harness).  The v1.0.0 CPU image does not
contain `sglang/test/agentic_trace_utils.py`.  Its public implementation was
nonetheless specific enough to implement an optional
`bench_serving`-message-format compatibility bridge in v0.12:

- new `src/agentic_kvsim/agentic_bridge.py` and CLI
  `agentic-kvsim export-agentic-trace`;
- main-agent requests include both `"n"` and `"s"`; subagent groups are
  opt-in; flattened agents are split by hash-prefix chains;
- per-turn `new_tokens = max(in_k - (in_{k-1} + out_{k-1}), 32)`;
- a prompt drop past 10% starts a new conversation segment;
- each turn is one synthetic user message with deterministic tokenizer-length
  filler; the filler key includes the trace id, segment index, and turn index,
  so each conversation has a unique prefix;
- `--recorded-output-len` makes the replayer send the recorded `output_tokens`
  as `max_tokens`; message-only agentic traces are accepted by `replay` without
  synthetic `cache_keys`.

This is deliberately **length-synthetic**, not hash-faithful.  It mirrors the
SGLang AgentX benchmark's `--cache-bust first_turn_prefix` behavior and its
within-conversation reuse, but it discards cross-trajectory hash sharing.  The
hash-faithful alternatives remain `export-autobench` (our token-ID path) and
the open [SGLang PR #47050](https://github.com/sgl-project/sglang/pull/47050)
(`timed-trace`).

A final message-bridge smoke was run against the local real SGLang server: a
two-turn document generated from one synthetic Weka record was accepted; both
turns succeeded, the recorded max token lengths 4 and 6 were used, the actual
server prompt lengths were 93 and 167 versus the planned 64 and 128 (the delta
is chat-template/tokenizer overhead and filler round-trip slack), and the second
turn reported 64 cached tokens out of 260 prompt tokens.  Evidence:
`results/real_server_message_bridge_smoke.json`.  This validates the bridge and
message-only replay mechanics, not the official hidden AgentX metric.

## 7. Flat-agent session recovery (2026-12-21)

The public [AIPerf Weka trace
guide](https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/weka-trace.md)
documents that many captures interleave parallel agents as flat top-level
requests with no `type: "subagent"` marker.  Treating that stream as one
conversation fakes huge prompt jumps and destroys session semantics.  Its
“Flattened-Agent Detection” rules use hash-list LCP chains:

- **Chain**: a request fully extends a tail, starts after that tail's interval
  ends, and uses the same model;
- **Join seam**: a request keeps only a prefix of a tail and is the same agent's
  continuation iff the longer state is never touched again;
- otherwise the request is a **Spawn** (`<trace>::fa:NNN` or AIPerf's richer
  worker-group/auxiliary classifications).

v0.13 adds `sessionize.py`, implementing the chain/join-seam/spawn subset of
these rules for both main-layer and nested subagent streams.  The 6-trace
sample (658 requests) had 30 explicit session groups; detection derives 44
additional flat-agent sessions, for 74 sessions.  The raw loader assigns a
stable `replay_sequence` from the pre-split global session/turn order; an exact
658-turn fingerprint comparison against the old explicit-session loader showed
the cache request order unchanged.  The message bridge also includes both `n`
and `s` main requests (the sample has 16 top-level `n` requests).

Limitations: our implementation does not reproduce AIPerf's worker-group or
auxiliary-sidecar classification, its parent/join DAG edges, or its full model
inheritance rules.  Whether the Track 3.2 hidden replay expects those semantics
still requires Mentor confirmation.

## 8. Active-request pinning approximation (v0.14)

The custom simulator now supports `--schedule recorded` for both `simulate` and
`sweep`.  A request pins its prompt blocks from its recorded arrival until
`arrival + api_time_ms`; other requests arriving in that window still process
in arrival order but cannot evict the pinned blocks.  A four-turn micro trace
(capacity 3 blocks) changes hit tokens from 64 (serialized) to 128 (recorded).
On the six-trace sample, capacity 2048 blocks raises because the set of active
pinned prefixes cannot fit; capacity 8192 blocks gives the same hit rate as
serialized.  Thus recorded pinning is a fidelity building block, not a full
closed-loop scheduler: admission/queueing/preemption, output-token KV, and the
official SGLang process configuration are still missing.  The official HiSim
backend remains the preferred path for four-policy accuracy until the exact
operating point and admission policy are confirmed.

## 9. Stock v1.0.0 Simulator vs agentic-trace (2026-12-21)

Source inspection of SGLang v1.0.0 clarifies an important scope boundary:

- [`python/sglang/benchmark/datasets/agentic_trace.py`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/benchmark/datasets/agentic_trace.py)
  loads message deltas, uses the server's real assistant reply for the next
  turn, ignores per-turn `prompt_tokens`, has a fixed/default output length, and
  says to use with `--backend sglang-oai-chat`.
- [`benchmark/simulator/bench_serving.py`](https://github.com/sgl-project/sglang/blob/v1.0.0/benchmark/simulator/bench_serving.py)
  requires `--backend sglang`, registers `autobench`, and wraps
  `sglang.benchmark.serving`.  The simulator README's documented datasets are
  Autobench, random, and ShareGPT; it needs a tokenizer/model directory.
- Therefore the stock v1.0.0 CPU Simulator serving adapter is a token-ID path,
  while message-based AgenticTraceDataset requires a chat backend.  Directly
  simulating a bench_serving `agentic-trace` file with this adapter is not the
  documented path; it requires either an upstream HiSim extension or a
  message-to-token-ID bridge with the same tokenizer and assistant history.
- Our official backend deliberately uses the supported Autobench token-ID path
  and is the four-policy accuracy path.  Our optional length-synthetic message
  bridge is for bench_serving compatibility and live replay; it is not yet a
  direct input to the stock official Simulator.

This is recorded as [results/hisim_v1.0.0_agentic_trace_support.json](../results/hisim_v1.0.0_agentic_trace_support.json).
The initial check was source inspection because the Docker daemon was not
running at that time.

On 2026-12-21 we additionally ran the actual v1.0.0
`sglang.benchmark.datasets.agentic_trace.AgenticTraceDataset` inside the GPU
image against our committed message sample.  It loaded **3 conversations /
11 turns** as three rows (turn counts 9/1/1; prompt lengths 63,744/448/640)
and assigned the fixed default output length 220; our additive
session/timing/output_tokens fields were ignored rather than rejected.  The
integration script is `scripts/validate_official_agentic_trace.py` and the
result is `results/agentic_trace_sample_official_load.json`.

A further upstream data point (retrieved 2026-12-21): open PR
[#38423](https://github.com/sgl-project/sglang/pull/38423) reports support for
offline multi-turn chat simulation (`--simulator-mode=offline`,
`--backend=sglang-oai-chat`), session radix cache, and `--session-per-conversation`.
At retrieval it was **open and unmerged**, based on main with commit
`78b0923...`, +855/-31 lines.  Its body says the mocked sampler emits filler
tokens that survive re-tokenization and does not claim recorded-assistant-output
support; its validation uses a generated-shared-prefix 32×10-turn workload and
reports cache-hit tokens about 3.3% low versus real in its test.  This is the
most relevant upstream path we found, but it is not part of the v1.0.0 image
used for our recorded results.  Evidence:
`results/upstream_pr38423_multiturn_simulator_probe.json`.

We need Mentor confirmation on:
- which SGLang version/commit Track 3.2 will use (v1.0.0, main, or a PR like
  #38423);
- whether the evaluation requires direct message-based simulation and/or
  recorded assistant output tokens; and
- whether an upstream simulator extension is expected, or the token-ID
  calibration path used here is accepted.
