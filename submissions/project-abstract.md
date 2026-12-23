# Agentic KV-Cache Simulator for ModelScope AI Open 2027 Track 3.2

**Working abstract, v0.16.0, 2026-12-21.**  This is a local calibration result,
not an official acceptance score.

## Problem

Agentic LLM workloads are multi-turn sessions with tool waits, parallel or
spawned agents, shared prefixes, and long histories.  Evaluating a KV-cache
eviction policy on such workloads requires (1) a trace format that preserves
arrival order, tool/turn structure, session identity, and assistant history;
(2) a closed-loop replayer; and (3) an offline CPU simulator whose cached-token
accounting agrees with a real SGLang server to within the official error
thresholds.

Track 3.2 asks for an AgentX/Weka-derived trace set compatible with SGLang
`bench_serving`'s `agentic-trace` shape, a closed-loop replayer, and a pure-CPU
simulator supporting `lru`, `slru`, `tlru`, and `priority`.

## Approach

**Trace and session handling.**  We normalize public AgentX/Weka traces into a
cache-level extended JSON form and a `bench_serving`-style message form.  The
loader namespaces trace-local block ids, includes both main-layer `n` and `s`
requests, records arrival/tool/turn metadata, and recovers flattened parallel
agents with an AIPerf-inspired hash-prefix-chain rule (`<base>::fa:NNN`).
Replay order is stabilized by a `replay_sequence` tie-break.  An optional
length-synthetic bridge follows the design of public SGLang PR #38812 and can
select specific sessions with repeatable `--session-prefix` filters.

**Replayer.**  The live path supports closed-loop message sessions (recorded or
server-generated assistant replies), arrival/tool-wait timing, native token-ID
`/generate` replay, and both chat `usage.prompt_tokens_details.cached_tokens` and
native `meta_info.cached_tokens`.

**Offline simulation.**  The dependency-free custom simulator supports all four
requested policies at page granularity.  For accuracy, the package bundles an
official SGLang v1.0.0 CPU HiSim Docker backend (`simulate-hisim` /
`sweep-hisim`), including four-policy/capacity sweeps, page-size selection,
policy configuration, serialized and recorded active-request-pinning schedules,
and parsed official metrics.  A local real-server calibration workflow compares
the same Autobench token-ID workload on both sides.

**Acceptance tooling.**  `error-grid` computes per-combination percentage-point
errors, mean/worst errors, pass (mean ≤2 pp, worst ≤5 pp) and excellent
(mean ≤1 pp) gates, with completeness checks.  Trace format and conversion rules
are documented in `submissions/trace-format.md`.

## Results to date

- **Tests and packaging:** 75 passing tests; v0.16.0 wheel verified in a clean
  venv and a clean no-raw checkout; CI workflow present.
- **Session recovery:** on the public six-trace sample, 658 requests and 30
  explicit groups become 74 sessions (44 derived flat-agent sessions) without
  changing the 658-turn ordering fingerprint.
- **Official CPU simulator grid:** a 142-request, `max_prompt≤40960`,
  page_size=64 AgentX-derived Autobench workload was run for four policies ×
  three capacities (65,536/131,072/183,360 tokens).  Results are recorded in
  `results/hisim_agentx_40960_policy_grid*.json`.
- **Local real-server grid:** the same workload was replayed on a real GPU
  SGLang v1.0.0 server (local Qwen2.5-0.5B, context 40,960 via an override for
  this synthetic cache test, output length 1, serialized requests).  Ten of
  twelve policy/capacity combinations match the official CPU simulator exactly;
  the two remaining 183,360-token SLRU/TLRU differences are 0.066704 pp and
  0.081126 pp.  Mean absolute error is **0.012319 pp** and the worst
  combination is **0.081126 pp**, satisfying the pass gate and the excellent
  mean threshold.  This is a local calibration, not the official hidden-model
  grid.
- **Micro-validation:** a 16-request LRU token-ID pilot matched official HiSim
  at 0.0000 pp; closed-loop chat replay completed all requests and returned
  cached-token usage fields.  A local-Qwen recorded-assistant smoke replayed a
  synthetic two-turn fixture on a fresh server; both turns used recorded
  history, and prompt/cached token counts matched the generation pass
  (93/167; 0/64).  HuggingFace chat-template reconstruction of the prompt
  tokens also matched server observations; `scripts/record_message_assistants.py`
  can record live chat replies into a message trace.  A message-format
  page-cache prototype (`simulate-messages`) now reproduces the same
  prompts/cached tokens offline and reports zero per-request mismatch via
  `compare-requests`; it is not yet an upstream HiSim extension.
- **Message trace sample:** a derived three-session, eleven-turn
  `agentic-trace` sample is committed under `data/samples/`, with provenance,
  license notes, and generation command.  The actual SGLang v1.0.0
  `AgenticTraceDataset` loads it as 3 rows / 11 turns; its default
  `output_len=220` and ignoring of our additive per-turn fields are documented
  in `results/agentic_trace_sample_official_load.json`.
- **Derived six-trace release:** the full derived message-format release for
  all six public sample traces is committed under `data/release/`
  (**74 conversations / 658 turns**, 41.1 MB) and is accepted by the official
  v1.0.0 loader as 74 rows / 658 turns.  It uses the local Qwen tokenizer and
  is not a copy of the raw AgentX corpus.

## Known limitations

- The official fixed model/tokenizer, SGLang commit, hidden trace protocol,
  capacity grid, and hit-rate definition are not yet confirmed by the mentor.
- The new real-server grid uses a local Qwen2.5-0.5B model and a context
  override; it is not an official model evaluation.
- The stock v1.0.0 official Simulator adapter is token-ID oriented; direct
  message-based `agentic-trace` simulation and output-token KV remain open.
  Upstream PR #38423 (open/unmerged on 2026-12-21) reports offline multi-turn
  chat simulation, but the official target SGLang version is still unconfirmed.
- The custom SLRU implementation is not calibrated against SGLang; the official
  HiSim backend is the accuracy path.
- Session recovery is a simplified AIPerf subset; full parent/SPAWN/JOIN waits
  and admission/queue/preemption are not modeled.
- The full 393-trace derived trace set still awaits the official
  tokenizer/protocol and generation/hosting work.  The public
  [GitHub](https://github.com/Coiss520/agentic-kvsim),
  [ModelScope project](https://modelscope.cn/models/Coiss520/agentic-kvsim),
  and [ModelScope dataset](https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace)
  pages now exist.

## Links

- [Trace format and conversion spec](trace-format.md)
- [Detailed results](results.md)
- [Local error grid](error-grid.md)
- [Error-grid CSV](error-grid.csv) and [JSON summary](error-grid-summary.json)
- [Real-server grid manifest](../results/real_server_agentx_40960_grid_manifest.json)
- [Calibration report](../docs/13-real-server-calibration.md)
- [Repository README](../README.md)
- [GitHub public repository](https://github.com/Coiss520/agentic-kvsim)
- [ModelScope project page](https://modelscope.cn/models/Coiss520/agentic-kvsim)
- [ModelScope dataset](https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace)
