# Results and failure analysis (working draft, v0.16.0)

**Status:** local calibration and engineering results, 2026-12-21.  These are
not official hidden-model acceptance scores.  The official fixed model,
tokenizer, SGLang commit, hidden protocol, and capacity grid still need Mentor
confirmation.

## Verification summary

| Check | Result | Evidence |
| --- | --- | --- |
| Unit/integration tests | **75 passed** | `python -m pytest -q` |
| Wheel | v0.16.0 built and clean-venv installed | `results/packaging_verification_v0.16.0.json` |
| Clean checkout | 65 tests pass without `data/raw` | `results/clean_checkout_test_v0.16.0.json` |
| Local real-server 4×3 grid | mean 0.012319pp, worst 0.081126pp, pass + excellent | [error-grid.md](error-grid.md), [error-grid.csv](error-grid.csv) |
| Official message-loader check | v1.0.0 `AgenticTraceDataset` accepts the sample (3 rows / 11 turns) and the full six-trace release (74 rows / 658 turns) | `results/agentic_trace_sample_official_load.json`, `results/agentic_trace_full_release_official_load.json` |
| Recorded-assistant real-server smoke | 2/2 success; recorded history used on both turns; prompt/cached tokens match generation pass (93/167; 0/64) | `results/recorded_assistant_smoke_comparison.json` |
| Message-format offline simulation | prompts 93/167 and cached 0/64 match real-server recorded-assistant replay; per-request comparison has zero mismatches | `results/message_simulator_recorded_smoke.json`, `results/message_simulator_replay_comparison.json` |
| Official hidden-model grid | **not available/not claimed** | awaiting mentor/protocol/model |

## 1. Trace set and session recovery

- Public AgentX six-trace sample: **658 requests**, **30 explicit session
  groups**, **74 sessions** after flat-agent recovery (**44 derived flat-agent
  sessions**).  The 658-turn cache-fingerprint order is unchanged after
  sessionization.
- The committed derived message sample has **3 sessions, 11 turns**, 492,067
  bytes, with source/session/timing metadata and no raw hash rows.
- The full derived release for the public six-trace sample has **74
  conversations, 658 turns**, 41,083,542 bytes, including recovered flat-agent
  and explicit subagent sessions.  The official v1.0.0 `AgenticTraceDataset`
  loads it as 74 rows / 658 turns.  It is Qwen-tokenizer-derived and not the
  raw 393-trace corpus.
- The public full-corpus figures recorded in the data notes are 393 traces,
  68,266 requests, 6,891,228,864 input tokens, and 58,728,807 output tokens
  (314/79 train/holdout split); the full corpus is not redistributed by this
  repository.
- Sessionization is a simplified AIPerf-inspired hash-prefix-chain subset:
  flat agents are split into `<base>::fa:NNN` chains; worker-group/auxiliary
  classification and a full parent/SPAWN/JOIN DAG are not implemented.
- Source trace and format references: [trace-format.md](trace-format.md),
  [data/samples/README.md](../data/samples/README.md),
  `results/sessionization_probe.json`.

## 2. Official CPU HiSim four-policy grid

The 142-request AgentX-derived Autobench workload (`max_prompt<=40960`,
output length 1, page_size=64, serialized server) was simulated with SGLang
v1.0.0 CPU HiSim.  Hit rates (`cache_hit_rate` = `prefix_cache_reused_ratio`):

| Policy | 65,536 | 131,072 | 183,360 |
| --- | ---: | ---: | ---: |
| lru | 0.865240044 | 0.884530098 | 0.884530098 |
| slru | 0.866339757 | 0.877895762 | 0.877895762 |
| tlru | 0.856316141 | 0.873875498 | 0.873262543 |
| priority | 0.865240044 | 0.884530098 | 0.884530098 |

This is the authoritative four-policy accuracy path implemented by this
project.  The custom dependency-free simulator is useful for fast iteration,
but its SLRU and TLRU semantics are not yet calibrated against SGLang.

Evidence: `results/hisim_agentx_40960_policy_grid.json` and
`results/hisim_agentx_40960_policy_grid_131072_183360.json`.

## 3. Local real-server four-policy grid

The same 142-request token-ID workload was replayed on a local real GPU SGLang
v1.0.0 server for four policies × three capacities.  Absolute errors (pp)
against official CPU HiSim:

![Local four-policy error grid](assets/local_error_grid.png)

| Policy | 65,536 | 131,072 | 183,360 |
| --- | ---: | ---: | ---: |
| lru | 0.000000 | 0.000000 | 0.000000 |
| slru | 0.000000 | 0.000000 | 0.066704 |
| tlru | 0.000000 | 0.000000 | 0.081126 |
| priority | 0.000000 | 0.000000 | 0.000000 |

- 12 combinations; **mean absolute error 0.012319pp**; **worst 0.081126pp**
  (TLRU at 183,360 tokens).
- Pass gate: mean ≤2pp and worst ≤5pp.  Excellent threshold: mean ≤1pp.  Both
  are satisfied on this local grid.
- Ten of twelve combinations match exactly; only the two 183,360-token
  SLRU/TLRU combinations differ.
- Local setup: Qwen2.5-0.5B-Instruct, context 40,960 with
  `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` (model config maximum 32,768),
  output length 1, page_size=64, serialized requests.  This is a synthetic cache
  calibration, not an official model result and not the hidden message-trace
  protocol.

Evidence: [error-grid.md](error-grid.md), [error-grid.csv](error-grid.csv),
[error-grid-summary.json](error-grid-summary.json),
`results/real_server_agentx_40960_grid_manifest.json`, and 12
`results/real_server_agentx_40960_<policy>_cap<capacity>.json` files.

## 4. Replayer and message-bridge validation

- **16-request LRU token-ID pilot:** official HiSim and real server both
  reported **0.6735849056603773**.  Official p64/p1 files used default
  capacities 183,360/183,385 while the real server used 65,536, and a separate
  official page64/65,536 probe also matched; both sides additionally matched at
  page_size=64 with an 8,192-token capacity.  The 16-request workload has a
  22,144-token working set; the 8,192-token run forces eviction.
- **Closed-loop chat replay:** 3/3 requests succeeded; page_size=1 cached
  65/131 tokens, page_size=64 cached 0/131 for the short-prompt fixture.
- **Message-bridge smoke:** 2/2 requests succeeded on a 2-turn bridge trace;
  actual prompt tokens were 93/167 vs planned 64/128, and the second turn
  cached 64/260 prompt tokens.  This exposes a limitation of length-synthetic
  filler text: filling to recorded lengths does not guarantee exact server
  token counts.
- **Sessionization/order:** the six-trace sample's 658-turn fingerprint order
  is preserved; flat-agent recovery increases sessions from 30 explicit groups
  to 74.
- **Recorded-assistant real-server smoke:** a synthetic two-turn fixture was
  generated with local Qwen2.5, then replayed on a fresh server with
  `--recorded-assistant`.  Both turns used recorded history; prompt tokens
  93/167 and cached tokens 0/64 matched the generation pass.  The HF Qwen
  chat-template reconstruction also gave 93/167 prompt tokens, matching server
  observations.  `scripts/record_message_assistants.py` records live chat
  replies and observed token counts back into a message trace.  This validates
  the recorded-history mechanism and prompt tokenization for a deterministic
  local model, not the official model or output-token KV.
- **Message-format offline prototype:** `simulate-messages` reconstructs full
  prompts from message deltas and recorded assistant replies via the chat
  template, matches only complete 64-token pages, and inserts the recorded
  assistant's complete pages after each turn. On the synthetic local-Qwen
  fixture it reports prompt 93/167 and cached 0/64, matching the real server.
  `compare-requests` aligns the two per-request series and reports zero
  prompt/cached mismatches and no first divergence. This is still the
  package's reference page cache, not an upstream HiSim extension; assistant
  template tokens include end-of-turn tokens (6/8) while server completion
  counts are 4/6, so output-token semantics remain version-dependent.

Evidence: `results/real_server_agentx_8192_lru*.json`,
`docs/13-real-server-calibration.md`,
`results/real_server_chat_replay*.json`,
`results/real_server_message_bridge_smoke.json`,
`results/sessionization_probe.json`.

## 5. Recorded active-request pinning

- Micro 4-turn, capacity 3 blocks: serialized hit tokens 64 vs recorded
  128; recorded mode lets an active request's pinned prefix survive a later
  request.
- Six-trace sample: at capacity 2,048 blocks, recorded mode raises because all
  evictable leaves are pinned; at capacity 8,192 blocks both serialized and
  recorded hit rates are 0.9400184354684945.
- Pinning is a fixed-arrival approximation; there is no admission/queue or
  preemption, and output-token KV and full request locks are not yet modeled.

Evidence: `results/pinning_probe.json`, `tests/test_pinning.py`.

## 6. Failure analysis and known limitations

1. **Official protocol unresolved.**  The track emphasizes bench_serving
   `agentic-trace` message compatibility, while current SGLang AgentX
   benchmarking uses InferenceX-style hash/AIPerf tooling.  The hidden protocol
   and fixed model/tokenizer/commit still need written confirmation.  Upstream
   PR #38423 (open/unmerged on 2026-12-21) reports offline multi-turn chat
   simulation; whether Track 3.2 targets v1.0.0, main, or that PR is unknown.
2. **Local model/context.**  The real-server grid uses Qwen2.5-0.5B with a
   context override to 40,960; it is not an official model evaluation.
3. **Message-based offline simulation.**  Stock v1.0.0 Simulator serving
   requires a token-ID backend; direct agentic-trace chat simulation requires an
   extension.  The custom simulator also does not tokenize messages.
4. **Output-token KV.**  The calibration grid uses output length 1.  Larger
   recorded assistant outputs and their KV blocks are not modeled faithfully.
5. **Custom SLRU/TLRU parity.**  The custom SLRU differs substantially from
   SGLang; the official backend is used for accuracy.  The custom simulator must
   not be presented as the authority for SLRU/TLRU.
6. **Session/DAG completeness.**  Simplification of AIPerf flat-agent detection
   means worker-group/auxiliary classification and parent/SPAWN/JOIN waits are
   incomplete.
7. **Distribution/account actions.**  The public GitHub and ModelScope
   project/dataset pages now exist, but full 393-trace derived-set publication,
   registration review, final mentor sign-off, and the official-config rerun
   remain outstanding.

## 7. Reproduction pointers

- [trace-format.md](trace-format.md): source shape, session recovery, both
  derived formats, Autobench workload, licenses, and open questions.
- [Local real-server grid setup and commands](../docs/13-real-server-calibration.md):
  environment, hardware, image digest, workload reproduction, and caveats.
- `results/real_server_agentx_40960_grid_manifest.json`: workload SHA, model,
  server/client command templates, policy configs, and per-row result files.
- The grid calculation command is documented in [error-grid.md](error-grid.md).
