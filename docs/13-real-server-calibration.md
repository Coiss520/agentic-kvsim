# Real SGLang server calibration (2026-12-18; local four-policy grid added 2026-12-21)

**Status: local micro-validation, not official Track 3.2 acceptance.** The
official hidden model/tokenizer, SGLang commit, AgentX-to-trace conversion, and
policy/capacity grid are still unresolved. This document records what was
actually measured on a real SGLang v1.0.0 GPU server.

## Scope

The test isolates two things:

1. Whether our token-ID bridge and per-request cache accounting match the
   official CPU HiSim result on the exact same synthetic Autobench tokens;
2. Whether the closed-loop chat replayer works against a live SGLang
   OpenAI-compatible server and reads its cache-report usage fields.

The 2026-12-21 addition extends the token-ID comparison to four policies ×
three capacities on the 142-request AgentX-derived workload.  It still does
**not** validate the official hidden AgentX traces, a fixed official model, or
long-context (256K) behavior.

## Environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060, 8,151 MiB |
| Driver | 610.88 |
| Server image | `lmsysorg/sglang:v1.0.0-cu130-runtime` |
| Image digest | `lmsysorg/sglang@sha256:3770a68e212566200004d4f526fc1d518762a59f281e83817b8e1220a61ebec0` |
| Model | `Qwen2.5-0.5B-Instruct` (ModelScope snapshot, local test only) |
| Model file | `model.safetensors`, 988,097,824 bytes, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| Context length | 16,384 |
| Server max running | 1 (`--max-running-requests 1`) |
| Cache reporting | `--enable-cache-report` |
| Serializer | requests sent one at a time by the client; server also capped at 1 |

The server was started in Docker Desktop. The relevant flags were:

```powershell
python3 -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 30000 `
  --context-length 16384 --max-total-tokens <capacity> --page-size <page-size> `
  --max-running-requests 1 --mem-fraction-static 0.45 `
  --disable-prefill-cuda-graph --disable-decode-cuda-graph `
  --disable-overlap-schedule --enable-cache-report
```

The container received the local model directory as `/model`. CUDA graphs and
overlap scheduling were disabled to keep the small-card run deterministic.

## Workload and metric

The workload is the 16-request, <=8,192-token AgentX pilot exported by our
prefix-faithful Autobench bridge:

- `results/runs/agentx_autobench_8192.jsonl`
- 16 requests, 67,840 input tokens, 7,744 maximum prompt, 346 unique 64-token
  blocks (22,144 unique tokens);
- SHA-256 `39726b4c5dbfb6cf5618d267ddbde11b09cd14b5f6347f72e22d194e948345b9`;
- each request was sent to SGLang's native `/generate` with `input_ids` and
  `max_new_tokens=1`.

The reported cache hit rate is the weighted definition:

```text
sum(meta_info.cached_tokens) / sum(prompt tokens)
```

The official HiSim baseline uses `prefix_cache_reused_ratio` from the
v1.0.0-xeon CPU simulator on the same token workload. Its source result files
are listed below.

## LRU token-ID alignment

The working set is 22,144 unique tokens. The real-server capacities were
65,536 tokens for page_size=64/1 and 8,192 tokens for page_size=64. The
original official p64/p1 files used the CPU simulator defaults: 183,360 and
183,385 tokens respectively (from their server logs); the official p64
cap=8,192 file used 8,192. All configurations except the 8,192-token one hold
the full working set without effective eviction; the 8,192-token alignment
manifest records 15 evicted blocks. The official backend probe separately
reproduced `0.6735849056603773` at page_size=64 with a 65,536-token capacity,
so the page64 real-server capacity is directly matched as well.

| page_size | official capacity | official HiSim | real capacity | real server | absolute difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 183,360 (default) | 0.6735849056603773 | 65,536 | 0.6735849056603773 | 0.0000 pp |
| 1 | 183,385 (default) | 0.6735849056603773 | 65,536 | 0.6735849056603773 | 0.0000 pp |
| 64 | 8,192 | 0.6735849056603773 | 8,192 | 0.6735849056603773 | 0.0000 pp |

This exact agreement is a controlled test of the token IDs, page handling,
cache accounting, and request serialization. It is not evidence that the
official hidden AgentX conversion or acceptance grid is complete.

Evidence:

- [official p64 metrics](../results/hisim_agentx_8192_p64_metrics.json),
  [official p1 metrics](../results/hisim_agentx_8192_p1_metrics.json),
  [official p64 cap=8192 metrics](../results/hisim_agentx_8192_p64_cap8192_metrics.json);
- [official page64/65,536 backend probe](../results/hisim_backend_probe.json)
  (used only for the extra capacity cross-check);
- [custom/HiSim p64/p1 alignment](../results/hisim_agentx_8192_lru_alignment.json),
  [custom/HiSim cap=8192 alignment](../results/hisim_agentx_8192_lru_cap8192_alignment.json);
- [real server p64 result](../results/real_server_agentx_8192_lru.json),
  [real server p1 result](../results/real_server_agentx_8192_lru_p1.json),
  [real server p64 cap=8192 result](../results/real_server_agentx_8192_lru_p64_cap8192.json).

## Four-policy 142-request grid (2026-12-21, local calibration)

The 142-request, `max_prompt_tokens<=40960` AgentX-derived Autobench workload
already used by the official CPU grid was replayed on the local real GPU
server for four policies × three capacities (`page_size=64`, output length 1,
capacity 65,536/131,072/183,360 tokens, server `max_running_requests=1`).  The
local Qwen2.5-0.5B server needed
`SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` and `--context-length 40960`
because its config maximum is 32,768; this is a synthetic cache calibration,
not an official model evaluation.

Absolute error in percentage points (official CPU HiSim minus real server):

| Policy | 65,536 | 131,072 | 183,360 |
| --- | ---: | ---: | ---: |
| lru | 0.000000 | 0.000000 | 0.000000 |
| slru | 0.000000 | 0.000000 | 0.066704 |
| tlru | 0.000000 | 0.000000 | 0.081126 |
| priority | 0.000000 | 0.000000 | 0.000000 |

Summary: 12 combinations, mean absolute error **0.012319 pp**, worst
combination 0.081126 pp (TLRU at 183,360 tokens).  This is within both the
mean ≤2pp/worst ≤5pp pass gate and the mean ≤1pp excellent threshold.  Ten of
twelve combinations match exactly; only the two 183,360-token SLRU/TLRU
combinations differ slightly.

This is a controlled local test with the same token-ID workload, page size,
capacity, output length, and policy configuration on both sides.  It is not the
official hidden model/tokenizer or acceptance grid, and it does not validate
the message-based agentic-trace path or output-token KV.  Recheck once the
official model and SGLang commit are fixed.

The workload can be regenerated byte-for-byte from the public sample with
`export-autobench --trace data/raw/agentx_weka_sample.jsonl --output
results/runs/agentx_hisim_40960_policy_grid.jsonl --max-prompt-tokens 40960
--output-len 1 --gap-ms 100` (SHA-256
`b6968091367e4b042cc34582967c70fa93d37b7aff06c08aecebd7ac25ce9856`); the
generated manifest records the same 142 requests and 3,550,016 input tokens.

Evidence:

- [local 4×3 error-grid result](../submissions/error-grid.md)
- [error-grid CSV](../submissions/error-grid.csv) and
  [JSON summary](../submissions/error-grid-summary.json)
- [real-server grid manifest](../results/real_server_agentx_40960_grid_manifest.json)
- [input rows](../results/agentx_40960_error_grid_input.csv)

## Closed-loop chat replay

The hand-written fixture
[`data/fixtures/extended_agentic_trace.json`](../data/fixtures/extended_agentic_trace.json)
has two sessions and three turns. It was run with
`agentic-kvsim replay`, `--max-concurrency 1`, `--max-tokens 8`, and the
replayer's `return_cached_tokens_details` request flag.

| page_size | requests | successful | prompt tokens | cached tokens | cache hit rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 3 | 3 | 131 | 0 | 0.000000 |
| 1 | 3 | 3 | 131 | 65 | 0.496183 |

The page_size=64 result has zero hits because the synthetic fixture prompts are
only 34, 62, and 35 tokens long, below one 64-token page. The page_size=1
result uses the same requests and gets non-zero hits. This confirms that the
difference is page granularity, not a failed network/replayer path. The
page_size=1 run also demonstrates the requested live semantics: each session
waits, appends the server's real assistant reply, and sends the next turn with
the conversation history; all three requests returned online
`usage.prompt_tokens_details.cached_tokens`.

Evidence:

- [page_size=64 chat replay](../results/real_server_chat_replay.json)
- [page_size=1 chat replay](../results/real_server_chat_replay_p1.json)

### Recorded-assistant replay (2026-12-21)

A synthetic two-turn message fixture
(`data/fixtures/message_recorded_smoke.json`, not AgentX) was used to validate
the recorded-assistant history mode end to end on local Qwen2.5-0.5B.  A
generation pass recorded real assistant replies into the fixture; a fresh
server then replayed the fixture with `--recorded-assistant` and
`--recorded-output-len`, discarding live replies for later-turn history.

| Turn | prompt tokens (generation / recorded) | cached tokens (generation / recorded) | completion tokens (generation / recorded) |
| ---: | ---: | ---: | ---: |
| 0 | 93 / 93 | 0 / 0 | 4 / 4 |
| 1 | 167 / 167 | 64 / 64 | 6 / 6 |

Both recorded-mode requests were `recorded_assistant_used=true`; all measured
prompt/cached/completion values matched the generation pass.  The fixture was
produced by `scripts/record_message_assistants.py`, which records real chat
replies and observed token counts into a trace.  In addition, reconstructing
the prompt token history from the recorded fixture with the HuggingFace Qwen
chat template gave 93/167 prompt tokens, matching the server-observed values
for both turns (the bridge's planned 64/128 lengths are informational only).

This validates the replayer's recorded-history path, the recorder helper, and
deterministic server behavior on a non-AgentX synthetic fixture.  It does not
establish official hidden-model or output-token-KV parity.

Evidence:

- [recorded-assistant replay](../results/real_server_recorded_assistant_replay.json)
- [generation pass](../results/real_server_recorded_assistant_generation.json)
- [comparison evidence](../results/recorded_assistant_smoke_comparison.json)
- [chat tokenization probe](../results/chat_prompt_tokenization_probe.json)

## Limitations and unresolved questions

- The model is a local 0.5B Qwen model, not the official fixed model/tokenizer;
  token text and chat-template prefixes are therefore not official.
- The token workload is a synthetic hash-faithful expansion of AgentX block
  IDs, not original AgentX message text.
- The 16-request workload has only 22,144 unique tokens. The page64/p1 65,536
  runs do not exercise sustained eviction; the 8,192-token run forces
  evictions but the observed hit rate happens to stay unchanged, so this is
  not a full eviction-accuracy benchmark.
- The 16-request pilot validates only LRU; the 142-request local grid above
  extends this to four policies × three capacities but still uses a local
  Qwen2.5 model and synthetic AgentX-derived token workload. Long-context
  (256K) behavior, the official hidden model/tokenizer, and the standalone
  custom SLRU policy calibration remain open.
- Original AgentX model labels are ignored in the single-model workload; the
  official per-model cache-scope rule remains unconfirmed.
- The hidden SGLang commit, AgentX conversion protocol, fixed model/tokenizer,
  capacity grid, and real-server hit-rate definition still require
  Mentor/organizer confirmation. See
  [notes/mentor-questions.md](../notes/mentor-questions.md).

This document and its result files should be cited only as local
micro-validation evidence, never as an official acceptance score.
