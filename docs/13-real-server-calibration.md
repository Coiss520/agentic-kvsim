# Real SGLang server micro-validation (2026-12-18)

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

It does **not** validate the official hidden AgentX traces, a fixed official
model, the four-policy grid, or long-context (256K) behavior.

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

## Limitations and unresolved questions

- The model is a local 0.5B Qwen model, not the official fixed model/tokenizer;
  token text and chat-template prefixes are therefore not official.
- The token workload is a synthetic hash-faithful expansion of AgentX block
  IDs, not original AgentX message text.
- The 16-request workload has only 22,144 unique tokens. The page64/p1 65,536
  runs do not exercise sustained eviction; the 8,192-token run forces
  evictions but the observed hit rate happens to stay unchanged, so this is
  not a full eviction-accuracy benchmark.
- Only LRU was real-server validated. Four-policy/real-server and long-context
  AgentX comparisons remain open; the standalone custom SLRU still needs
  policy calibration.
- Original AgentX model labels are ignored in the single-model workload; the
  official per-model cache-scope rule remains unconfirmed.
- The hidden SGLang commit, AgentX conversion protocol, fixed model/tokenizer,
  capacity grid, and real-server hit-rate definition still require
  Mentor/organizer confirmation. See
  [notes/mentor-questions.md](../notes/mentor-questions.md).

This document and its result files should be cited only as local
micro-validation evidence, never as an official acceptance score.
