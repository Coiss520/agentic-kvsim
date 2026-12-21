# Official HiSim Backend (`simulate-hisim` / `sweep-hisim`)

The built-in Python simulator (`simulate`, `sweep`) is dependency-free and
useful for fast iteration.  Its v0.9 page-granular eviction brings LRU/TLRU/
priority close to official HiSim, but it is still not the authority for
eviction-policy semantics: on the 142-request probe, SGLang v1.0.0's SLRU
still differs from the custom reimplementation by tens of percentage points
(the earlier node-granularity probe differed by about 79pp; see
`results/hisim_agentx_40960_policy_probe.json` and
`results/hisim_agentx_40960_custom_page_policy_grid.json`).

`simulate-hisim` is the accuracy path.  It:

1. loads our AgentX/extended trace;
2. exports a prefix-faithful Autobench token-ID workload;
3. starts the official SGLang Simulator in the prepared Docker image;
4. sends the workload with server-side `--max-running-requests 1`;
5. parses the official `metrics.json` into the same summary fields used by
   the custom simulator.

The v1.0.0 simulator serving adapter is token-ID oriented: it requires
`--backend sglang` and documents Autobench.  The message-based
`AgenticTraceDataset` expects a chat backend.  Our backend therefore accepts
hash/token-level traces; direct agentic-trace chat simulation remains an
upstream extension/known gap (see docs/10 section 9 and
`results/hisim_v1.0.0_agentic_trace_support.json`).

## Prerequisites

- Docker Desktop or Docker Engine;
- the container runner and pinned Dockerfile are bundled in the installed
  package (a source checkout also works);
- build the derived CPU image:

```powershell
agentic-kvsim build-hisim-image
```

The Dockerfile is pinned to
`lmsysorg/sglang:v1.0.0-xeon@sha256:6ff47a1a68073ab1c999099519e80d63ad776fe1b0ed4a08745152501ed33722`
and installs `tools/sglang-simulator[aisimulate]`.  Override the image with
`--image` or `AGENTIC_KVSIM_HISIM_IMAGE`; keep the SGLang version/commit in
the report, because eviction-policy hit accounting can change between
releases.

## One configuration

`agentic-kvsim simulate-hisim` can be run from any directory after install:

```powershell
agentic-kvsim simulate-hisim `
  --trace data/raw/agentx_weka_sample.jsonl `
  --max-prompt-tokens 40960 `
  --workload-name hisim_probe.jsonl `
  --policy slru --capacity-tokens 65536 --page-size 64 `
  --output results/hisim_probe_slru.json
```

Useful switches:

- `--workdir`: persistent workspace to mount as `/workspace`; if omitted, a
  source checkout at the current directory wins, otherwise the package uses
  `~/.agentic-kvsim/hisim` (override with `AGENTIC_KVSIM_HISIM_WORKSPACE`);
- `--max-requests`, `--output-len`, `--gap-ms`, `--timestamp-mode`: Autobench
  selection/timing;
- `--policy-config` or `--policy-config-file`: JSON object such as
  `{"protected_threshold": 1}`; an absent/empty config preserves upstream
  defaults;
- `--image`, `--page-size`, `--max-running-requests`, `--bench-timeout`;
- `--extra-server-args`: shell-like extra SGLang server flags;
- `--dry-run`: export the workload and print the Docker command without running
  the simulator.

## Four-policy grid

```powershell
agentic-kvsim sweep-hisim `
  --trace data/raw/agentx_weka_sample.jsonl `
  --max-prompt-tokens 40960 `
  --workload-name agentx_hisim_grid.jsonl `
  --policies lru slru priority tlru `
  --capacities-tokens 65536 131072 183360 `
  --policy-configs-file experiments/configs/hisim_policy_configs.json `
  --run-prefix hisim_grid `
  --output results/hisim_grid.json
```

The config file in that command uses the SGLang-documented TLRU parameters
`{"threshold": 4096, "next_prompt_estimate": 512}`.  SLRU and priority use
upstream defaults when no mapping is supplied.  The command writes one
`results/runs/<run>/metrics.json` per configuration and a combined result with
`runs` and `rows`.

## What the backend guarantees

- The workload's request count is checked against `num_prompts` before Docker
  runs, preventing the known simulator expected-request deadlock.
- The client is not given `--max-concurrency 1`; serialization is server-side.
- Official metrics are kept verbatim, and `cache_hit_rate` is
  `prefix_cache_reused_ratio`; `hit_tokens` is `total_input - total_new_input`.
- The image tag, policy config, capacity, page size, and paths are recorded in
  each result.

## Real-server calibration workflow

Use the same Autobench JSONL on both sides:

```powershell
python -m agentic_kvsim.cli export-autobench `
  --trace data/raw/agentx_weka_sample.jsonl `
  --output results/runs/hisim_calib_8192.jsonl `
  --max-prompt-tokens 8192 --max-requests 16 --output-len 1 --gap-ms 100

python -m agentic_kvsim.cli simulate-hisim `
  --trace data/raw/agentx_weka_sample.jsonl `
  --max-prompt-tokens 8192 --max-requests 16 --output-len 1 --gap-ms 100 `
  --policy lru --capacity-tokens 65536 --page-size 64 `
  --output results/runs/hisim_calib_8192.json

python -m agentic_kvsim.cli replay-autobench `
  --input results/runs/hisim_calib_8192.jsonl `
  --base-url http://127.0.0.1:30000 --max-tokens 1 `
  --output results/runs/real_server_replay.json
```

`replay-autobench` posts `input_ids` to SGLang's native `/generate` endpoint
and aggregates `meta_info.cached_tokens`; its weighted
`cached_tokens / prompt_tokens` is comparable to official HiSim's
`prefix_cache_reused_ratio`, provided the server model/tokenizer, context/page
configuration, request count, and serialization match.  The server's
`--enable-cache-report` is needed for the OpenAI chat path; the native
`/generate` path already returns `meta_info.cached_tokens`.

## Local real-server micro-validation (2026-12-18)

The official CPU HiSim path was cross-checked against a local real GPU server:
`Qwen2.5-0.5B-Instruct` on SGLang v1.0.0 (`v1.0.0-cu130-runtime`, RTX 5060
8 GB). `replay-autobench` sent the same 16-request Autobench token IDs to the
native `/generate` endpoint. Official HiSim reported `0.6735849056603773` at
page_size=64/1 with its default capacities (183,360/183,385) and at
page_size=64 with 8,192 tokens; the real server reported the same value at
page_size=64/1 with 65,536 tokens and at page_size=64 with 8,192 tokens. All
non-8,192 configurations held the 22,144-token working set without effective
eviction; a separate official page64/65,536 probe also matched. A live
OpenAI-compatible chat replay also returned `usage.prompt_tokens_details.cached_tokens`:
with the 3-request short-prompt fixture, page_size=1 produced 65/131 cached
tokens and page_size=64 produced zero (prompts below one page), with all
requests succeeding. This is local micro-validation,
not the official hidden model/protocol/grid. Details and caveats:
[docs/13-real-server-calibration.md](13-real-server-calibration.md).

## Current findings and limitations

- End-to-end backend validation on the 16-request LRU pilot:
  `cache_hit_rate=0.6735849056603773`, identical to the earlier manual
  official run and to the custom LRU.  Evidence:
  `results/hisim_backend_probe.json`.
- Four-policy official grid (142 requests, page_size=64, serialized):

  | policy | 65,536 tokens | 131,072 tokens | 183,360 tokens |
  | --- | ---: | ---: | ---: |
  | LRU | 0.865240044 | 0.884530098 | 0.884530098 |
  | SLRU | 0.866339757 | 0.877895762 | 0.877895762 |
  | priority | 0.865240044 | 0.884530098 | 0.884530098 |
  | TLRU | 0.856316141 | 0.873875498 | 0.873262543 |

  TLRU uses `threshold=4096`, `next_prompt_estimate=512`.  Priority equals LRU
  because the corpus has no priority field.  Evidence:
  `results/hisim_agentx_40960_policy_grid.json` and
  `results/hisim_agentx_40960_policy_grid_131072_183360.json`.
- Page-size control: an official LRU run at page_size=1 and 65,536 tokens on
  the same workload also produced `0.865240044`, equal to page_size=64.
  Evidence: `results/hisim_agentx_40960_page1_lru_65536.json`.  This is a
  useful sanity check, not a resolution of the hidden page-size question.
- The official backend currently uses **one global cache** across all requests
  in the exported workload.  It does not yet split a mixed-model trace into
  per-model cache pools; custom `cache_scope=per_model` remains a separate
  model.
- The Autobench bridge expands Weka 64-token block IDs into synthetic token
  IDs.  It preserves block-prefix structure but is not a tokenizer bridge for
  real text/chat traces.
- AgentX has no request-priority field, so `priority` is expected to equal LRU
  on this corpus.  Real-server/priority-scheduling behavior remains to be
  validated separately.
- A standalone `pip install` includes the Python backend and tests, but using
  this accuracy path requires the repository's Docker runner and a prepared
  image.  The dependency-free custom simulator remains installable on a plain
  CPU machine.
- The 2026-12-18 real-server check used a local 0.5B model and a synthetic
  16-request workload; the official fixed model/tokenizer, SGLang commit,
  AgentX conversion, and four-policy real-server grid are still unresolved.
