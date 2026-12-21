# Official HiSim / SGLang Simulator runbook (validated 2026-12-17)

We now have a working **official** SGLang Simulator (HiSim) environment.  This
is the CPU-only reference for SGLang scheduling and KV-cache behavior; it is
not our custom `agentic-kvsim` simulator.

> **v0.8+ preferred path:** use `agentic-kvsim simulate-hisim` or
> `agentic-kvsim sweep-hisim` for the automated trace → Autobench → Docker →
> metrics pipeline.  See `docs/12-hisim-backend.md`.  The manual commands in
> this runbook remain useful for debugging the underlying official image.

## Image and version

```text
tag:   lmsysorg/sglang:v1.0.0-xeon
digest: sha256:6ff47a1a68073ab1c999099519e80d63ad776fe1b0ed4a08745152501ed33722
```

The base image already contains:

- SGLang v1.0.0 (CPU engine);
- the source tree at `/sgl-workspace/sglang`;
- `tools/sglang-simulator` and its example assets;
- the `sglang` Python environment at `/opt/.venv`.

It does **not** install the `sglang-simulator` Python package or its
`aisimulate` extra.  We build a small derived image for that:

```bash
docker build -t agentic-kvsim-hisim:v1.0.0 \
  -f docker/HiSim.Dockerfile docker
```

`docker/HiSim.Dockerfile` uses the pinned digest above and installs
`tools/sglang-simulator[aisimulate]` into `/opt/.venv`.

The derived image `agentic-kvsim-hisim:v1.0.0` was built successfully and
verified with:

```text
sglang 1.0.0
simulator /sgl-workspace/sglang/tools/sglang-simulator/src/sglang_simulator/__init__.py
```

## Smoke test

```bash
docker run --rm --shm-size=2g --entrypoint bash \
  -v "$PWD":/workspace \
  agentic-kvsim-hisim:v1.0.0 \
  /workspace/scripts/docker_smoke_hisim.sh
```

The smoke uses SGLang's own `timestamp-trace-example.jsonl` with token-ID
Autobench prompts.  The official simulator reported:

```text
num_requests:                3
total_input:                 12
total_output:                12
prefix_cache_reused_ratio:   0.25
prefix_cache_device_hit_ratio: 0.25
total_new_input:             9
```

Per request:

```text
req 1: before_adder_device_hit_len = 0
req 2: before_adder_device_hit_len = 3   # [100,101,102] shared with req 1
req 3: before_adder_device_hit_len = 0
```

The raw artifacts are archived as
`results/official_hisim_v1.0.0_smoke_metrics.json` and
`results/official_hisim_v1.0.0_smoke_requests.jsonl`.

## AgentX Autobench alignment pilot

`agentic-kvsim export-autobench` expands selected AgentX blocks to
prefix-faithful token IDs (unique first token per block).  The pilot selected
16 requests with prompt length <= 8192 tokens (67,840 total input, 346 unique
blocks) and ran them against official HiSim with:

```text
server:  --max-running-requests 1 --page-size 64|1 --radix-eviction-policy lru
client:  autobench, --use-trace-timestamps, no --max-concurrency
```

Custom block-level LRU hit rate and official HiSim
`prefix_cache_reused_ratio` both equal **0.6735849056603773** for page sizes
1 and 64, and for the 8192-token capacity run.  The custom capacity was
2865 blocks (183,360 tokens, default-capacity comparison) or 128 blocks
(8192-token comparison).  This is a high-capacity and a moderate low-capacity
LRU pilot; the separate 142-request local four-policy × three-capacity grid is
recorded in docs/13 and `submissions/error-grid.md`.

Operational finding: do **not** pass `--max-concurrency 1` to the client.  The
simulator waits for its expected total request count while the concurrency
gate waits for the first response, causing a deadlock.  Send the whole trace
and use server-side `--max-running-requests 1` for a serialized comparison.

Policy caveat (v1.0.0): on a 142-request probe at 65,536-token capacity,
official LRU differs from our custom LRU by only 0.17pp, but official SLRU
is near LRU (0.86634) while the custom SLRU is 0.07422.  Official SLRU with
`protected_threshold=1` equals LRU exactly.  Disabling chunked prefill did
not reconcile the custom SLRU.  Therefore the custom simulator's SLRU/TLRU
hit-count semantics are **not calibrated** against this SGLang build.  Pin the
official SGLang commit/release and, for four-policy predictions, prefer the
official HiSim engine rather than our reimplementation.

Evidence:

- `results/agentx_autobench_8192_manifest.json`
- `results/hisim_agentx_8192_lru_alignment.json`
- `results/hisim_agentx_8192_lru_cap8192_alignment.json`
- `results/hisim_agentx_40960_policy_probe.json`

## Observed server defaults

The smoke server log shows the following relevant configuration:

```text
page_size:                    1
radix_eviction_policy:        lru
max_total_num_tokens:         183385
context_len:                  40960
enable_hierarchical_cache:    false
reverse attention backend:    torch_native
```

Most importantly, **page size 1** lets SGLang reuse the 3-token shared prefix
of a 4-token request.  Our current custom simulator operates at the AgentX
64-token block.  This is a concrete, measured source of possible mismatch; the
official page size and granularity must be confirmed by the mentor.

## Autobench format

HiSim can consume raw prompt token IDs without chat text:

```json
{"prompt":[100,101,102,103],"prompt_len":4,"output_len":4,"timestamp":0}
{"prompt":[100,101,102,104],"prompt_len":4,"output_len":4,"timestamp":75}
```

This gives us a direct way to compare our block-level simulator with the
official cache on an identical token payload: expand each AgentX 64-token
block to a deterministic 64-token sequence, preserve the exact block order,
and feed the same token arrays to HiSim.  The token content is synthetic but
the prefix-equality structure is exact.

## Remaining uncertainty

The official benchmark might use one of two quite different AgentX replay
protocols:

1. **raw-hash / prefix-faithful** (AIPerf-style; our current v0.6 model), or
2. **length-synthetic** (SGLang PR #38812; unique synthetic conversations,
   only per-turn token lengths are preserved).

Both are possible and produce different server hit rates.  We now have the
official simulator to measure both, but we still need the mentor to identify
which one the hidden acceptance uses.  See
[docs/10-agentx-replay-and-hisim.md](10-agentx-replay-and-hisim.md) and
`notes/mentor-questions.md`.

### v1.0.0 simulator adapter scope (2026-12-21)

The v1.0.0 `benchmark/simulator/bench_serving.py` adapter requires
`--backend sglang` and registers the token-ID Autobench dataset.  The
`AgenticTraceDataset` (`python/sglang/benchmark/datasets/agentic_trace.py`)
expects message deltas and documents `--backend sglang-oai-chat`.  Our runbook
therefore uses Autobench token-ID workloads for the official engine; direct
chat agentic-trace simulation needs an upstream HiSim extension or an equivalent
tokenizer/history bridge, which remains an open task.  Source inspection details
are in [docs/10-agentx-replay-and-hisim.md](10-agentx-replay-and-hisim.md)
(section 9).
