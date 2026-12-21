# Local four-policy error grid (working result, 2026-12-21)

**Status: local calibration grid, not official hidden-model acceptance.**
The official fixed model/tokenizer, SGLang commit, and hidden protocol are still
pending Mentor confirmation.  This page records a complete four-policy ×
three-capacity measurement using the public AgentX-derived workload and the
local test model available in this workspace.

![Local four-policy error grid](assets/local_error_grid.png)

## Setup

| Item | Value |
| --- | --- |
| Workload | AgentX public six-trace sample, 142 requests selected by `max_prompt_tokens=40960`; 3,550,016 input tokens, max prompt 40,896, 6,405 unique 64-token blocks |
| Autobench output | `output_len=1`; page_size=64; serialized server (`max_running_requests=1`) |
| Simulator side | Official SGLang v1.0.0 CPU Simulator via this project's official backend, image `agentic-kvsim-hisim:v1.0.0` |
| Real server side | `lmsysorg/sglang:v1.0.0-cu130-runtime` digest `sha256:3770a68e212566200004d4f526fc1d518762a59f281e83817b8e1220a61ebec0` |
| Local model | `Qwen2.5-0.5B-Instruct`, local ModelScope snapshot |
| Context | `--context-length 40960` with `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`; the local model's config maximum is 32,768, so this is a local synthetic cache test, not an official model evaluation |
| GPU server flags | page_size=64, max_running_requests=1, `--mem-fraction-static 0.45`, cache report enabled, CUDA graphs and overlap scheduling disabled |
| Client | `agentic-kvsim replay-autobench`, native `/generate` token-ID requests, one request at a time |
| Policy configs | `lru`, `slru`, `priority`: defaults; `tlru`: `{"threshold":4096,"next_prompt_estimate":512}` (same as official simulator probe) |

## Results

Hit rates are token-weighted `cached_tokens / prompt_tokens`; errors are in
percentage points.  Full per-row sources are in
[error-grid.csv](error-grid.csv) and the JSON summary is
[error-grid-summary.json](error-grid-summary.json).

| Policy | Capacity (tokens) | Blocks | Official HiSim | Real GPU server | Abs error (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| lru | 65,536 | 1,024 | 0.865240044 | 0.865240044 | 0.000000 |
| slru | 65,536 | 1,024 | 0.866339757 | 0.866339757 | 0.000000 |
| tlru | 65,536 | 1,024 | 0.856316141 | 0.856316141 | 0.000000 |
| priority | 65,536 | 1,024 | 0.865240044 | 0.865240044 | 0.000000 |
| lru | 131,072 | 2,048 | 0.884530098 | 0.884530098 | 0.000000 |
| slru | 131,072 | 2,048 | 0.877895762 | 0.877895762 | 0.000000 |
| tlru | 131,072 | 2,048 | 0.873875498 | 0.873875498 | 0.000000 |
| priority | 131,072 | 2,048 | 0.884530098 | 0.884530098 | 0.000000 |
| lru | 183,360 | 2,865 | 0.884530098 | 0.884530098 | 0.000000 |
| slru | 183,360 | 2,865 | 0.877895762 | 0.878562801 | 0.066704 |
| tlru | 183,360 | 2,865 | 0.873262543 | 0.874073807 | 0.081126 |
| priority | 183,360 | 2,865 | 0.884530098 | 0.884530098 | 0.000000 |

Summary:

- combinations: **12**
- mean absolute error: **0.012319 pp**
- worst combination: **TLRU at 183,360 tokens, 0.081126 pp**
- gate: **pass** (mean ≤ 2 pp and worst ≤ 5 pp; also mean ≤ 1 pp ⇒ **excellent**)
- signed mean error: -0.012319 pp

## Evidence and reproducibility

- Input rows: [agentx_40960_error_grid_input.csv](../results/agentx_40960_error_grid_input.csv)
- Configuration/server manifest: [real_server_agentx_40960_grid_manifest.json](../results/real_server_agentx_40960_grid_manifest.json)
- Official simulator sources: [hisim_agentx_40960_policy_grid.json](../results/hisim_agentx_40960_policy_grid.json) and [hisim_agentx_40960_policy_grid_131072_183360.json](../results/hisim_agentx_40960_policy_grid_131072_183360.json)
- Real server per-run files: `results/real_server_agentx_40960_<policy>_cap<capacity>.json` (12 files, listed in the manifest)
- Workload: `results/runs/agentx_hisim_40960_policy_grid.jsonl` (ignored by git; regenerate from the public AgentX sample with `export-autobench --max-prompt-tokens 40960`)
- Calculation command:

```powershell
python -m agentic_kvsim.cli error-grid `
  --input results/agentx_40960_error_grid_input.csv `
  --output-csv submissions/error-grid.csv `
  --output-json submissions/error-grid-summary.json `
  --require-policies lru slru tlru priority `
  --require-capacities-tokens 65536 131072 183360 `
  --require-complete
```

## Interpretation and limits

- This is a controlled local test: the real server and the official CPU
  simulator use the same token-ID workload, page size, capacity, output length,
  and policy configuration.  It validates the official backend's cache
  accounting and policy behavior for this workload.
- It is **not** an official hidden-model run: the local model, context
  override, and synthetic 142-request workload are not the official hidden
  model/tokenizer/trace.
- **LRU, SLRU at 65,536/131,072, priority, and TLRU at 65,536/131,072 match
  exactly.** The remaining small differences are at 183,360 for SLRU/TLRU and
  are well within the official gate.  They should be rechecked once the
  official model/tokenizer and SGLang commit are fixed.
- Output-token KV, message-based agentic-trace simulation, and full
  admission/parent-DAG semantics remain open items.
