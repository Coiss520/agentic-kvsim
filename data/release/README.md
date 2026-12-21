# Derived AgentX agentic-trace release (public six-trace sample)

This directory contains a **derived** trace set generated from all six public
AgentX/Weka traces in the repository's fetch sample.  It is not the raw AgentX
download and is not the full 393-trace corpus; raw traces are still fetched
from the upstream Apache-2.0 dataset.

Public project pages: [GitHub](https://github.com/Coiss520/agentic-kvsim),
[ModelScope project](https://modelscope.cn/models/Coiss520/agentic-kvsim), and
[ModelScope dataset](https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace).

## File

`agentx_weka_6trace_agentic_trace_qwen.json`

- Size: **41,083,542 bytes**
- SHA-256: `53b509337c8b9e94b693b83a72ae94307a25252f3f08343779799aee8c1556bb`
- Shape: top-level `metadata` + `conversations`; each conversation is a list
  of turns with new non-assistant `messages` and additive scheduling fields.
- Scope: **74 conversations / 658 turns**, including the 44 recovered
  flat-agent sessions and explicit subagent groups; min/avg/max turns per
  conversation are 1 / 8.9 / 55.
- Planned prompt statistics: max prompt **257,965** tokens; summed per-turn
  prompt tokens 61,148,058; output tokens 667,657.  (Summed prompt tokens
  include repeated history and are not a unique-token count.)
- Contains no raw Weka hash rows and no `cache_keys`; it is a message-format
  release for compatibility/replay, not the hash-level cache simulator input.

## Provenance and license

- Source: `semianalysisai/cc-traces-weka-062126-256k` (Apache-2.0), six-trace
  public sample.  Raw source files are not redistributed here.
- Generator: `agentic_kvsim.agentic_bridge` (length-synthetic conversion
  following public SGLang PR #38812 design; see `NOTICE.md`).
- Filler tokenizer used locally: `Qwen2.5-0.5B-Instruct` (local ModelScope
  snapshot; not redistributed).
- Sessionization: simplified AIPerf-inspired hash-prefix chains
  (`hash-prefix-chain-v1`), main-layer `n`/`s` included and subagent groups
  included.  Full worker-group/auxiliary and parent/SPAWN/JOIN DAG semantics
  are not implemented.
- The synthetic filler is tokenizer-dependent.  The official Track 3.2 fixed
  model/tokenizer is still unconfirmed; regenerate with the official tokenizer
  before treating token counts as official calibration data.

Regenerate with (run from your repository root; `<REPO_ROOT>` below is your
checkout path):

```powershell
python -m agentic_kvsim.cli export-agentic-trace `
  --input data/raw/agentx_weka_sample.jsonl `
  --tokenizer data/cache/models/Qwen2.5-0.5B-Instruct `
  --output data/release/agentx_weka_6trace_agentic_trace_qwen.json `
  --include-subagents
```

The generator may warn that Qwen2.5-0.5B's local tokenizer context limit is
shorter than the 256K-scale prompt lengths in the sample; the release is meant
for the target long-context model, and the tokenizer warning does not alter the
recorded target lengths.  Validate the official loader with:

```powershell
docker run --rm --entrypoint python3 `
  -v <REPO_ROOT>:/workspace -w /workspace `
  lmsysorg/sglang:v1.0.0-cu130-runtime `
  /workspace/scripts/validate_official_agentic_trace.py `
  --sample data/release/agentx_weka_6trace_agentic_trace_qwen.json `
  --output results/agentic_trace_full_release_official_load.json
```

Observed: official SGLang v1.0.0 `AgenticTraceDataset` loads **74 rows / 658
turns** with default `output_len=220`; additive per-turn fields are ignored by
that loader (see `results/agentic_trace_full_release_official_load.json`).

## What this release does and does not provide

- Provides arrival/tool/turn metadata, session ids, model labels, recorded
  output lengths, and all public-sample requests in the `bench_serving`-style
  message shape.
- Does not contain recorded assistant reply text/tokens; the official loader's
  chat replay expects server replies, and the Track 3.2 recorded-assistant
  protocol is still unconfirmed.
- Does not contain output-token KV blocks; output-token KV is an open modeling
  item.
- Does not substitute for the full 393-trace AgentX corpus; generate that from
  the full download if needed (the derived file will be much larger).
