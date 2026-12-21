# agentic-kvsim

**A CPU-first trace, replay, and KV-cache calibration toolkit for multi-turn
agentic LLM workloads.**

Submission for **ModelScope AI Open 2027, Track 3.2** — *Agentic trace set,
replayer, and offline KV-cache simulator*.

- [GitHub repository](https://github.com/Coiss520/agentic-kvsim)
- [ModelScope dataset](https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace)
- [Results](https://github.com/Coiss520/agentic-kvsim/blob/main/submissions/results.md)
- [Reproduction commands](https://github.com/Coiss520/agentic-kvsim/blob/main/submissions/reproduction.md)
- [Error grid](https://github.com/Coiss520/agentic-kvsim/blob/main/submissions/error-grid.md)
- [Defense deck (PDF)](https://github.com/Coiss520/agentic-kvsim/blob/main/submissions/presentation/agentic-kvsim-track3.2-demo.pdf)

> **Scope note.** This is a project/tool repository and does not publish
> trained model weights. The numerical results below are local calibration
> results on a local Qwen2.5-0.5B test model. The official fixed
> SGLang/model/protocol for Track 3.2 is still being confirmed with the event
> organizers; local results are not presented as an official hidden-model
> score.

## What it does

`agentic-kvsim` connects three stages of an agentic inference benchmark:

1. **Trace ingestion** — AgentX/Weka JSONL trace loading with local hash
   namespacing, explicit/subagent session recovery, and a length-synthetic
   AgentX → message-format `agentic-trace` bridge.
2. **Closed-loop replay** — session-aware chat replay against a real SGLang
   server, including tool waits, optional recorded assistant histories, and
   cache-usage extraction.
3. **Offline KV-cache simulation** — four eviction policies (LRU, SLRU, TLRU,
   priority), page-granular eviction, optional recorded pinning schedules, and
   the official SGLang v1.0.0 CPU HiSim Docker backend.

It also provides a dependency-free minimal simulator and a signed/absolute
error-grid CLI with explicit pass/excellent gates.

## Current evidence

| Item | Result |
| --- | --- |
| Tests | **65 passed**; GitHub Actions CI runs tests, minimal demo, and public-release audit |
| Public derived trace | 74 conversations / 658 turns; 41,083,542 bytes; synthetic Qwen-tokenizer message format |
| Official loader check | SGLang v1.0.0 `AgenticTraceDataset` loads the sample (3 rows / 11 turns) and the 74-conversation release (74 rows / 658 turns) |
| Local real-server grid | 4 policies × 3 capacities on 142 requests; mean absolute error **0.012319pp**, worst **0.081126pp**; pass and excellent gates met |
| Recorded-assistant check | 2-turn local-Qwen fixture: fresh-server replay matched generation prompts/cached tokens (93/167, 0/64); HF chat-template prompt tokenization also matched server observations |
| Scope | All numbers above are local calibration; official hidden-model/protocol data are still pending |

## Quick start

```bash
git clone https://github.com/Coiss520/agentic-kvsim.git
cd agentic-kvsim

python -m pytest -q
python scripts/run_demo.py
```

The demo needs no Docker, GPU, tokenizer download, or raw AgentX data. The
official CPU HiSim workflow and the 142-request local real-server reproduction
are documented in the GitHub reproduction guide.

## Trace data

The public derived release is
[`data/release/agentx_weka_6trace_agentic_trace_qwen.json`](https://github.com/Coiss520/agentic-kvsim/blob/main/data/release/agentx_weka_6trace_agentic_trace_qwen.json)
with its [release notes](https://github.com/Coiss520/agentic-kvsim/blob/main/data/release/README.md).
It is also hosted as the [ModelScope dataset](https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace).
It is derived from the six public AgentX/Weka sample traces, uses a synthetic
Qwen-tokenizer filler at the trace level, and does **not** redistribute raw
Weka hash rows. Raw AgentX files and registration materials are not included.

## Limitations and open protocol questions

- The official fixed SGLang version/commit, model/tokenizer, hidden-trace
  protocol, capacity/concurrency grid, hit-rate definition, and output-token
  KV semantics are not fully confirmed yet.
- The custom simulator has no full admission/queue/preemption or
  output-token-KV model; the official SGLang CPU HiSim backend is the accuracy
  path for token-ID workloads.
- The public derived release is six traces (74 conversations / 658 turns), not
  the full 393-trace corpus. Full-corpus generation is documented separately.
- The local Qwen2.5-0.5B tests used a local context override and are not the
  official evaluation model.

## License and attribution

Apache-2.0. Source provenance, derived-data notices, and license terms are
recorded in the GitHub repository's `LICENSE` and `NOTICE.md`.
