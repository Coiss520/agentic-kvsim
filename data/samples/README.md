# Derived agentic-trace sample

`agentx_agentic_trace_sample.json` is a small, **derived** sample for exercising
the `bench_serving`-compatible `agentic-trace` shape together with this
project's timing/session extensions. It is not a claim of official calibration
or a replacement for the full public AgentX corpus.

## Provenance and license

- Source dataset: `semianalysisai/cc-traces-weka-062126-256k` (SemiAnalysis,
  Apache-2.0), obtained through `scripts/fetch_agentx_sample.py`.
- The source raw Weka hash rows are **not** included here; only synthetic
  length-matched filler text and derived metadata are redistributed.
- The filler/agentic-trace transformation follows the public design of SGLang
  PR #38812 (Apache-2.0, closed/unmerged). See `NOTICE.md`.
- Local generation tokenizer: `Qwen2.5-0.5B-Instruct` (local copy under
  `data/cache/models/Qwen2.5-0.5B-Instruct`; not redistributed).
- Generated: 2026-12-21; SHA-256:
  `f3161fc86050f37534d55375df9ec63680c0678ae9d7498087182bc7d15874e1`;
  size: 492,067 bytes.

## Selected sessions

The sample contains three selected main-agent flat sessions (AIPerf-inspired
hash-prefix-chain IDs) from the public six-trace sample:

| Session id | Turns | Planned prompt tokens summed | Max planned prompt |
| --- | ---: | ---: | ---: |
| `002001296e8a8c38ad9d7cc436d691afc602::fa:000` | 9 | 653,952 | 84,800 |
| `0196085d85d2075a50b74cd8795ffbdcea9a::fa:003` | 1 | 448 | 448 |
| `03e110ac6921c2fe9ac7772a9654314a2beb::fa:001` | 1 | 640 | 640 |

Generation command:

```powershell
python -m agentic_kvsim.cli export-agentic-trace `
  --input data/raw/agentx_weka_sample.jsonl `
  --tokenizer data/cache/models/Qwen2.5-0.5B-Instruct `
  --output data/samples/agentx_agentic_trace_sample.json `
  --session-prefix 002001296e8a8c38ad9d7cc436d691afc602::fa:000 `
  --session-prefix 03e110ac6921c2fe9ac7772a9654314a2beb::fa:001 `
  --session-prefix 0196085d85d2075a50b74cd8795ffbdcea9a::fa:003
```

The generated top-level metadata records the session prefixes, generator,
sessionization method, seed, and summary statistics. Generation is deterministic
for the same tokenizer, input, seed, and options.

## Format

- Top-level `metadata` plus `conversations`, matching the
  `bench_serving` `AgenticTraceDataset` shape.
- Each turn has new `messages` (one synthetic user message containing the new
  filler), plus additive fields: `prompt_tokens`, `output_tokens`,
  `session_id`, `turn_index`, `arrival_ts_ms`, `tool_wait_ms`, and (when
  available) `api_time_ms`, `ttft_ms`, `model`.
- No `cache_keys` are included: this sample is for live message replay and
  format compatibility, not for the hash-level offline simulator.
- The stock v1.0.0 `AgenticTraceDataset` ignores the additive fields and
  generates the assistant reply at replay time; it also uses a fixed/default
  per-turn output length rather than our per-turn `output_tokens`.
- The sample is **not** the full trace set.  A larger derived release covering
  all six public traces is at
  [../release/agentx_weka_6trace_agentic_trace_qwen.json](../release/agentx_weka_6trace_agentic_trace_qwen.json)
  (74 conversations / 658 turns; see [../release/README.md](../release/README.md)).
  The full 393-trace corpus still requires the official model/tokenizer and
  protocol; record the model/tokenizer and exact command before releasing it.
