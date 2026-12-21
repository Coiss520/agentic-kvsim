# Data

## Raw data (not committed)

`data/raw/agentx_weka_sample.jsonl` is a 6-trace / ~4.8 MB head sample of:

- Dataset: `semianalysisai/cc-traces-weka-062126-256k`
- License: Apache-2.0
- Source: <https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k>
- Full size: 568,864,747 bytes, 393 traces
- SHA-256 of our 6-trace sample:
  `a25026dcb30fb81a374546de11e6094a101ce9d8e9cb89ff627cc55e1a85f7de`

Fetch a new sample:

```powershell
python scripts/fetch_agentx_sample.py
```

The script uses an HTTP Range request against `hf-mirror.com`, keeps only
complete JSONL lines, and stops after 6 complete traces. Increase
`--max-bytes` if needed. For the full corpus, download `traces.jsonl` with
`huggingface_hub` or a mirror.

Download the complete 393-trace corpus with checksum verification:

```powershell
python scripts/download_agentx_full.py
```

Expected full file:

```text
bytes:  568864747
sha256: e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef
```

The downloader streams to a `.part` file, verifies size and SHA-256, and only
then replaces the destination. Use `--force` to replace an existing mismatched
file.

In this workspace the verified full file is
`data/raw/agentx_weka_full.jsonl` (ignored by Git). It contains 393 traces,
68,266 requests, 6,891,228,864 input tokens and 58,728,807 output tokens.
The 2027-seed, 0.2-holdout split manifest is
`results/agentx_weka_full_split_manifest.json`.

Do not commit raw traces: the file is large and the repository license is not
the dataset license. The dataset remains Apache-2.0 and must be fetched from
its source.

## Derived message sample (committed)

`samples/agentx_agentic_trace_sample.json` is a 3-session, 11-turn derived
`agentic-trace` sample generated from selected sessions of the public sample
with the local `Qwen2.5-0.5B-Instruct` tokenizer. It contains synthetic
length-matched filler text and derived timing/session metadata, not raw hash
rows. See [samples/README.md](samples/README.md) for provenance, generation
command, license notes, and limitations; the sample is not the full trace set.

## Derived six-trace release (committed)

`release/agentx_weka_6trace_agentic_trace_qwen.json` is the full derived
message-format release for the public six-trace sample: **74 conversations /
658 turns**, including recovered flat-agent and explicit subagent sessions,
41,083,542 bytes.  It is generated with the same local Qwen tokenizer and
contains synthetic filler plus derived timing/session/output-length metadata.
It is a derived artifact, not a copy of the raw AgentX JSONL; raw files are
still fetched.  See [release/README.md](release/README.md) for SHA-256,
generation command, official-loader validation, and limitations.  The full
393-trace corpus can be converted with the same command after fetching the raw
file, but the result will be much larger than this repository release.

## Fixtures (committed)

| File | Purpose |
| --- | --- |
| `fixtures/synthetic_agentx.jsonl` | Hand-written Weka-format traces for deterministic pipeline tests |
| `fixtures/flat_agent_weka.jsonl` | Interleaved flat-agent, join-seam, and subagent-internal chain cases |
| `fixtures/extended_agentic_trace.json` | Extended trace JSON example with messages + cache_keys + timing |
| `fixtures/message_recorded_smoke.json` | Synthetic two-turn message fixture with local-Qwen recorded assistant replies; recorded-assistant real-server smoke |

The synthetic fixture deliberately reuses the same local block numbers in
different traces. The loader must namespace them; this is covered by
`tests/test_trace.py`.

## Schema facts

- One JSON object per line for Weka.
- Each request has `t` (seconds), `type` (`n`/`s`/`subagent`), `in`, `out`,
  `hash_ids`, optionally `model`, `api_time`, `ttft`, `think_time`.
- `hash_ids` are 64-token blocks in a trace-local namespace.
- `subagent` entries contain their own `requests`; inner requests keep
  timestamps in the root trace time base.
- Main-layer requests can be `n` or `s`; both are replayed as turns. Many
  captures also flatten parallel agents into the top-level stream. The loader
  recovers `<base>::fa:NNN` sessions using hash-prefix chain evidence and a
  simplified AIPerf-inspired join-seam/spawn rule.
- Equal arrival timestamps are resolved with the derived `replay_sequence`
  field (not present in the raw corpus), preserving the pre-split deterministic
  order for cache simulation.
- Do not infer global reuse across traces from numeric hash equality.
