---
license: Apache License 2.0
tasks:
  - text-generation
---

# AgentX/Weka six-trace derived agentic message trace

Derived message-format agentic trace set for **ModelScope AI Open 2027,
Track 3.2**.

- [Project repository (GitHub)](https://github.com/Coiss520/agentic-kvsim)
- [ModelScope project page](https://modelscope.cn/models/Coiss520/agentic-kvsim)
- [Detailed release notes](https://github.com/Coiss520/agentic-kvsim/blob/main/data/release/README.md)
- [Agentic trace format](https://github.com/Coiss520/agentic-kvsim/blob/main/submissions/trace-format.md)

## Contents

| Item | Value |
| --- | --- |
| File | `agentx_weka_6trace_agentic_trace_qwen.json` |
| Size | 41,083,542 bytes |
| SHA-256 | `53b509337c8b9e94b693b83a72ae94307a25252f3f08343779799aee8c1556bb` |
| ModelScope upload package | `agentx_weka_6trace_agentic_trace_qwen.zip` (27,068,221 bytes; contains the canonical JSON; SHA-256 `a92ca7b29b32f6fccd0e8fe930ecc1e9e1a91fb79dd0ec89bd3aaa7dbdc8064b`) |
| Shape | 74 conversations / 658 turns; top-level `metadata` + `conversations` |
| Source scope | Six public AgentX/Weka sample traces; includes recovered flat-agent sessions and explicit subagent groups |
| Tokenization | Synthetic Qwen2.5 tokenizer filler; **not** the official fixed Track 3.2 tokenizer unless confirmed by the organizers |
| Contents | New non-assistant per-turn `messages`, plus additive session/timing/output metadata; no raw Weka hash rows, no `cache_keys`, no raw source files |

## Provenance and license

- Upstream source: `semianalysisai/cc-traces-weka-062126-256k` (Apache-2.0);
  raw source files are not redistributed.
- Derived artifacts and release notes are Apache-2.0; see the project
  [NOTICE.md](https://github.com/Coiss520/agentic-kvsim/blob/main/NOTICE.md).
- The length-synthetic message bridge follows the design of public SGLang PR
  #38812; sessionization is a simplified AIPerf-inspired hash-prefix-chain
  implementation. See the GitHub release notes for details.
- This is the public six-trace derived release, **not** the full 393-trace
  AgentX corpus. The full corpus has not been generated for this release.

## Usage

On ModelScope, upload `agentx_weka_6trace_agentic_trace_qwen.zip` and this
`README.md` at the repository root.  The zip contains the canonical JSON file
above; extracting it reproduces the listed SHA-256.  ModelScope's dataset file
check expects data files in formats such as `.jsonl`/`.zip`, which is why the
dataset page uses the zip package rather than the raw `.json` upload.

The dataset is in the message format accepted by the SGLang v1.0.0
`AgenticTraceDataset`; in our validation, that loader read it as **74 rows /
658 turns** with default `output_len=220`. Per-turn additive session/timing/
output-token fields are ignored by that loader. The dataset contains no
recorded assistant reply text or output-token KV blocks.

Validate with the script documented in the project's
[reproduction guide](https://github.com/Coiss520/agentic-kvsim/blob/main/submissions/reproduction.md)
or load it directly with the official SGLang agentic-trace dataset loader.

## Caveats

- Token counts and filler tokenization are synthetic and depend on the
  tokenizer; regenerate with the official model/tokenizer when the event
  confirms it.
- The dataset does not contain raw AgentX/Weka rows, model weights, or the full
  corpus.
- Numerical calibration claims in the project repository are local
  calibration results, not an official hidden-model acceptance result.
