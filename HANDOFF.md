# Handoff and user-action guide

As of 2026-12-23, this repository is a **locally calibrated working submission**
for ModelScope AI Open 2027 Track 3.2.  It is not yet an official acceptance
result.  The GitHub repository and ModelScope project/dataset pages are live;
the latest message-path prototype commit still needs to be pushed.

## Current snapshot

| Item | State |
| --- | --- |
| Package | `agentic-kvsim` **0.16.0** |
| Tests | **75 passed** |
| Local Git | branch `main`; `origin` configured; message-path/docs commit to be pushed |
| Remote | [GitHub](https://github.com/Coiss520/agentic-kvsim) · [ModelScope model](https://modelscope.cn/models/Coiss520/agentic-kvsim) · [ModelScope dataset](https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace) |
| Registration | submitted 2026-12-15; signup page confirmed; awaiting review |
| ModelScope status | project/dataset pages live; dataset zip and the correct 3.51KB dataset README uploaded, no pre-release badge (optional domain/task classification tip remains); model page README updated but still "预发布" because it has no model weights |
| Official SGLang target | unconfirmed (v1.0.0 image used for calibration; PR #38423 is open/unmerged) |
| Official fixed model/tokenizer/protocol | unconfirmed |
| Local calibration | four-policy × three-capacity grid: mean **0.012319pp**, worst **0.081126pp**, pass + excellent |
| Derived trace release | 74 conversations / 658 turns, 41,083,542 bytes, public six-trace sample |

## What is already in the repository

- **Independent installable package** (`pyproject.toml`, bundled HiSim assets,
  CLI, wheel and clean-venv verification).
- **Trace formats and conversion**:
  - public AgentX/Weka loader with local hash namespacing;
  - flat-agent hash-prefix-chain session recovery;
  - cache-level extended trace;
  - `bench_serving`-style agentic-trace message bridge;
  - full derived six-trace release under `data/release/`.
- **Replayer**: closed-loop sessions, tool waits, native token-ID and chat
  replay, recorded assistant support, cache-usage extraction;
  `scripts/record_message_assistants.py` can record live chat replies into a
  message trace (validated on a local-Qwen synthetic fixture).
- **Simulators**: dependency-free four-policy simulator and official SGLang
  v1.0.0 CPU HiSim backend, with serialized/recorded pinning and Docker assets.
  `simulate-messages` adds message-trace tokenization and page-cache simulation
  with recorded assistant replies; `compare-requests` reports first divergence.
- **Calibration evidence**: local real-server 4×3 grid and complete
  error-grid CSV/JSON gate.
- **Official checks**: actual SGLang v1.0.0 `AgenticTraceDataset` loads the
  sample and full derived release.
- **Submission materials**: abstract, results, trace-format spec, error-grid,
  reproduction guide, demo script, upstream proposal, figures, and an 8-slide
  defense deck (PPTX + PDF with speaker notes).
- **Public-release guards**: `.gitignore` keeps registration/raw/cache/runs
  private; `scripts/audit_public_release.py` runs locally and in CI.

Key entry points:

- [README.md](README.md)
- [submissions/README.md](submissions/README.md)
- [submissions/project-abstract.md](submissions/project-abstract.md)
- [submissions/results.md](submissions/results.md)
- [submissions/reproduction.md](submissions/reproduction.md)
- [submissions/demo.md](submissions/demo.md)
- [submissions/presentation/README.md](submissions/presentation/README.md)
- [docs/03-experiment-log.md](docs/03-experiment-log.md)
- [docs/13-real-server-calibration.md](docs/13-real-server-calibration.md)
- [docs/14-message-simulation.md](docs/14-message-simulation.md)
- [notes/mentor-questions.md](notes/mentor-questions.md)

## P0 — actions only the user/account owner can do

### 1. Get written mentor confirmation

Send the questions in `notes/mentor-questions.md`.  The blocking questions
are:

1. Which fixed **SGLang version/commit** is evaluated?  Is PR #38423 (open,
   unmerged) or a newer main included?
2. Which fixed **model/tokenizer**, context length, page size, capacity grid,
   concurrency, and admission policy are used?
3. Which **hit-rate definition** is used (`cached_tokens` / prompt tokens,
   `prefix_cache_reused_ratio`, or another SGLang metric)?
4. Does the official grid require **recorded assistant output tokens/KV**?
5. Must the full **393-trace** derived corpus be hosted, or is the public
   six-trace derived release acceptable?

Do not hardcode assumptions before these answers arrive.

### 2. Finish registration follow-up

- The signup page currently shows "您已成功提交报名"; this confirms submission,
  not review approval.  Save the screenshot privately; do not commit it.
- Check the ModelScope event page/email/account notifications for review status.
- If Mentor Q&A opens, ask the questions above in writing.

### 3. Maintain the public repositories

The public pages now exist:

- GitHub: https://github.com/Coiss520/agentic-kvsim
- ModelScope project: https://modelscope.cn/models/Coiss520/agentic-kvsim
- ModelScope dataset: https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace

The ModelScope cards and cross-links are live.  Push the latest
message-path/docs commit from the account owner's session:

```powershell
git status
git push
```

The dataset page now contains the zipped release and the correct 3.51KB
`submissions/modelscope/dataset-repo/README.md`; its pre-release badge is gone.
The upload package is
`results/runs/modelscope_upload/agentx_weka_6trace_agentic_trace_qwen.zip`
(27,068,221 bytes; contains the canonical 41MB JSON).  ModelScope's dataset
validation expects data files such as `.jsonl`/`.zip`;
use the zip package rather than the raw `.json`.
An optional classification tip remains; add `domain`/`tags` YAML later if the
page should be fully classified.

The model page remains "预发布" because a model repository normally requires
model weights/structure files.  This project is a tool repository and does not
publish weights; do not upload placeholder weights.  Use the dataset page plus
GitHub as the required public artifacts, or ask the Mentor whether a
创空间/project page is the expected ModelScope presentation.

For future official-result updates, keep the public artifacts synchronized.
Never push `registration/`, `data/raw/`, `data/cache/`, or `results/runs/`.

Suggested public-release checks before pushing:

```powershell
python -m pytest -q
python scripts/run_demo.py
python scripts/audit_public_release.py
```

### 4. Run the official-configuration grid

Once the official model/tokenizer/commit and grid are confirmed:

1. replace the local Qwen model/context settings in
   `submissions/reproduction.md` with the official ones;
2. rerun the official CPU HiSim four-policy sweep and local real-server grid;
3. update `submissions/error-grid.csv`, `error-grid-summary.json`,
   `error-grid.md`, `submissions/results.md`, the abstract, and the result
   slide/figure;
4. keep the old local grid as local-calibration evidence, not as the official
   result.

The current result is local calibration using Qwen2.5-0.5B with a context
override.  Do not present it as an official hidden-model score.

### 5. Upstream SGLang work (optional, but encouraged)

The design is in `submissions/upstream-pr.md`.  No PR has been opened.
The user must fork the SGLang repository, sign any required CLA, and open the
PR under the account owner's GitHub identity.  Coordinate with PR #38423
(offline multi-turn chat simulation, open/unmerged at the time of writing)
before duplicating work.

### 6. Generate a full corpus if needed

The procedural generation command is in `submissions/reproduction.md` and
`data/release/README.md`.  For the full 393-trace corpus, fetch the raw file
first (it is hundreds of MB) and use the same `export-agentic-trace` command
with the official tokenizer.  The result will be much larger; host it on
ModelScope rather than committing it.

## What the agent cannot do

- Contact the Mentor or read private review/registration systems.
- Create/push GitHub or ModelScope repositories without the account owner's
  credentials and authorization.
- Inspect the official hidden traces/model or know the hidden acceptance grid.
- Sign an upstream CLA or open a PR as the account owner.

## Definition of done for the competition

- [ ] Mentor confirms fixed SGLang version, model/tokenizer, protocol,
      hit-rate definition, and capacity/concurrency grid.
- [ ] Official CPU and real-server four-policy grid is reproducible and
      written into the final error table.
- [ ] Public GitHub and ModelScope repositories are live, linked, and include
      the required trace data and license/provenance.
- [ ] Registration review is resolved.
- [ ] Final submission materials and deck are updated with official results.
- [ ] If using upstream contribution, the SGLang PR link is available.
