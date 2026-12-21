# Five-minute demo and defense script (working draft)

Audience: Track 3.2 judge/mentor or a review call.  Goal: show that the project
is a real trace/replay/simulator pipeline with measured calibration, not only
a mock.  Heavy official/GPU runs are precomputed; do not restart the 12-run
server grid live.

## Pre-demo checklist

- Terminal at repository root; Python environment with `pip install -e ".[dev]"`
  already present.
- `python -m pytest -q` returns `65 passed`.
- Open these files in tabs:
  - [project-abstract.md](project-abstract.md)
  - [error-grid.md](error-grid.md) and [error-grid.csv](error-grid.csv)
  - [results.md](results.md)
  - [trace-format.md](trace-format.md)
  - [docs/13-real-server-calibration.md](../docs/13-real-server-calibration.md)
- Docker is not needed for the live part; the official CPU and local GPU
  results are already saved under `results/`.
- Never show `registration/` or local private files.

## One-command minimal demo

```powershell
python scripts/run_demo.py
```

Expected output: the 13-request fixture simulation (`requests=13`,
`hit_tokens=128`), the message sample (`3 conversations / 11 turns`), and the
recomputed local error grid (`12 combinations`, mean `0.012319pp`, worst
`0.081126pp`, `pass=True excellent=True`).  This uses no Docker, GPU, raw
data, or tokenizer.  Heavy official/GPU runs are precomputed evidence.

## Architecture in one slide

![agentic-kvsim architecture](assets/architecture.png)

One-line summary: AgentX traces are normalized into cache-level and
`bench_serving`-compatible message forms, then evaluated by the custom
simulator, official CPU HiSim, or a real GPU server; official and real-server
measurements feed the error-grid gate.  The editable SVG is
`assets/architecture.svg`.

## Run of show (5 minutes)

### 0:00–0:35 — Problem

"Agentic workloads are not isolated prompts.  They have sessions, tool waits,
spawned/flat agents, long histories, and shared prefixes.  To evaluate KV-cache
policies we need a trace format, a closed-loop replayer, and a CPU simulator
whose cached-token accounting agrees with a real SGLang server."

Say the goal: Track 3.2 four-policy cache simulation with mean error ≤2pp and
worst combination ≤5pp; mean ≤1pp is excellent.

### 0:35–1:40 — Trace and session handling

Show [trace-format.md](trace-format.md) and
[data/samples/agentx_agentic_trace_sample.json](../data/samples/agentx_agentic_trace_sample.json).

Talking points:

- We start from public AgentX/Weka traces; the raw hash form is not the format
  required by `bench_serving`.
- We preserve arrival, tool-wait, model, and session fields; main `n` and `s`
  requests are both included.
- Flattened agents are recovered with a documented hash-prefix-chain rule:
  658 requests and 30 explicit groups become 74 sessions on the public sample;
  `replay_sequence` keeps the old global order stable.
- The optional message bridge follows SGLang PR #38812 and supports
  `--session-prefix`; the committed sample is based on three real AgentX
  sessions (11 turns).
- License/provenance is explicit: raw data is fetched, not redistributed;
  derived synthetic messages carry source metadata.

### 1:40–2:40 — Replayer and two simulators

- Show `agentic-kvsim --help` and `python -m pytest -q` (65 passed).
- Explain the live replayer: sessions are independent, turns are closed-loop,
  assistant replies can be recorded or server-generated, and cache usage comes
  from `usage.prompt_tokens_details.cached_tokens` or native
  `meta_info.cached_tokens`.
- Explain the simulators:
  - dependency-free custom simulator for fast iteration;
  - official SGLang v1.0.0 CPU HiSim backend for accuracy, with bundled Docker
    assets, four policies, capacities, policy configs, serialized requests, and
    optional recorded active-request pinning.
- Do not claim custom SLRU parity: the custom SLRU/TLRU is not calibrated to
  SGLang; the official engine is the accuracy path.

Optional quick command (output should be saved, not piped):

```powershell
python -m agentic_kvsim.cli simulate `
  --trace data/fixtures/flat_agent_weka.jsonl `
  --policy lru --capacity-blocks 16 --mode radix `
  --eviction-granularity page --output results/runs/demo_simulation.json
```

### 2:40–3:45 — Measured result

![Local four-policy error grid](assets/local_error_grid.png)

Show [error-grid.md](error-grid.md) or [error-grid.csv](error-grid.csv).

Say:

- Workload: 142 AgentX-derived requests, `max_prompt≤40960`, output length 1,
  page_size=64; official CPU HiSim vs a real GPU SGLang v1.0.0 server.
- 12 combinations (4 policies × 3 capacities).  10 match exactly; the only
  differences are SLRU/TLRU at 183,360 tokens: 0.066704pp and 0.081126pp.
- Mean absolute error 0.012319pp; worst 0.081126pp; pass and excellent gates
  are satisfied.
- The local model is Qwen2.5-0.5B with a context override to 40,960, so this is
  a local calibration, not an official hidden-model score.
- We will rerun the same grid once the official model/tokenizer/commit are
  confirmed.

### 3:45–4:30 — Rigor and reproducibility

- 65 tests; clean venv install; clean checkout without `data/raw` passes.
- Error-grid tool computes percentage-point errors and completeness gates.
- Workload regeneration is byte-for-byte reproducible (SHA-256 recorded).
- [reproduction.md](reproduction.md) has the exact commands; the manifest
  records image digests, model, commands, and per-row result files.
- Data/source licensing and redaction are documented.

### 4:30–5:00 — Honest limits and next steps

- Official hidden model/protocol and fixed SGLang commit remain unconfirmed.
- Current official Simulator serving adapter is token-ID oriented; direct
  message-based `agentic-trace` simulation and output-token KV remain open.
- Full AIPerf worker/auxiliary semantics and parent/SPAWN/JOIN waits are not
  implemented; recorded pinning is an approximation.
- Next: official-config rerun, upstream SGLang PR for message simulation,
  final submission package.  The public GitHub and ModelScope project/dataset
  pages now exist; see the repository root README for links.

## Likely questions and concise answers

**Q: Is the reported zero/small error an official acceptance result?**
No.  It is a local calibration using Qwen2.5-0.5B and a synthetic AgentX-derived
token workload.  The official fixed model, hidden trace protocol, and capacity
grid still need confirmation.

**Q: Why not use your own simulator for all four policies?**
The custom simulator is fast and useful for iteration, but its SLRU/TLRU
hit-count and protected-segment semantics are not calibrated to SGLang v1.0.0.  We measured
this deviation and chose the official CPU engine for the accuracy path.  A
future step is to align the custom SLRU implementation.

**Q: Why output length 1?**
It isolates input-prefix cache accounting from output-token KV effects, which
are still an open modeling item.  The hidden acceptance may use recorded
assistant tokens; we need the official protocol before claiming coverage.

**Q: What is the difference between the message trace and the cache trace?**
The message trace is the `bench_serving`-compatible artifact: new non-assistant
messages per turn, with additive session/timing fields.  The cache trace adds
64-token block keys for offline simulation.  The message bridge and cache trace
are two representations of the same AgentX source.

**Q: How do you handle flat agents/subagents?**
We use a hash-prefix-chain subset of AIPerf's flat-agent detection, splitting
chains into `<base>::fa:NNN` sessions while preserving replay order.  Explicit
subagent groups are opt-in in the message bridge.  Full worker-group and
parent/SPAWN/JOIN semantics remain future work.

**Q: How do you ensure the real server and simulator see the same tokens?**
For the token-ID calibration they receive the identical Autobench token tuples;
the manifest records the workload SHA, page size, capacities, policy configs,
and server/image digests.  For message traces, recorded assistant history and
the official tokenizer/chat template are required; this is the open part of
the protocol.

**Q: What is your own contribution beyond upstream SGLang?**
Trace normalization and flat-agent sessionization; a reproducible AgentX →
agentic-trace bridge and derived sample; closed-loop replayer and wire
protocols; the custom four-policy simulator and official Docker backend;
recorded active-request pinning experiments; and the acceptance error-grid
calculator with completeness gates.

**Q: What would make this submission fail official acceptance?**
The largest risks are the official protocol/model mismatch, direct message
simulation, output-token KV, and the hidden capacity grid.  We need the mentor
to lock those settings before the final rerun.

## Optional visual assets to add before final slides

- Terminal capture of `65 passed`.
- Screenshot of [error-grid.md](error-grid.md) table.
- The architecture diagram above rendered as an image.
