# Final submission materials

This directory is for the **final** Track 3.2 deliverable. Nothing here is
claimed as complete until it is reproducible and the official deadline is
known.

User-action handoff: [../HANDOFF.md](../HANDOFF.md).

Public links:

- GitHub: https://github.com/Coiss520/agentic-kvsim
- ModelScope project: https://modelscope.cn/models/Coiss520/agentic-kvsim
- ModelScope dataset: https://modelscope.cn/datasets/Coiss520/agentic-kvsim-agentx-trace

Working draft available now:

- [project-abstract.md](project-abstract.md) — working one-page problem, approach,
  results, and limitations.
- [results.md](results.md) — detailed working results, error analysis, failure
  cases, and known limits.
- [reproduction.md](reproduction.md) — exact environment, data, official
  simulator, local real-server grid, and error-grid commands (working draft).
- [demo.md](demo.md) — five-minute walkthrough, likely questions, and honest
  limits.
- [presentation/](presentation/README.md) — 8-slide defense deck (PPTX with
  embedded speaker notes + PDF rendering).
- [upstream-pr.md](upstream-pr.md) — proposed SGLang source changes; **not
  submitted**, awaiting owner authorization and mentor direction.
- [modelscope/](modelscope/README.md) — ModelScope project/dataset page cards
  and the public repository links.
- [trace-format.md](trace-format.md) — formats, conversion rules, licenses,
  known limitations (v0.16.0 working draft; pending official protocol/model).
- [error-grid.md](error-grid.md) — local four-policy × three-capacity result,
  setup, caveats, and evidence (`error-grid.csv` and `error-grid-summary.json`
  are the machine-readable forms; this is **local calibration**, not the
  official hidden-model grid).
- [assets/README.md](assets/README.md) — architecture and error-grid figures
  (SVG + PNG).

Planned contents:

1. `project-abstract.md` — 1-page problem/solution/result summary (working
   draft available);
2. `error-grid.csv` — four policies × capacities, simulated vs real server
   hit rates, signed error, absolute error, pass/fail (local 4×3 grid is now
   available; official hidden-model grid still pending);
3. `trace-format.md` — extended trace schema, compatibility notes, text/token
   bridge, license/redaction statement (working draft available);
4. `reproduction.md` — exact commands from a clean environment, commit,
   SGLang version, model/tokenizer, hardware (working draft available);
5. `results.md` — final metrics, error analysis, failure cases, known limits
   (working draft available);
6. `demo.md` — 5-minute walkthrough script + screenshot/GIF links (working
   draft available; assets still optional);
7. `upstream-pr.md` — PR links to SGLang bench_serving / HiSim if accepted
   (design draft available; no PR opened);
8. `assets/` — figures and small, redistributable artifacts only (architecture
   and local-grid SVG/PNG figures are available).

Before the W8 freeze, add files only after the owning experiment is reproducible
and the result is represented in `docs/03-experiment-log.md`.
