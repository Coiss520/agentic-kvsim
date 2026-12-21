# Final submission materials

This directory is for the **final** Track 3.2 deliverable. Nothing here is
claimed as complete until it is reproducible and the official deadline is
known.

Working draft available now:

- [trace-format.md](trace-format.md) — formats, conversion rules, licenses,
  known limitations (v0.16.0 working draft; pending official protocol/model).
- `error-grid` CLI and `error-grid.md`-style results can be generated with
  `python -m agentic_kvsim.cli error-grid` once real-server grid data exists.

Planned contents:

1. `project-abstract.md` — 1-page problem/solution/result summary;
2. `error-grid.csv` — four policies × capacities, simulated vs real server
   hit rates, signed error, absolute error, pass/fail;
3. `trace-format.md` — extended trace schema, compatibility notes, text/token
   bridge, license/redaction statement;
4. `reproduction.md` — exact commands from a clean environment, commit,
   SGLang version, model/tokenizer, hardware;
5. `results.md` — final metrics, error analysis, failure cases, known limits;
6. `demo.md` — 5-minute walkthrough script + screenshot/GIF links;
7. `upstream-pr.md` — PR links to SGLang bench_serving / HiSim if accepted;
8. `assets/` — figures and small, redistributable artifacts only.

Before the W8 freeze, add files only after the owning experiment is reproducible
and the result is represented in `docs/03-experiment-log.md`.
