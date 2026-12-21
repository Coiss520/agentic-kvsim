# Notices

This project is being built for **ModelScope AI Open 2027, Track 3.2**
(`Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器`).

## Upstream references

- **SGLang** (Apache-2.0): the simulator follows the observable semantics of
  SGLang's radix cache and eviction policies. The policy names, scoring
  semantics, and acceptance context are documented in
  `docs.sglang.io/docs/advanced_features/radix_eviction_policy` and the
  upstream `python/sglang/srt/mem_cache/` sources. No SGLang source file is
  vendored here.
- **AgentX / Weka traces** by SemiAnalysis (Apache-2.0):
  `semianalysisai/cc-traces-weka-062126-256k`. The converter consumes the
  published JSONL format. The dataset is not redistributed in this repository.
- **SGLang Simulator / HiSim** references are used only to guide architecture
  and comparison; the initial scaffold is an independent reference model.
- **SGLang AgentX agentic-trace bridge**: the optional message bridge in
  `agentic_bridge.py` follows the length-synthetic conversion design of public
  SGLang PR #38812 (`sglang/test/agentic_trace_utils.py`, Apache-2.0), with
  additional timing/session metadata for this project. The PR was closed and
  unmerged when referenced; no SGLang source file is vendored here.
- **AIPerf Weka trace guide** (NVIDIA, Apache-2.0): the flat-agent session
  recovery in `sessionize.py` follows the conceptual hash-prefix chain,
  join-seam, and spawn rules documented in the public guide. It is an
  independent simplified implementation; no AIPerf source file is vendored.

## Scope note

The repository currently contains a **v0 reference simulator**, not a claim of
validated SGLang parity. See `docs/03-experiment-log.md` for what has actually
been measured and what remains to be calibrated against a real server.
