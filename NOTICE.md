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
  published JSONL format. The raw dataset is not redistributed in this
  repository. Derived synthetic-length message artifacts
  (`data/samples/` and `data/release/`) are included with provenance and
  tokenizer caveats documented in their READMEs.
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
- **SGLang PR #38423** (open/unmerged at the time of writing): referenced only
  as the active upstream multi-turn Simulator work in our proposal; no source
  from that branch is vendored here.

## Scope note

This repository is at **v0.16.0** with local official/real-server calibration,
not a claim of official hidden-model acceptance. The repository includes
official CPU Simulator orchestration, custom simulators, a replayer, trace
artifacts, and working submission materials. See
`docs/03-experiment-log.md`, `docs/13-real-server-calibration.md`, and
`submissions/results.md` for measured results and remaining limitations.
