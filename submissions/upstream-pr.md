# Upstream SGLang proposal (draft, not submitted)

**Status:** design note only.  No SGLang pull request has been opened yet; the
repository owner must create the fork/PR after Mentor/official acceptance
direction is confirmed.  This file lists concrete, small upstream changes that
would make Track 3.2-style agentic trace evaluation reproducible in SGLang.

## Relevant public context

- SGLang v1.0.0 `AgenticTraceDataset` uses message deltas and documents a chat
  backend (`--backend sglang-oai-chat`); it feeds the server's real assistant
  replies into later turns and uses fixed/default output length.
- v1.0.0 `benchmark/simulator/bench_serving.py` requires `--backend sglang`
  and registers a token-ID Autobench dataset.  Message-based agentic traces are
  not part of that adapter's documented path.
- Public PR #38812 (closed/unmerged) implemented a length-synthetic AgentX
  replay client.  Current SGLang AgentX work uses InferenceX/AIPerf-style
  hash-flat-agent tooling (PRs #49443/#49534).  PR #47050 explores timed-trace /
  hash-chunk expansion.
- Our local source-inspection evidence:
  `results/hisim_v1.0.0_agentic_trace_support.json`.

## Active upstream work to coordinate with

Open PR [#38423](https://github.com/sgl-project/sglang/pull/38423)
("Support simulating multi-turn conversations and session radix cache",
ykdcai) was inspected on 2026-12-21.  It is **open and unmerged**, based on
main, and reports offline multi-turn chat simulation with
`--simulator-mode=offline`, `--backend=sglang-oai-chat`,
`--session-per-conversation`, session radix cache support, and a mocked sampler
that emits re-tokenization-stable filler tokens.  Its reported validation uses
generated-shared-prefix 32×10-turn workloads, and cache-hit tokens were about
3.3% low versus real in its B200 test.  The PR body does not claim
recorded-assistant-output support.

Implication: Proposal 2 should not duplicate #38423.  The more useful upstream
contribution from this project is likely (a) agentic-trace extension fields and
recorded-assistant fixtures, and (b) validation on AgentX-derived workloads,
either as additions to #38423 or as follow-ups after it lands.  The target
SGLang commit/version still must be confirmed by the mentor.

Evidence: `results/upstream_pr38423_multiturn_simulator_probe.json`.

## Proposal 1 — optional session/timing fields in agentic-trace

Add optional, backward-compatible fields to each turn of the existing
`AgenticTraceDataset` conversation shape:

- `session_id`: stable conversation/session identifier;
- `turn_index`: zero-based turn index;
- `arrival_ts_ms` / `tool_wait_ms`: scheduling and tool-wait offsets;
- `output_tokens` (or `completion_tokens`): recorded output length;
- optional `assistant_response` for recorded-history replay;
- optional `model` / `priority`.

Requirements:

- old two-field records continue to load unchanged;
- default `bench_serving` behavior is unchanged unless an opt-in flag is used;
- loader exposes the fields in its `DatasetRow`/metadata without tokenizing
  free text;
- tests cover old and extended fixtures, session boundaries, and missing fields.

Why: Track 3.2 requires recorded assistant history and session/timing data so
that the simulator and server see the same prefix.  These fields are additive
and do not force a particular replay implementation.

## Proposal 2 — token-ID simulator path for agentic traces

Either:

1. document and maintain a bridge from agentic-trace messages to the Simulator's
   token-ID Autobench format (the path used by this project), including
   recorded assistant replies and exact tokenizer/chat-template handling; or
2. extend the Simulator benchmark adapter to tokenize message turns with the
   server's model tokenizer and insert recorded assistant tokens into the
   subsequent turns.

A minimal milestone is an opt-in `agentic-trace-to-autobench` preprocessing
step with a pinned tokenizer, explicit session/turn metadata, and a manifest
containing workload hash and conversion parameters.  Message-trace support
should not silently fall back to synthetic lengths.

Acceptance checks for this proposal:

- the same prompt token IDs are fed to a real server and the Simulator;
- assistant history tokens from the trace (or generated server output) are
  identified unambiguously;
- `prefix_cache_reused_ratio` and real-server cached tokens are compared on the
  same capacity/page size/request count;
- a small four-policy grid reproduces within the documented error gate.

## Proposal 3 — output-token KV in simulated traces

Define an optional turn field for recorded output tokens (or a token-ID suffix
plus a marker for which tokens were generated versus prompt).  The Simulator
can then:

- prefill the prompt;
- append generated output KV exactly once;
- preserve the boundary for the next turn's prefix;
- report cached tokens without counting the previous output generation as a
  prompt hit.

This is needed before output-token KV can be claimed.  The current local grid
uses output length 1 to isolate input-prefix accounting; that limitation is
explicit in our results.

## Suggested PR sequence

1. **Small, low-risk PR:** document the v1.0.0 adapter scope and add optional
   extension-field parsing/tests to `AgenticTraceDataset` (Proposal 1).  This
   can be opened without changing simulator scheduling.
2. **Medium PR:** add the recorded-history/token-ID conversion bridge
   (Proposal 2) with a manifest and reproducible example.
3. **Follow-up:** output-token KV trace fields and simulator accounting
   (Proposal 3), only after the official protocol/commit is fixed.

Our repository can supply reproducible AgentX-derived fixtures and cross-checks
for these changes, but cannot sign the CLA or open a PR under the project
owner's GitHub account.

## What the user must do to submit an upstream PR

1. Confirm Track 3.2/Mentor direction and the pinned SGLang commit.
2. Create/authorize the public GitHub repository and fork the SGLang repo.
3. Open an issue or PR with the proposal and link our evidence.
4. Sign the contributor license agreement where required.

Until then, link this design note in the final submission rather than claiming
an upstream PR.  No upstream link is currently available.
