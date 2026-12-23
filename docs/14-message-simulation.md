# Message-format offline simulation path (2026-12-23 prototype)

The official Track 3.2 slides from the 2026-12-23 SGLang community session
(3.2 slides 44–49) make the intended workflow explicit:

- extend HiSim to simulate per-request KV-cache reads/writes on CPU;
- first check: LRU, increase cache capacity stepwise, find the first request
  whose real/server `cached_tokens` differs, and inspect the cache at that
  request;
- second check: fixed capacity, four eviction policies, and error analysis;
- the replayer waits for each response and tool-call interval; for
  reconciliation both sides use the recorded assistant reply in the next
  turn's input;
- Radix Cache matches complete pages; a partial final page is not a hit.

The package now has a **message-level reference simulator** for that path.
It is not yet an upstream HiSim extension; it gives us an executable bridge
between the message replayer and the page-cache reference model so we can
validate tokenization, page accounting, and per-request divergence while
upstream message/session support is still pending.

## Command

```powershell
python -m agentic_kvsim.cli simulate-messages `
  --trace data/fixtures/message_recorded_smoke.json `
  --tokenizer <local-chat-tokenizer> `
  --policy lru --capacity-tokens 65536 --page-size 64 `
  --details --output results/message_simulator_recorded_smoke.json

python -m agentic_kvsim.cli compare-requests `
  --real results/real_server_recorded_assistant_replay.json `
  --sim results/message_simulator_recorded_smoke.json `
  --output results/message_simulator_replay_comparison.json
```

`simulate-messages` reconstructs each request's full chat prompt with the
tokenizer's chat template from message deltas plus recorded assistant replies.
It matches only complete token pages, inserts full pages completed by the
recorded assistant tokens after the turn, and pins the active request's pages
during its accesses. It requires a recorded `assistant_response` on every
non-final turn; a final turn may omit it.

## Local validation

Using `data/fixtures/message_recorded_smoke.json` (a synthetic two-turn
fixture with recorded local-Qwen replies):

| Turn | Simulated prompt tokens | Real-server prompt tokens | Simulated cached tokens | Real-server cached tokens |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 93 | 93 | 0 | 0 |
| 1 | 167 | 167 | 64 | 64 |

The full run gives 260 prompt tokens and 64 cached tokens
(cache hit rate 0.24615384615384617), identical to
`results/real_server_recorded_assistant_replay.json`. The
`compare-requests` report has zero prompt/cached mismatches and no first
divergence. Test count is now 75.

Evidence:

- `results/message_simulator_recorded_smoke.json`
- `results/message_simulator_replay_comparison.json`
- `results/recorded_assistant_smoke_comparison.json`

## Deliberate limitations

- **Not upstream HiSim.** This is the package's reference page cache. The
  official deliverable still expects extension of SGLang HiSim; this module is
  the bridge needed to validate the message/session path before porting it.
- **Assistant output tokens are derived from the chat template.** The recorded
  assistant text is rendered through the same template; the trailing
  end-of-turn template tokens are included in the inserted assistant pages.
  SGLang's reported `completion_tokens` (4/6 in the fixture) can be smaller
  than the template-derived spans (6/8). This validates page accounting, not
  an official output-token convention.
- **No concurrent session interleaving.** Requests are processed in
  `Trace.ordered_requests` order. Active request pages are pinned, but there is
  no queueing, admission, or interleaved scheduler model.
- **Recorded replies are mandatory on non-final turns.** The public six-trace
  `data/release` file has no recorded assistant replies, so it cannot be used
  directly for multi-turn message simulation; it is still valid for live
  replay and for the official message loader. Generate recorded replies with
  the target model/tokenizer (see `scripts/record_message_assistants.py`) once
  the official model is confirmed.
- Local Qwen results are not official hidden-model or hidden-trace results.

## Next steps

1. Port the same message/session path into the official SGLang HiSim
   extension (or an accepted SGLang fork/patch) after Mentor confirms the
   target version and submission form.
2. Produce a recorded-assistant trace set with the official model/tokenizer.
3. Run the official first check (LRU, stepwise capacities, first per-request
   divergence) and second check (four policies × capacities) on the official
   hidden set.
