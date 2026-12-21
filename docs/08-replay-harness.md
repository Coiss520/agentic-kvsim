# Live replay harness (v0.3)

`src/agentic_kvsim/replay.py` implements the closed-loop client required by
Track 3.2.  It is deliberately separate from the offline simulator: the
replayer talks to a live server, while the simulator consumes the resulting
per-request evidence.

## What it guarantees

- One session is processed strictly in order: send turn N → wait for response →
  append assistant reply → wait the next turn's tool interval → send turn N+1;
- sessions are independent; their histories never mix;
- the server response's assistant message (not a guessed reconstruction) is
  appended to history by default;
- with `--recorded-assistant`, a turn's `assistant_response` is used in history
  instead of the server's generated reply, so the next prompt can match a
  recorded server run token-for-token;
- usage extraction accepts:
  - OpenAI `usage.prompt_tokens_details.cached_tokens`;
  - fallback `usage.cached_tokens`;
  - native SGLang `meta_info.cached_tokens`;
- per-request latency, prompt/completion/cached tokens, finish reason, assistant
  length/hash, and raw usage are written to JSON;
- a failed turn stops only that session and is recorded as `status: "error"`.

## Requirements

### Trace

- Every turn must contain at least one entry in `messages`. The raw
  AgentX/Weka JSONL is hash-only; convert it with `export-agentic-trace` or
  provide an extended/message-only trace first. Message-only traces without
  `cache_keys` are accepted by this live replayer.
- `messages` contains only that turn's new non-assistant messages, matching the
  SGLang agentic-trace convention.
- Optional per-turn `assistant_response` enables recorded-assistant replay.
- `tool_wait_ms` is the wait before that turn, after the previous response.
- The raw Weka loader now splits flattened parallel agents into hash-prefix
  chain sessions (`<base>::fa:NNN`).  It does not yet enforce AIPerf's
  parent/SPAWN/JOIN DAG waits; these sessions are treated as independent
  sessions.

### Server

For SGLang's OpenAI-compatible server, start with cache reporting enabled so
that the chat response includes cached prompt tokens:

```text
--enable-cache-report
```

The native `/generate` route returns `meta_info.cached_tokens`; the library
also parses that shape for future token-ID replay.

## Example

```powershell
python -m agentic_kvsim.cli replay `
  --trace data/fixtures/extended_agentic_trace.json `
  --base-url http://127.0.0.1:30000 `
  --model <served-model-name> `
  --max-concurrency 1 `
  --output results/runs/replay_baseline.json
```

Useful flags:

- `--max-concurrency N`: at most N sessions are active; each holds one in-flight
  request at a time;
- `--respect-arrival`: sleep for each session's first-turn arrival offset
  (relative to the earliest session); subsequent turns remain closed-loop;
- `--recorded-assistant`: prefer each turn's recorded assistant reply;
- `--api-key-env NAME`: read a bearer token from an environment variable;
- `--max-tokens`, `--temperature`, `--timeout`: request controls.

The default is one session at a time, suitable for the first single-session
alignment step.  Concurrency should be raised deliberately and recorded in the
run manifest.

## Deliberate limitations

- No text/token bridge yet for AgentX hash-only rows;
- no retries on transient server errors;
- concurrency is session-level worker count; queued sessions start later;
- only the first-turn arrival offset is preserved; later turns are closed-loop,
  not raw-timestamp scheduled;
- one global `max_tokens` and temperature per run; the trace's per-turn
  `output_tokens` is not yet forced;
- no Prometheus `/metrics` scrape yet; `sglang:cache_hit_rate` evidence must be
  captured separately;
- recorded assistant mode uses text content, not full tool-call message objects.

## Why these limits matter

The first real-server milestone (L1–L2) only needs:

1. one session;
2. one or two turns with a shared prefix;
3. `--enable-cache-report`;
4. a comparison of response `cached_tokens` against our offline simulation.

Get that right before testing concurrency, outputs, or long contexts.  Every
new feature must keep the current 30-test suite green.
