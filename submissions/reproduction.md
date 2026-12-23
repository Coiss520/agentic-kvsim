# Reproduction guide (working draft, v0.16.0)

This guide records the commands needed to reproduce the current local
calibration.  The official hidden model/tokenizer and Track 3.2 protocol are
still unconfirmed; do not treat local results as official acceptance scores.

## Environment used for the recorded results

| Item | Value |
| --- | --- |
| Host | Windows + WSL2/Docker Desktop, CPython 3.13.9 |
| Package | `agentic-kvsim` **0.16.0** |
| Code/results commits | code v0.16.0 at `8edd29a`; local 4×3 grid recorded at `209dc7e` |
| GPU | NVIDIA GeForce RTX 5060, 8,151 MiB, driver 610.88 |
| GPU image | `lmsysorg/sglang:v1.0.0-cu130-runtime`, digest `sha256:3770a68e212566200004d4f526fc1d518762a59f281e83817b8e1220a61ebec0` |
| CPU simulator image | `agentic-kvsim-hisim:v1.0.0` (derived from official v1.0.0-xeon simulator) |
| Local model | `Qwen2.5-0.5B-Instruct` snapshot at `data/cache/models/Qwen2.5-0.5B-Instruct` (not redistributed) |
| Local test context | 40,960 via `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`; config maximum is 32,768 |

The local model is only a test fixture.  The official fixed model/tokenizer,
SGLang commit, and acceptance grid must be supplied/confirmed by the
organizers.

In the commands below, `<REPO_ROOT>` is the path to your checkout of this
repository and `<LOCAL_MODEL_DIR>` is your local `Qwen2.5-0.5B-Instruct`
snapshot.  Replace the placeholders with your actual paths; no personal path
is required in the repository.

## 1. Install and run tests

```powershell
Set-Location <REPO_ROOT>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

# Optional: tokenizer-dependent message bridge / model bridge
python -m pip install -e ".[bridge]"

# Optional: fetch scripts
python -m pip install -e ".[data]"

python -m pytest -q
# expected: 65 passed
```

The clean-checkout evidence is
`results/clean_checkout_test_v0.16.0.json`; packaging evidence is
`results/packaging_verification_v0.16.0.json`.  Tests do not need
`data/raw` or Docker.

One-command minimal demo (no Docker/GPU/raw/tokenizer):

```powershell
python scripts/run_demo.py
```

Expected: 13-request fixture simulation (`hit_tokens=128`), 3 conversations /
11 turns from the message sample, and the local 12-combination grid with
mean 0.012319pp, worst 0.081126pp, pass and excellent true.

## 2. Fetch data and prepare the message sample

Raw AgentX/Weka files are not committed.  Fetch the public six-trace sample
(Apache-2.0, `semianalysisai/cc-traces-weka-062126-256k`):

```powershell
python scripts/fetch_agentx_sample.py
```

Expected local raw sample: `data/raw/agentx_weka_sample.jsonl`, 6 traces,
658 requests, SHA-256
`a25026dcb30fb81a374546de11e6094a101ce9d8e9cb89ff627cc55e1a85f7de`.
For the full 393-trace corpus:

```powershell
python scripts/download_agentx_full.py
```

The full file is not needed for the tests or the committed message sample.

Provide a local `Qwen2.5-0.5B-Instruct` snapshot under
`data/cache/models/Qwen2.5-0.5B-Instruct` (from ModelScope/HuggingFace).  Then
regenerate the committed message sample:

```powershell
python -m agentic_kvsim.cli export-agentic-trace `
  --input data/raw/agentx_weka_sample.jsonl `
  --tokenizer data/cache/models/Qwen2.5-0.5B-Instruct `
  --output data/samples/agentx_agentic_trace_sample.json `
  --session-prefix 002001296e8a8c38ad9d7cc436d691afc602::fa:000 `
  --session-prefix 03e110ac6921c2fe9ac7772a9654314a2beb::fa:001 `
  --session-prefix 0196085d85d2075a50b74cd8795ffbdcea9a::fa:003
```

The expected sample has 3 conversations, 11 turns, 492,067 bytes, SHA-256
`f3161fc86050f37534d55375df9ec63680c0678ae9d7498087182bc7d15874e1`.
Conversation order follows input-record order rather than the order of the
`--session-prefix` arguments; content and metadata are deterministic.  See
`data/samples/README.md` for provenance.

Verify that the actual SGLang v1.0.0 loader accepts the sample:

```powershell
docker run --rm --entrypoint python3 `
  -v <REPO_ROOT>:/workspace -w /workspace `
  lmsysorg/sglang:v1.0.0-cu130-runtime `
  /workspace/scripts/validate_official_agentic_trace.py `
  --sample data/samples/agentx_agentic_trace_sample.json `
  --output results/agentic_trace_sample_official_load.json
```

Expected: 3 rows, 11 turns, official default `output_len=220`; our additive
fields are ignored rather than rejected.  Evidence:
`results/agentic_trace_sample_official_load.json`.

The full public-six-trace derived release is committed at
`data/release/agentx_weka_6trace_agentic_trace_qwen.json` (74 conversations /
658 turns; SHA-256 in its README).  Validate it with the same command:

```powershell
docker run --rm --entrypoint python3 `
  -v <REPO_ROOT>:/workspace -w /workspace `
  lmsysorg/sglang:v1.0.0-cu130-runtime `
  /workspace/scripts/validate_official_agentic_trace.py `
  --sample data/release/agentx_weka_6trace_agentic_trace_qwen.json `
  --output results/agentic_trace_full_release_official_load.json
```

Expected: 74 rows, 658 turns, default `output_len=220`.  Evidence:
`results/agentic_trace_full_release_official_load.json`.

## 3. Reproduce the 142-request token-ID workload

```powershell
python -m agentic_kvsim.cli export-autobench `
  --trace data/raw/agentx_weka_sample.jsonl `
  --output results/runs/agentx_hisim_40960_policy_grid.jsonl `
  --manifest-out results/runs/agentx_hisim_40960_policy_grid.manifest.json `
  --max-prompt-tokens 40960 --output-len 1 --gap-ms 100
```

Expected: 142 requests, 3,550,016 input tokens, 6,405 unique blocks, max prompt
40,896, 22,406,420 bytes, SHA-256
`b6968091367e4b042cc34582967c70fa93d37b7aff06c08aecebd7ac25ce9856`.
The `--gap-ms 100` and `--output-len 1` flags are needed to match the recorded
workload; this was verified byte-for-byte.

## 4. Official CPU HiSim four-policy grid

Docker is required.  Build the derived official Simulator image:

```powershell
docker pull lmsysorg/sglang:v1.0.0-xeon
python -m agentic_kvsim.cli build-hisim-image
```

Run the four-policy sweep (the stored results used `--gap-ms 100`,
`--output-len 1`, page size 64, max running 1):

```powershell
python -m agentic_kvsim.cli sweep-hisim `
  --trace data/raw/agentx_weka_sample.jsonl `
  --max-prompt-tokens 40960 `
  --workload-name agentx_hisim_40960_policy_grid.jsonl `
  --gap-ms 100 --output-len 1 `
  --policies lru slru priority tlru `
  --capacities-tokens 65536 131072 183360 `
  --policy-configs-file experiments/configs/hisim_policy_configs.json `
  --output results/hisim_agentx_40960_policy_grid_reproduced.json
```

Expected hit rates are in `results/hisim_agentx_40960_policy_grid.json` and
`results/hisim_agentx_40960_policy_grid_131072_183360.json`; reproduce the same
token workload and policy configs.  The official backend records the exact
server config and metrics in each result.  See
`docs/12-hisim-backend.md` for flags and failure modes.

## 5. Local real GPU server grid (local calibration only)

The following requires a CUDA GPU and the local test model.  Run one policy per
server launch; the result naming used by the recorded grid is
`results/real_server_agentx_40960_<policy>_cap<capacity>.json`.

Example for LRU at capacity 65,536:

```powershell
docker run -d --name agentic-kvsim-grid --gpus all --shm-size 4g `
  -p 30000:30000 -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 `
  -v <LOCAL_MODEL_DIR>:/model `
  lmsysorg/sglang:v1.0.0-cu130-runtime `
  python3 -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 30000 `
  --context-length 40960 --max-total-tokens 65536 --page-size 64 `
  --max-running-requests 1 --mem-fraction-static 0.45 `
  --disable-prefill-cuda-graph --disable-decode-cuda-graph `
  --disable-overlap-schedule --enable-cache-report `
  --radix-eviction-policy lru

# Wait until http://127.0.0.1:30000/health returns 200, then:
$env:PYTHONPATH = 'src'
python -m agentic_kvsim.cli replay-autobench `
  --input results/runs/agentx_hisim_40960_policy_grid.jsonl `
  --base-url http://127.0.0.1:30000 `
  --max-tokens 1 --temperature 0 --timeout 900 `
  --output results/real_server_agentx_40960_lru_cap65536.json

docker rm -f agentic-kvsim-grid
```

Repeat with:

- capacities: 65,536 / 131,072 / 183,360 tokens;
- policies: `lru`, `slru`, `tlru`, `priority`;
- for `tlru`, add
  `--radix-eviction-policy-config '{"threshold":4096,"next_prompt_estimate":512}'`
  to the server command;
- read `results/real_server_agentx_40960_<policy>_cap<capacity>.json` and check
  `summary.cache_hit_rate`.

On Windows/PowerShell, passing the JSON policy config through a direct
PowerShell argument can strip its double quotes; use a Python subprocess
argument list or verify the server receives valid JSON.  The recorded runs used
a Python wrapper for this reason.  The local model's separate policy configs
are listed in `results/real_server_agentx_40960_grid_manifest.json`.

### Recorded-assistant replay smoke

A synthetic two-turn fixture with local-Qwen recorded replies is committed at
`data/fixtures/message_recorded_smoke.json` (generated by
`scripts/record_message_assistants.py`).  To generate recorded replies for a
message trace against a pinned server:

```powershell
python scripts/record_message_assistants.py `
  --input <message-trace.json> --output <recorded-trace.json> `
  --result-out <recording-result.json> `
  --base-url http://127.0.0.1:30000 `
  --assistant-model-label <official-or-local-model> `
  --server-label "SGLang <version/build>"
```

Against a fresh local Qwen server, replay the committed fixture with the
recorded history mode:

```powershell
$env:PYTHONPATH = 'src'
python -m agentic_kvsim.cli replay `
  --trace data/fixtures/message_recorded_smoke.json `
  --base-url http://127.0.0.1:30000 `
  --endpoint /v1/chat/completions --max-tokens 8 --temperature 0 `
  --max-concurrency 1 --recorded-assistant --recorded-output-len `
  --output results/real_server_recorded_assistant_replay.json
```

Expected: 2/2 successful, both turns `recorded_assistant_used=true`, prompt
tokens 93/167, cached tokens 0/64, matching the generation pass in
`results/real_server_recorded_assistant_generation.json`.  This is a
synthetic/local-Qwen mechanism test, not AgentX or official hidden-model data.

### Message-format offline simulation smoke

The message-path prototype needs a local chat tokenizer and recorded assistant
replies on every non-final turn:

```powershell
python -m agentic_kvsim.cli simulate-messages `
  --trace data/fixtures/message_recorded_smoke.json `
  --tokenizer data/cache/models/Qwen2.5-0.5B-Instruct `
  --policy lru --capacity-tokens 65536 --page-size 64 `
  --details --output results/message_simulator_recorded_smoke.json

python -m agentic_kvsim.cli compare-requests `
  --real results/real_server_recorded_assistant_replay.json `
  --sim results/message_simulator_recorded_smoke.json `
  --output results/message_simulator_replay_comparison.json
```

Expected: prompt tokens 93/167, cached 0/64, and a comparison with aligned=2,
zero prompt/cached mismatches, and no first divergence.  Page matching is
full-page only; the current implementation is the package's reference cache,
not an upstream HiSim message extension.

## 6. Recompute the error grid

```powershell
python -m agentic_kvsim.cli error-grid `
  --input results/agentx_40960_error_grid_input.csv `
  --output-csv submissions/error-grid.csv `
  --output-json submissions/error-grid-summary.json `
  --require-policies lru slru tlru priority `
  --require-capacities-tokens 65536 131072 183360 `
  --require-complete
```

Expected: 12 combinations, mean absolute error 0.012319pp, worst 0.081126pp,
`pass=True`, `excellent=True`.  The input CSV is built from the official CPU
grid JSONs and the 12 local real-server JSONs; the manifest records all paths
and commands.

## 7. Scope and limitations

- Step 4 is official SGLang v1.0.0 CPU Simulator behavior; step 5 is a local
  real GPU server with a local model/context override, not an official
  hidden-model result.
- The grid uses output length 1; output-token KV with recorded assistant
  histories is not modeled.
- The message bridge and trace sample are compatibility/replay artifacts; the
  stock v1.0.0 Simulator serving adapter remains token-ID oriented.
- Full official acceptance requires the fixed model/tokenizer, SGLang commit,
  hidden trace protocol, capacity grid, and real-server hit-rate definition.
  See `notes/mentor-questions.md`.
