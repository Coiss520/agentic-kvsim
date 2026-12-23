# Results

All aggregate result files are checked in only when they are small, generated
by a tracked command, and explicitly labeled smoke/uncalibrated or final.

| File | What it is | Status |
| --- | --- | --- |
| `smoke_synthetic_capacity_sweep.json` | Synthetic fixture, block mode, 4 policies × 5 capacities | ablation/pipeline check |
| `smoke_synthetic_radix_capacity_sweep.json` | Synthetic fixture, radix mode, 4 policies × 5 capacities | pipeline check |
| `agentx_weka_sample_capacity_sweep.json` | 6 public AgentX traces, block mode, 4×5 grid | ablation; not server-aligned |
| `agentx_weka_sample_radix_capacity_sweep.json` | 6 public AgentX traces, radix mode, 4×5 grid | v0.2 smoke; not server-aligned |
| `agentx_weka_sample_infinite_lru.json` | 6 traces, block mode, 1M-block LRU baseline | ablation; prefix-cache baseline |
| `agentx_weka_sample_radix_infinite_lru.json` | 6 traces, radix mode, 1M-block LRU baseline | v0.2 smoke; 0.945870 |
| `agentx_weka_sample_any_block_baseline.json` | Diagnostic: any historic block reuse after correct namespacing | 0.945870 on this sample |
| `agentx_weka_sample_split_manifest.json` | 6-trace, seed=2027 trace-level split manifest | 4 train / 2 holdout |
| `agentx_weka_full_split_manifest.json` | Full 393-trace, seed=2027 split manifest | 314 train / 79 holdout |
| `agentx_weka_full_radix_capacity_sweep.json` | Full 393 traces, radix mode, **global** cache, LRU/SLRU/priority × 5 capacities | v0.5 ablation; older files predate the `cache_scope` field |
| `agentx_weka_full_radix_per_model_capacity_sweep.json` | Full 393 traces, radix mode, **per_model** cache, LRU/SLRU/priority × 5 capacities | historical node-mode grid; not server-aligned |
| `agentx_weka_full_radix_per_model_page_lru_capacity_sweep.json` | Full 393 traces, v0.9 page-granularity default, per_model LRU × 5 capacities | 0.6998→0.9567; not server-aligned |
| `official_hisim_v1.0.0_smoke_metrics.json` | SGLang official simulator v1.0.0-xeon, 3-request Autobench smoke | CPU baseline; `prefix_cache_reused_ratio=0.25` |
| `official_hisim_v1.0.0_smoke_requests.jsonl` | Per-request cache fields for the same official smoke | request 2 hit 3 tokens; page_size=1 |
| `agentx_autobench_8192_manifest.json` | 16-request <=8192-token AgentX pilot manifest | 346 unique blocks; 67,840 input tokens |
| `hisim_agentx_8192_lru_alignment.json` | Custom vs HiSim LRU at default capacity, page_size 1/64 | exact match 0.673584906; 0.0000pp |
| `hisim_agentx_8192_lru_cap8192_alignment.json` | Custom vs HiSim LRU at 8192-token capacity | exact match; 0.0000pp |
| `hisim_agentx_8192_p64_metrics.json` | HiSim page_size=64 default-capacity metrics | official evidence |
| `hisim_agentx_8192_p1_metrics.json` | HiSim page_size=1 default-capacity metrics | official evidence |
| `hisim_agentx_8192_p64_cap8192_metrics.json` | HiSim page_size=64 8192-token-capacity metrics | official evidence |
| `agentx_autobench_40960_manifest.json` | 142-request <=40960-token AgentX pilot manifest | 3,550,016 input tokens; 6405 unique blocks |
| `hisim_agentx_40960_lru_cap65536_metrics.json` | Official HiSim v1.0.0 LRU, 142 requests, 65536-token capacity | `prefix_cache_reused_ratio=0.865240044` |
| `hisim_agentx_40960_slru_cap65536_metrics.json` | Official HiSim SLRU default, same workload | 0.866339757 |
| `hisim_agentx_40960_slru_th1_cap65536_metrics.json` | Official HiSim SLRU protected_threshold=1 | equals LRU |
| `hisim_agentx_40960_slru_nochunk_cap65536_metrics.json` | Official HiSim SLRU with chunked prefill disabled | 0.870522274 |
| `hisim_agentx_40960_policy_probe.json` | Historical node-mode custom vs official policy probe | LRU 0.17pp; SLRU mismatch 79pp |
| `hisim_agentx_40960_custom_page_policy_grid.json` | v0.9 custom page-granularity policy grid (same 142-request workload) | LRU/TLRU/priority close; SLRU still far off |
| `hisim_backend_probe.json` | New v0.8 official backend end-to-end validation | 16-request LRU; `0.6735849057`, matches prior official result |
| `hisim_agentx_40960_page1_lru_65536.json` | Official HiSim page_size=1 LRU check on the 142-request workload | 0.865240044, equal to page_size=64 |
| `packaging_verification_v0.10.0.json` | Wheel build/clean-venv install and bundled-asset evidence | wheel contains both hisim_assets; installed CLI dry-runs succeeded |
| `packaging_verification_v0.12.0.json` | v0.12.0 wheel build, clean-venv install, new bridge/CLI checks | wheel contains agentic_bridge/token_replay/hisim_assets; installed CLI help and HiSim dry-run succeeded; installed bridge smoke passed |
| `clean_checkout_test_v0.12.0.json` | Local git clone of commit `98bd7ff` without `data/raw` | 53 tests passed from the clean checkout; verifies CI-like reproducibility without the large raw corpus |
| `sessionization_probe.json` | v0.13 flat-agent hash-prefix chain detection on the 6-trace sample and flat fixture | 30 explicit session groups became 74 sessions; 658 request order preserved; CLI bridge fixture smoke 6 conversations; 56 tests |
| `packaging_verification_v0.13.0.json` | v0.13.0 wheel, clean-venv install, sessionization module and CLI checks | wheel includes sessionize/agentic_bridge/token_replay/hisim_assets; installed sessionization smoke and Hisim dry-run passed |
| `clean_checkout_test_v0.13.0.json` | Local git clone of v0.13.0 commit `d865a2d` without `data/raw` | 56 tests passed from the clean checkout; verifies new fixture/module are committed |
| `pinning_probe.json` | v0.14 recorded-schedule active-request pinning probe | micro trace changes hit 64→128 tokens; real sample at 2048 blocks raises with all leaves pinned, at 8192 blocks matches serialized hit rate; 60 tests |
| `packaging_verification_v0.14.0.json` | v0.14.0 wheel, clean-venv install, schedule/pinning CLI checks | installed pinning smoke 64→128 hit tokens; simulate/sweep --schedule and Hisim dry-run passed |
| `clean_checkout_test_v0.14.0.json` | Local git clone of v0.14.0 commit `97841ff` without `data/raw` | 60 tests passed from the clean checkout; verifies new pinning tests/code are committed |
| `hisim_v1.0.0_agentic_trace_support.json` | Source inspection of SGLang v1.0.0 agentic-trace and simulator-serving adapters | v1.0.0 simulator requires `--backend sglang`/Autobench token-ID path; agentic-trace requires chat backend; direct chat simulation needs an adapter extension |
| `agentx_message_sample_manifest.json` | Manifest for the committed derived AgentX message sample | 3 selected sessions, 11 turns, 492KB, Qwen2.5 tokenizer, message-only format; 61 tests |
| `agentic_trace_sample_official_load.json` | Actual SGLang v1.0.0 `AgenticTraceDataset` loaded the committed message sample | 3 rows / 11 turns; fixed default output length 220; add-on fields ignored |
| `agentic_trace_full_release_official_load.json` | Official loader validation of the full six-trace derived release | 74 rows / 658 turns; default output length 220; release at `data/release/` |
| `recorded_assistant_smoke_comparison.json` | Generation vs fresh-server recorded-assistant replay on a synthetic two-turn local-Qwen fixture | 2/2 successful; recorded history used both turns; prompts 93/167 and cached 0/64 match generation |
| `chat_prompt_tokenization_probe.json` | HF Qwen chat-template reconstruction of prompts from the recorded fixture | Turn prompts 93/167 match server-observed prompt tokens; bridge planned lengths were 64/128 |
| `message_simulator_recorded_smoke.json` | Message-format page-cache simulation of the recorded local-Qwen fixture | 2 requests; prompts 93/167, cached 0/64, hit rate 0.246153846; assistant template pages inserted |
| `message_simulator_replay_comparison.json` | `compare-requests` alignment of the message simulator vs real-server recorded-assistant replay | aligned 2; prompt mismatches 0; cached mismatches 0; first divergence none |
| `upstream_pr38423_multiturn_simulator_probe.json` | Public GitHub inspection of SGLang PR #38423 | Open/unmerged as of 2026-12-21; adds offline multi-turn chat simulation/session radix cache; target version needs mentor confirmation |
| `packaging_verification_v0.15.0.json` | v0.15.0 wheel, clean-venv install, bridge `--session-prefix` and sample checks | installed sample load 3 conversations/11 turns; schedule/HiSim dry-run passed |
| `clean_checkout_test_v0.15.0.json` | Local git clone of v0.15.0 commit `e24da22` without `data/raw` | 61 tests passed from the clean checkout; verifies derived sample and session-filter code are committed |
| `packaging_verification_v0.16.0.json` | v0.16.0 wheel, error-grid CLI/install checks | installed error-grid smoke returned pass=True/excellent=True; sample and Hisim dry-run passed |
| `clean_checkout_test_v0.16.0.json` | Local git clone of v0.16.0 commit `8edd29a` without `data/raw` | 65 tests passed from the clean checkout; verifies error-grid module/tests are committed |
| `clean_checkout_test_v0.16.0_full_release.json` | Local clone of commit `a4e5932` including the 41MB derived trace release, without raw/registration data | 65 tests passed; public-release audit and demo passed; release present with expected hash |
| `clean_checkout_test_v0.16.0_final.json` | Final clone of commit `847efe7` including release, recorded-assistant fixture, defense deck/PDF, recorder script | 65 tests, audit, demo, recorder CLI help passed; no raw/registration/runs |
| `real_server_agentx_40960_grid_manifest.json` | Local 4-policy × 3-capacity real-server grid setup and per-row results | 142-request AgentX-derived workload; mean abs error 0.012319pp, max 0.081126pp; local calibration, not official hidden model |
| `agentx_40960_error_grid_input.csv` | Input rows for the local 4×3 error-grid calculation | 12 combinations; official HiSim rates vs local real-server rates; yields `submissions/error-grid.csv`/summary |
| `real_server_agentx_8192_lru.json` | Real SGLang v1.0.0 GPU server (Qwen2.5-0.5B, page64, 65,536-token capacity), 16-request Autobench token workload | 16/16 success; 45,696/67,840 = 0.6735849056603773; matches CPU HiSim |
| `real_server_agentx_8192_lru_p1.json` | Same real-server token workload at page_size=1 | 0.6735849056603773 |
| `real_server_agentx_8192_lru_p64_cap8192.json` | Same real-server token workload at page64, 8,192-token capacity | 0.6735849056603773; eviction forced (working set 22,144 tokens) |
| `real_server_chat_replay.json` | Real server closed-loop chat replay of `extended_agentic_trace.json`, page_size=64 | 3/3 success; cached 0/131 (short prompts below one page) |
| `real_server_chat_replay_p1.json` | Same chat replay at page_size=1 | 3/3 success; cached 65/131 = 0.496183 |
| `real_server_message_bridge_smoke.json` | Real server replay of a message-only trace made by `export-agentic-trace` from one synthetic Weka record | 2/2 success; requested max tokens 4/6 from record; actual prompts 93/167 vs planned 64/128; second turn cached 64 tokens (64/260 total) |
| `hisim_agentx_40960_policy_grid.json` | Official HiSim v1.0.0 four-policy probe, 142 requests, 65,536-token cache | LRU/SLRU/priority/TLRU rows; backend-generated |
| `hisim_agentx_40960_policy_grid_131072_183360.json` | Same official grid at 131,072 and 183,360 tokens | 8 more rows; backend-generated |

Reproduce:

```powershell
python scripts/download_agentx_full.py
python -m agentic_kvsim.cli split --input data/raw/agentx_weka_full.jsonl --output-dir results/runs/agentx_full_split --holdout-fraction 0.2 --seed 2027
python experiments/run_capacity_sweep.py --config experiments/configs/smoke_synthetic.json
python experiments/run_capacity_sweep.py --config experiments/configs/smoke_synthetic_radix.json
python experiments/run_capacity_sweep.py --config experiments/configs/agentx_sample.json
python experiments/run_capacity_sweep.py --config experiments/configs/agentx_sample_radix.json
python experiments/run_capacity_sweep.py --config experiments/configs/agentx_full_radix.json
python experiments/run_capacity_sweep.py --config experiments/configs/agentx_full_radix_per_model.json
python -m agentic_kvsim.cli simulate --trace data/raw/agentx_weka_sample.jsonl --policy lru --capacity-blocks 1000000 --mode block --output results/agentx_weka_sample_infinite_lru.json
python -m agentic_kvsim.cli simulate --trace data/raw/agentx_weka_sample.jsonl --policy lru --capacity-blocks 1000000 --mode radix --output results/agentx_weka_sample_radix_infinite_lru.json
python experiments/any_block_baseline.py --trace data/raw/agentx_weka_sample.jsonl --output results/agentx_weka_sample_any_block_baseline.json
python -m agentic_kvsim.cli split --input data/raw/agentx_weka_sample.jsonl --output-dir results/runs/agentx_sample_split --holdout-fraction 0.3333333333333333 --seed 2027
python -m agentic_kvsim.cli export-autobench --trace data/raw/agentx_weka_sample.jsonl --output results/runs/agentx_autobench_8192.jsonl --manifest-out results/runs/agentx_autobench_8192_manifest.json --simulation-trace-out results/runs/agentx_autobench_8192_flat.json --max-prompt-tokens 8192 --output-len 1 --gap-ms 100
python experiments/compare_hisim.py --flat-trace results/runs/agentx_autobench_8192_flat.json --official p64=results/hisim_agentx_8192_p64_metrics.json --official p1=results/hisim_agentx_8192_p1_metrics.json --capacity-blocks 2865 --output results/hisim_agentx_8192_lru_alignment.json
python -m agentic_kvsim.cli simulate-hisim --trace data/raw/agentx_weka_sample.jsonl --max-prompt-tokens 8192 --max-requests 16 --policy lru --capacity-tokens 65536 --page-size 64 --output results/hisim_backend_probe.json
```

The CLI command requires the package to be installed (`pip install -e .`) or
`PYTHONPATH=src`.

Do not cite these as official acceptance results. The custom simulator has not
yet been compared with the official fixed model/tokenizer or hidden AgentX
trace corpus; the 2026-12-18 real SGLang v1.0.0 runs are a local
micro-validation of LRU cache accounting, page handling, and the live chat
replayer (see
[docs/13-real-server-calibration.md](../docs/13-real-server-calibration.md)).
The v0.8 `simulate-hisim` backend now reproduces the official CPU cache engine
end to end, but SLRU/TLRU semantics remain sensitive to the pinned SGLang
version.

Historical custom result files created before v0.9 used whole-node radix
eviction; v0.9 changed the default to page-granular eviction.  Files without
an `eviction_granularity` field are from the older behavior and should not be
compared directly with current defaults.
