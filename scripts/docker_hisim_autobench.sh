#!/usr/bin/env bash
# Run an AgentX-derived token-ID Autobench workload against official HiSim.
set -euo pipefail

source /opt/.venv/bin/activate
cd /sgl-workspace/sglang

WORKLOAD_NAME="${1:?workload jsonl filename under results/runs}"
OUT_NAME="${2:?output directory name under results/runs}"
PAGE_SIZE="${3:-64}"
NUM_PROMPTS="${4:?number of requests}"
MAX_RUNNING_REQUESTS="${5:-1}"
MAX_TOTAL_TOKENS="${6:-}"
EVICTION_POLICY="${EVICTION_POLICY:-lru}"
POLICY_CONFIG_JSON="${7:-}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-180}"
EXTRA_SERVER_ARGS=("${@:8}")

if [ -n "$POLICY_CONFIG_JSON" ] && [ -f "$POLICY_CONFIG_JSON" ]; then
  POLICY_CONFIG_JSON="$(cat "$POLICY_CONFIG_JSON")"
fi

WORKLOAD="/workspace/results/runs/$WORKLOAD_NAME"
OUT="/workspace/results/runs/$OUT_NAME"
mkdir -p "$OUT"
rm -f "$OUT/metrics.json" "$OUT/request.jsonl" "$OUT/iteration.jsonl" "$OUT/server.log"

export SGLANG_USE_CPU_ENGINE=1
export CUDA_VISIBLE_DEVICES=""
export SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE
export SGLANG_SIMULATOR_OUTPUT_DIR="$OUT"
export SGLANG_ADMIN_API_KEY="agentic-kvsim-calibration"

MODEL="tools/sglang-simulator/test/assets/qwen3-8b"
TOKENIZER="tools/sglang-simulator/examples/assets/tokenizer"
PORT=30000

SERVER_ARGS=(
  --model-path "$MODEL"
  --tokenizer-path "$TOKENIZER"
  --sim-config-path tools/sglang-simulator/examples/sim_configs/replay.json
  --port "$PORT"
  --page-size "$PAGE_SIZE"
  --radix-eviction-policy "$EVICTION_POLICY"
)
if [ -n "$MAX_RUNNING_REQUESTS" ]; then
  SERVER_ARGS+=(--max-running-requests "$MAX_RUNNING_REQUESTS")
fi
if [ -n "$MAX_TOTAL_TOKENS" ]; then
  SERVER_ARGS+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
fi
if [ -n "$POLICY_CONFIG_JSON" ]; then
  SERVER_ARGS+=(--radix-eviction-policy-config "$POLICY_CONFIG_JSON")
fi
if [ "${#EXTRA_SERVER_ARGS[@]}" -gt 0 ]; then
  SERVER_ARGS+=("${EXTRA_SERVER_ARGS[@]}")
fi

python -m sglang_simulator.simulation.sglang.launch_server "${SERVER_ARGS[@]}" \
  > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    break
  fi
  sleep 1
done
if [ "$READY" -ne 1 ]; then
  echo "=== server failed to start ==="
  tail -n 120 "$OUT/server.log" || true
  exit 1
fi
echo "server ready page_size=$PAGE_SIZE policy=$EVICTION_POLICY policy_config=${POLICY_CONFIG_JSON:-default} max_running_requests=${MAX_RUNNING_REQUESTS:-default} max_total_tokens=${MAX_TOTAL_TOKENS:-default}"

set +e
timeout "$BENCH_TIMEOUT" python benchmark/simulator/bench_serving.py \
  --simulator-mode=offline \
  --backend=sglang \
  --base-url="http://127.0.0.1:$PORT" \
  --model="$MODEL" \
  --tokenizer="$TOKENIZER" \
  --dataset-name=autobench \
  --dataset-path="$WORKLOAD" \
  --use-trace-timestamps \
  --num-prompts="$NUM_PROMPTS" \
  2>&1 | tee "$OUT/benchmark.log"
BENCH_RC=${PIPESTATUS[0]}
set -e
echo "BENCH_RC=$BENCH_RC"
if [ "$BENCH_RC" -ne 0 ]; then
  echo "=== benchmark failed ==="
  tail -n 80 "$OUT/benchmark.log" || true
  exit "$BENCH_RC"
fi

echo "HISIM_AUTOBENCH_DONE"
