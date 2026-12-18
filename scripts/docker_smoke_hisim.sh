#!/usr/bin/env bash
# Smoke-test the official SGLang Simulator (HiSim) inside lmsysorg/sglang:v1.0.0-xeon.
set -euo pipefail

source /opt/.venv/bin/activate
cd /sgl-workspace/sglang

OUT=/workspace/results/runs/hisim_smoke
mkdir -p "$OUT"

echo "=== env ==="
python --version
python -c "import sglang; print('sglang', getattr(sglang, '__version__', '?'))"

if ! python -c "import sglang_simulator" >/dev/null 2>&1; then
  echo "=== installing simulator ==="
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$(command -v python)" \
      -e "/sgl-workspace/sglang/tools/sglang-simulator[aisimulate]"
  else
    python -m pip install -e "/sgl-workspace/sglang/tools/sglang-simulator[aisimulate]"
  fi
fi

export SGLANG_USE_CPU_ENGINE=1
export CUDA_VISIBLE_DEVICES=""
export SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE
export SGLANG_SIMULATOR_OUTPUT_DIR="$OUT"
export SGLANG_ADMIN_API_KEY="agentic-kvsim-local-smoke"

MODEL="tools/sglang-simulator/test/assets/qwen3-8b"
TOKENIZER="tools/sglang-simulator/examples/assets/tokenizer"
PORT=30000

echo "=== starting server ==="
python -m sglang_simulator.simulation.sglang.launch_server \
  --model-path "$MODEL" \
  --tokenizer-path "$TOKENIZER" \
  --sim-config-path tools/sglang-simulator/examples/sim_configs/replay.json \
  --port "$PORT" > "$OUT/server.log" 2>&1 &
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
    echo "server exited during startup"
    break
  fi
  sleep 1
done
if [ "$READY" -ne 1 ]; then
  echo "=== server log ==="
  tail -n 100 "$OUT/server.log" || true
  exit 1
fi
echo "=== server ready ==="

python benchmark/simulator/bench_serving.py \
  --simulator-mode=offline \
  --backend=sglang \
  --base-url="http://127.0.0.1:$PORT" \
  --model="$MODEL" \
  --tokenizer="$TOKENIZER" \
  --dataset-name=autobench \
  --dataset-path=tools/sglang-simulator/examples/workloads/timestamp-trace-example.jsonl \
  --use-trace-timestamps \
  --num-prompts=3 \
  --profile

echo "=== output files ==="
ls -la "$OUT" || true
echo "HISIM_SMOKE_DONE"
