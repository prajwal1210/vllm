#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-task=1
#SBATCH -t 00:30:00
#SBATCH -q debug
#SBATCH -C gpu&hbm80g
#SBATCH -o tests/job-logs/capture-modes-%j.out
#SBATCH -A m5083

# 3-way capture: baseline / rollback-EC / append-EC on the same prompts.
# Launches one server per injection_mode (the mode is a serve-time setting),
# captures all outputs + lengths to JSON, then reports a direct comparison.

MODEL="openai/gpt-oss-20b"
source /pscratch/sd/p/prajwal/venvs/spec-vllm/bin/activate

export HF_HOME="$SCRATCH/hf_cache"
export TIKTOKEN_ENCODINGS_BASE="$SCRATCH/.cache/encodings"
export TORCH_EXTENSIONS_DIR="/tmp/torch_extensions"
export VLLM_CACHE_ROOT="/pscratch/sd/p/prajwal/.cache/vllm/cache-${SLURM_JOB_ID}"
mkdir -p "$VLLM_CACHE_ROOT"

module load cudatoolkit/12.9

PORT=8000
OUTDIR="tests/job-logs"
RB_JSON="${OUTDIR}/capture-${SLURM_JOB_ID}-rollback.json"
AP_JSON="${OUTDIR}/capture-${SLURM_JOB_ID}-append.json"

run_mode() {
  local MODE="$1"
  local OUT="$2"
  echo ""
  echo "############################################################"
  echo "### INJECTION MODE: ${MODE}"
  echo "############################################################"

  local SPEC_CONFIG="{\"method\": \"tool_speculator\", \"tool_call_parser\": \"openai\", \"tool_stop_token_id\": 200012, \"injection_mode\": \"${MODE}\"}"
  echo "speculative-config: ${SPEC_CONFIG}"

  vllm serve "$MODEL" \
      --enable-chunked-prefill \
      --enable-auto-tool-choice \
      --tool-call-parser openai \
      --speculative-config "$SPEC_CONFIG" \
      --host 0.0.0.0 \
      --port $PORT &
  local VLLM_PID=$!

  local READY=0
  for i in $(seq 1 40); do
      if curl -f -s "http://0.0.0.0:${PORT}/v1/models" > /dev/null; then
          echo "vLLM ready (mode=${MODE})"
          READY=1
          break
      fi
      sleep 10
  done

  if [ "$READY" -eq 1 ]; then
      python tests/capture_modes.py \
          --api-base-url "http://0.0.0.0:${PORT}/v1" \
          --model "$MODEL" \
          --mode "$MODE" \
          --out "$OUT"
  else
      echo "ERROR: vLLM did not become ready for mode=${MODE}; skipping."
  fi

  kill "$VLLM_PID" 2>/dev/null
  wait "$VLLM_PID" 2>/dev/null
  sleep 10
}

run_mode rollback "$RB_JSON"
run_mode append   "$AP_JSON"

echo ""
echo "############################################################"
echo "### 3-WAY COMPARISON"
echo "############################################################"
if [ -f "$RB_JSON" ] && [ -f "$AP_JSON" ]; then
  python tests/report_modes.py --rollback "$RB_JSON" --append "$AP_JSON"
else
  echo "ERROR: missing capture JSON(s); cannot run report."
  ls -la "$RB_JSON" "$AP_JSON" 2>/dev/null
fi

echo ""
echo "=== Done ==="
