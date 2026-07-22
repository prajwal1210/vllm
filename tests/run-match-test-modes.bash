#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-task=1
#SBATCH -t 00:30:00
#SBATCH -q debug
#SBATCH -C gpu&hbm80g
#SBATCH -o tests/job-logs/match-test-modes-%j.out
#SBATCH -A m5083

# Runs the tool-cache match test (baseline vs engine-cache injection) for
# BOTH injection modes so they can be compared in one log:
#   - rollback: discard decoded reasoning+tool call, re-prefill canonical suffix
#   - append:   keep decoded tokens, append cached tool output after EOM
#
# Uses the spec-vllm venv, whose editable vllm points at THIS repo
# (spec-vllm-v2), so the injection_mode change is exercised live.

MODEL="openai/gpt-oss-20b"
source /pscratch/sd/p/prajwal/venvs/spec-vllm/bin/activate

export HF_HOME="$SCRATCH/hf_cache"
export TIKTOKEN_ENCODINGS_BASE="$SCRATCH/.cache/encodings"
export TORCH_EXTENSIONS_DIR="/tmp/torch_extensions"
# Shared per-job cache root so the 2nd server start reuses the compile cache.
export VLLM_CACHE_ROOT="/pscratch/sd/p/prajwal/.cache/vllm/cache-${SLURM_JOB_ID}"
mkdir -p "$VLLM_CACHE_ROOT"

module load cudatoolkit/12.9

PORT=8000

for MODE in rollback append; do
  echo ""
  echo "############################################################"
  echo "### INJECTION MODE: ${MODE}"
  echo "############################################################"

  SPEC_CONFIG="{\"method\": \"tool_speculator\", \"tool_call_parser\": \"openai\", \"tool_stop_token_id\": 200012, \"injection_mode\": \"${MODE}\"}"
  echo "speculative-config: ${SPEC_CONFIG}"

  vllm serve "$MODEL" \
      --enable-chunked-prefill \
      --enable-auto-tool-choice \
      --tool-call-parser openai \
      --speculative-config "$SPEC_CONFIG" \
      --host 0.0.0.0 \
      --port $PORT &
  VLLM_PID=$!

  # Wait for server
  READY=0
  for i in $(seq 1 40); do
      if curl -f -s "http://0.0.0.0:${PORT}/v1/models" > /dev/null; then
          echo "vLLM ready (mode=${MODE})"
          READY=1
          break
      fi
      sleep 10
  done

  if [ "$READY" -eq 1 ]; then
      echo "=== Running match test (mode=${MODE}) ==="
      python tests/test_tool_cache_match.py \
          --api-base-url "http://0.0.0.0:${PORT}/v1" \
          --model "$MODEL"
  else
      echo "ERROR: vLLM did not become ready for mode=${MODE}; skipping."
  fi

  kill "$VLLM_PID" 2>/dev/null
  wait "$VLLM_PID" 2>/dev/null
  # Make sure the port is free before the next mode.
  sleep 10
done

echo ""
echo "=== All modes done ==="
