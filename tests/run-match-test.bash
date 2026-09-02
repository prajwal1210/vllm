#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-task=1
#SBATCH -t 00:20:00
#SBATCH -q debug
#SBATCH -C gpu&hbm40g
#SBATCH -o tests/job-logs/match-test-%j.out
#SBATCH -A m2404_g

# Correctness gate for engine-cache tool injection.
#
# Serves with method=tool_speculator, which turns on BOTH optimisations:
# the scheduler-side ToolSpeculatorConfig (cached tool-output injection) and
# a SpeculativeConfig(method=tool_proposer) for the worker-side proposer.
#
# Usage: sbatch tests/run-match-test.bash [rollback|append]

MODE="${1:-rollback}"

# $SCRATCH is not always present in the batch environment; without this
# HF_HOME collapses to /hf_cache and the model download fails (Errno 13).
SCRATCH="${SCRATCH:-/pscratch/sd/p/prajwal}"
MODEL="openai/gpt-oss-20b"
source /pscratch/sd/p/prajwal/venvs/spec-vllm/bin/activate

export HF_HOME="$SCRATCH/hf_cache"
export TIKTOKEN_ENCODINGS_BASE="$SCRATCH/.cache/encodings"
export TORCH_EXTENSIONS_DIR="/tmp/torch_extensions"
export VLLM_CACHE_ROOT="/pscratch/sd/p/prajwal/.cache/vllm/cache-${SLURM_JOB_ID}"
mkdir -p $VLLM_CACHE_ROOT

module load cudatoolkit/12.9

PORT=8000

echo "=== Starting vLLM with tool speculation (injection_mode=${MODE}) ==="
vllm serve $MODEL \
    --enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser openai \
    --speculative-config "{\"method\": \"tool_speculator\", \"tool_call_parser\": \"openai\", \"tool_stop_token_id\": 200012, \"injection_mode\": \"${MODE}\"}" \
    --host 0.0.0.0 \
    --port $PORT &
VLLM_PID=$!

# Wait for server
READY=0
for i in $(seq 1 40); do
    if curl -f -s "http://0.0.0.0:${PORT}/v1/models" > /dev/null; then
        echo "vLLM ready"
        READY=1
        break
    fi
    echo "Waiting... (attempt $i/40)"
    sleep 10
done

RC=1
if [ "$READY" -eq 1 ]; then
    echo ""
    echo "=== Running correctness gate ==="
    python tests/test_tool_cache_match.py \
        --api-base-url "http://0.0.0.0:${PORT}/v1" \
        --model $MODEL
    RC=$?
else
    echo "ERROR: vLLM did not become ready; gate not run."
fi

echo ""
if [ "$RC" -eq 0 ]; then
    echo "=== GATE PASSED (mode=${MODE}) ==="
else
    echo "=== GATE FAILED (mode=${MODE}, rc=${RC}) ==="
fi

kill $VLLM_PID 2>/dev/null
wait $VLLM_PID 2>/dev/null
exit $RC
