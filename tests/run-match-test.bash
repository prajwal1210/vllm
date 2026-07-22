#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-task=1
#SBATCH -t 00:20:00
#SBATCH -q debug
#SBATCH -C gpu&hbm80g
#SBATCH -o tests/job-logs/match-test-%j.out
#SBATCH -A m5083

MODEL="openai/gpt-oss-20b"
source /pscratch/sd/p/prajwal/venvs/spec-vllm/bin/activate

export HF_HOME="$SCRATCH/hf_cache"
export TIKTOKEN_ENCODINGS_BASE="$SCRATCH/.cache/encodings"
export TORCH_EXTENSIONS_DIR="/tmp/torch_extensions"
export VLLM_CACHE_ROOT="/pscratch/sd/p/prajwal/.cache/vllm/cache-${SLURM_JOB_ID}"
mkdir -p $VLLM_CACHE_ROOT

module load cudatoolkit/12.9

PORT=8000

echo "=== Starting vLLM with tool speculation ==="
vllm serve $MODEL \
    --enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser openai \
    --speculative-config '{"method": "tool_speculator", "tool_call_parser": "openai", "tool_stop_token_id": 200012}' \
    --host 0.0.0.0 \
    --port $PORT &
VLLM_PID=$!

# Wait for server
sleep 60
for i in $(seq 1 30); do
    if curl -f -s "http://0.0.0.0:${PORT}/v1/models" > /dev/null; then
        echo "vLLM ready"
        break
    fi
    echo "Waiting... (attempt $i/30)"
    sleep 10
done

echo ""
echo "=== Running match test ==="
python tests/test_tool_cache_match.py \
    --api-base-url "http://0.0.0.0:${PORT}/v1" \
    --model $MODEL

echo ""
echo "=== Done ==="
kill $VLLM_PID
wait $VLLM_PID 2>/dev/null
