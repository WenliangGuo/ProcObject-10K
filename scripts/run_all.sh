#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Serve and run benchmark inference for all open-source models, one by one.
#
# For each model, the script:
#   1. Starts a vLLM server in the background
#   2. Waits for the server to be ready
#   3. Runs inference
#   4. Kills the server
#   5. Moves on to the next model
#
# Usage:
#   bash run_all.sh [gpu_ids] [data_file] [num_frames] [port] [max_model_len]
#
# Examples:
#   bash run_all.sh                           # Use all 8 GPUs, defaults
#   bash run_all.sh 0,1,2,3                   # Use 4 GPUs
#   bash run_all.sh 0,1,2,3 data.json 64 8000 32768
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "$SCRIPT_DIR")"
GPU_IDS=${1:-0,1,2,3,4,5,6,7}
DATA_FILE=${2:-"$BENCH_DIR/data/testing.json"}
NUM_FRAMES=${3:-64}
PORT=${4:-8000}
MAX_MODEL_LEN=${5:-32768}
VLLM_API_BASE="http://localhost:${PORT}/v1"
OUTPUT_DIR="$BENCH_DIR/pred_results"

# Count GPUs
IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
NUM_GPUS=${#GPU_ARRAY[@]}

cd "$BENCH_DIR"

OPEN_SOURCE_MODELS=(
    "internvl3_5:OpenGVLab/InternVL3_5-4B"
    "internvl3_5:OpenGVLab/InternVL3_5-8B"
    "internvl3_5:OpenGVLab/InternVL3_5-38B"
    "llava_ov:lmms-lab/llava-onevision-qwen2-0.5b-ov-hf"
    "llava_ov:lmms-lab/llava-onevision-qwen2-7b-ov-hf"
)

echo "============================================"
echo "Benchmark Configuration"
echo "  Data file:      $DATA_FILE"
echo "  Num frames:     $NUM_FRAMES"
echo "  GPUs:           $GPU_IDS ($NUM_GPUS)"
echo "  Port:           $PORT"
echo "  Max model len:  $MAX_MODEL_LEN"
echo "  Output dir:     $OUTPUT_DIR"
echo "  Models to run:  ${#OPEN_SOURCE_MODELS[@]}"
echo "============================================"

# ── Helper: start vLLM server and wait until ready ──────────────────────────

start_server() {
    local model_name=$1
    echo "Starting vLLM server for $model_name ..."
    setsid env CUDA_VISIBLE_DEVICES=$GPU_IDS python -m vllm.entrypoints.openai.api_server \
        --model "$model_name" \
        --port "$PORT" \
        --tensor-parallel-size "$NUM_GPUS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --trust-remote-code \
        --dtype auto \
        --limit-mm-per-prompt '{"image": 64}' \
        --gpu-memory-utilization 0.5 &
    VLLM_PID=$!
    echo "vLLM server PID: $VLLM_PID"

    # Wait for the server to become ready (up to 10 minutes)
    echo "Waiting for server to be ready ..."
    local max_wait=600
    local elapsed=0
    while [ $elapsed -lt $max_wait ]; do
        if curl -s "http://localhost:${PORT}/health" > /dev/null 2>&1; then
            echo "Server is ready! (took ${elapsed}s)"
            return 0
        fi
        # Check if the server process died
        if ! kill -0 $VLLM_PID 2>/dev/null; then
            echo "ERROR: vLLM server process died."
            return 1
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    echo "ERROR: Server did not become ready within ${max_wait}s."
    kill $VLLM_PID 2>/dev/null || true
    return 1
}

stop_server() {
    if [ -n "$VLLM_PID" ] && kill -0 $VLLM_PID 2>/dev/null; then
        echo "Stopping vLLM server (PID: $VLLM_PID) ..."
        # Kill the entire process group to clean up all child processes
        kill -- -$VLLM_PID 2>/dev/null || kill $VLLM_PID 2>/dev/null || true
        sleep 3
        # Force kill if still alive
        if kill -0 $VLLM_PID 2>/dev/null; then
            echo "Force killing server ..."
            kill -9 -- -$VLLM_PID 2>/dev/null || kill -9 $VLLM_PID 2>/dev/null || true
        fi
        wait $VLLM_PID 2>/dev/null || true
        echo "Server stopped."
    fi
    # Clear GPU memory
    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    # Give GPU memory time to fully release
    sleep 15
}

# Ensure server is killed on script exit
trap 'stop_server' EXIT

# ── Main loop: serve + infer for each model ─────────────────────────────────

TOTAL=${#OPEN_SOURCE_MODELS[@]}
for i in "${!OPEN_SOURCE_MODELS[@]}"; do
    entry="${OPEN_SOURCE_MODELS[$i]}"
    model_type="${entry%%:*}"
    model_name="${entry#*:}"

    echo ""
    echo "============================================"
    echo "[$((i+1))/$TOTAL] $model_name ($model_type)"
    echo "============================================"

    # Start server
    if ! start_server "$model_name"; then
        echo "Skipping $model_name due to server failure."
        stop_server
        continue
    fi

    # Run inference (don't exit on failure — continue to next model)
    echo "Running inference ..."
    if python run_inference.py \
        --model_type "$model_type" \
        --model_name "$model_name" \
        --data_file "$DATA_FILE" \
        --output_dir "$OUTPUT_DIR" \
        --num_frames "$NUM_FRAMES" \
        --api_base "$VLLM_API_BASE"; then
        echo "Inference complete for $model_name."
    else
        echo "WARNING: Inference failed for $model_name, continuing to next model."
    fi

    # Stop server before next model
    stop_server
done

echo ""
echo "============================================"
echo "All models finished!"
echo "============================================"
