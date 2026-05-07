#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Evaluate benchmark predictions using Llama-3.2-3B-Instruct as judge.
#
# This script:
#   1. Starts a vLLM server with meta-llama/Llama-3.2-3B-Instruct
#   2. Waits for server to be ready
#   3. Runs LLM-as-Judge + BERTScore evaluation on all prediction files
#   4. Stops the server
#
# Usage:
#   bash scripts/llama_judge.sh [gpu_ids] [port] [pred_file]
#
# Examples:
#   # Evaluate all prediction files
#   bash scripts/llama_judge.sh 0 8001
#
#   # Evaluate a specific prediction file
#   bash scripts/llama_judge.sh 0 8001 pred_results/gpt-5.4-mini_predictions.json
# ─────────────────────────────────────────────────────────────────────────────

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "$SCRIPT_DIR")"

# ── Config ──
GPU_IDS="${1:-0}"
PORT="${2:-8001}"
PRED_ARG="${3:-}"
JUDGE_MODEL="meta-llama/Llama-3.2-3B-Instruct"
PRED_DIR="${BENCH_DIR}/pred_results"
OUTPUT_DIR="${BENCH_DIR}/eval_results/llama3.2-3b_as_judge"
API_BASE="http://localhost:${PORT}/v1"

# Count GPUs
IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "============================================"
echo "Evaluate with Llama-3.2-3B-Instruct Judge"
echo "  Judge model: $JUDGE_MODEL"
echo "  GPUs:        $GPU_IDS ($NUM_GPUS)"
echo "  Port:        $PORT"
if [ -n "$PRED_ARG" ]; then
    echo "  Pred file:   $PRED_ARG"
else
    echo "  Pred dir:    $PRED_DIR (all files)"
fi
echo "  Output:      $OUTPUT_DIR"
echo "============================================"

mkdir -p "$OUTPUT_DIR"

# ── Start judge vLLM server ──
echo ""
echo "[1/3] Starting Llama judge vLLM server on port $PORT..."

CUDA_VISIBLE_DEVICES=$GPU_IDS python -m vllm.entrypoints.openai.api_server \
    --model "$JUDGE_MODEL" \
    --port "$PORT" \
    --tensor-parallel-size "$NUM_GPUS" \
    --max-model-len 32768 \
    --trust-remote-code \
    --dtype auto \
    --gpu-memory-utilization 0.85 &
VLLM_PID=$!

echo "  vLLM PID: $VLLM_PID"

# Wait for server
MAX_WAIT=300
ELAPSED=0
until curl -s "http://localhost:${PORT}/health" > /dev/null 2>&1; do
    if [ $ELAPSED -ge $MAX_WAIT ]; then
        echo "ERROR: Judge server did not start within ${MAX_WAIT}s."
        kill $VLLM_PID 2>/dev/null
        exit 1
    fi
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    echo "  Waiting... (${ELAPSED}s)"
done
echo "[1/3] Llama judge server is ready."

# ── Run evaluation ──
echo ""
echo "[2/3] Running evaluation (LLM-as-Judge + BERTScore)..."
cd "$BENCH_DIR"

if [ -n "$PRED_ARG" ]; then
    python eval_results/run_evaluation.py \
        --pred_file "$PRED_ARG" \
        --eval_type all \
        --output_dir "$OUTPUT_DIR" \
        --judge_model "$JUDGE_MODEL" \
        --judge_api_base "$API_BASE"
else
    python eval_results/run_evaluation.py \
        --pred_dir "$PRED_DIR" \
        --eval_type all \
        --output_dir "$OUTPUT_DIR" \
        --judge_model "$JUDGE_MODEL" \
        --judge_api_base "$API_BASE"
fi

echo "[2/3] Evaluation complete."

# ── Stop server ──
echo ""
echo "[3/3] Stopping judge server (PID $VLLM_PID)..."
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
echo "[3/3] Server stopped."

echo ""
echo "============================================"
echo "Evaluation done! Results in: $OUTPUT_DIR/"
echo "============================================"
