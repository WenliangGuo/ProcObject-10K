#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Serve a VLM with vLLM for benchmark inference.
#
# Default: 8x RTX 6000 Ada (50GB each) with tensor parallelism.
#
# Usage:
#   bash serve_vllm.sh <model_name> [port] [gpu_ids] [max_model_len]
#
# Examples:
#   bash serve_vllm.sh Qwen/Qwen3-VL-8B-Instruct
#   bash serve_vllm.sh Qwen/Qwen3-VL-8B-Instruct 8000 0,1,2,3
#   bash serve_vllm.sh OpenGVLab/InternVL3_5-38B 8000 0,1,2,3,4,5,6,7 8192
#
# To serve the judge model on a separate port:
#   bash serve_vllm.sh Qwen/Qwen3-4B 8001 2
# ─────────────────────────────────────────────────────────────────────────────

MODEL_NAME=${1:?"Usage: serve_vllm.sh <model_name> [port] [gpu_ids] [max_model_len]"}
PORT=${2:-8000}
GPU_IDS=${3:-0,1,2,3,4,5,6,7}
MAX_MODEL_LEN=${4:-32768}

# Count GPUs
IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "============================================"
echo "Serving model: $MODEL_NAME"
echo "Port:          $PORT"
echo "GPUs:          $GPU_IDS ($NUM_GPUS)"
echo "Max model len: $MAX_MODEL_LEN"
echo "============================================"

CUDA_VISIBLE_DEVICES=$GPU_IDS python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_NAME" \
    --port "$PORT" \
    --tensor-parallel-size "$NUM_GPUS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --trust-remote-code \
    --dtype auto \
    --limit-mm-per-prompt '{"image": 64}' \
    --gpu-memory-utilization 0.85