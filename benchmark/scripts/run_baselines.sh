#!/bin/bash
# The open-source baselines of the paper (Table 1), one after another: each model
# is served by vLLM with tensor parallelism over GPU_IDS, run on the test split
# (64 frames), then stopped.
#
#   bash benchmark/scripts/run_baselines.sh [gpu_ids]      # default 0,1,2,3
#
# Then: bash benchmark/scripts/evaluate.sh benchmark/pred_results/*_predictions.json
set -uo pipefail
BENCH_DIR="$(cd "$(dirname "$0")/.." && pwd)"
GPU_IDS="${1:-0,1,2,3}"
IFS=',' read -ra G <<< "$GPU_IDS"
PORT="${PORT:-8000}"

MODELS=(   # type:model — vllm = video MLLM, text_llm = blind LLM (question only)
    vllm:OpenGVLab/InternVL3_5-4B
    vllm:OpenGVLab/InternVL3_5-8B
    vllm:OpenGVLab/InternVL3_5-38B
    vllm:Qwen/Qwen3-VL-4B-Instruct
    vllm:Qwen/Qwen3-VL-8B-Instruct
    vllm:Qwen/Qwen3-VL-30B-A3B-Instruct
    text_llm:Qwen/Qwen3-30B-A3B-Instruct-2507
    text_llm:meta-llama/Llama-3.2-3B-Instruct
)

for entry in "${MODELS[@]}"; do
    type="${entry%%:*}"; model="${entry#*:}"
    echo "=== $model ($type)"
    mm=(); [ "$type" = vllm ] && mm=(--limit-mm-per-prompt '{"image": 64}')
    setsid env CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m vllm.entrypoints.openai.api_server \
        --model "$model" --port "$PORT" --tensor-parallel-size "${#G[@]}" --max-model-len 32768 \
        --trust-remote-code --dtype auto "${mm[@]}" \
        --gpu-memory-utilization 0.5 > "/tmp/vllm_$(basename "$model").log" 2>&1 &
    pid=$!
    for _ in $(seq 120); do curl -s "localhost:$PORT/health" > /dev/null && break; sleep 5; done
    if curl -s "localhost:$PORT/health" > /dev/null; then
        python "$BENCH_DIR/run_inference.py" --model_type "$type" --model_name "$model" \
            --num_frames 64 --api_base "http://localhost:$PORT/v1" "${@:2}" \
            || echo "WARNING: inference failed for $model"
    else
        echo "WARNING: $model did not start (see /tmp/vllm_$(basename "$model").log)"
    fi
    kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null; sleep 15
done
