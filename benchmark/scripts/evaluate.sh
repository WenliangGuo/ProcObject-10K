#!/bin/bash
# Score prediction files: grounding, answering (S., B.) and the 0-5 LLM judge with
# two local judges (Qwen3-4B, Llama-3.2-3B; served here by vLLM), then print the
# result table.
#
#   bash benchmark/scripts/evaluate.sh benchmark/pred_results/<model>_predictions.json [...]
#
# Needs access to the gated meta-llama/Llama-3.2-3B-Instruct on Hugging Face
# (accept its license, then `huggingface-cli login`).
#
# Env: JUDGE_GPUS (default 0,1; both judges also fit on one GPU), JUDGE_PORT (default 8300),
#      EVAL_DIR (default benchmark/eval_results).
set -euo pipefail
BENCH_DIR="$(cd "$(dirname "$0")/.." && pwd)"
EVAL_DIR="${EVAL_DIR:-${BENCH_DIR}/eval_results}"
JUDGES=("meta-llama/Llama-3.2-3B-Instruct" "Qwen/Qwen3-4B")
IFS=',' read -ra GPUS <<< "${JUDGE_GPUS:-0,1}"
PORT="${JUDGE_PORT:-8300}"
[ "$#" -gt 0 ] || { echo "usage: $0 <pred_file> [...]"; exit 1; }
LOG_DIR="$(mktemp -d -t procobject_judges_XXXX)"

for f in "$@"; do
    python "$BENCH_DIR/evaluation/evaluate_grounding.py" --pred_file "$f" --output_dir "$EVAL_DIR"
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" python "$BENCH_DIR/evaluation/evaluate_answering.py" \
        --pred_file "$f" --output_dir "$EVAL_DIR"
done

PIDS=()
trap 'for p in "${PIDS[@]:-}"; do kill -- "-$p" 2>/dev/null || kill "$p" 2>/dev/null || true; done' EXIT
for i in "${!JUDGES[@]}"; do
    setsid env CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" python -m vllm.entrypoints.openai.api_server \
        --model "${JUDGES[$i]}" --port $((PORT + i)) --max-model-len 8192 --dtype auto \
        --gpu-memory-utilization 0.4 > "$LOG_DIR/judge_$i.log" 2>&1 &
    PIDS+=($!)
done
echo "waiting for the judge servers (logs: $LOG_DIR) ..."
for i in "${!JUDGES[@]}"; do
    for _ in $(seq 90); do curl -s "localhost:$((PORT + i))/health" > /dev/null && break; sleep 10; done
    curl -s "localhost:$((PORT + i))/health" > /dev/null || { echo "judge ${JUDGES[$i]} failed to start"; exit 1; }
done

for f in "$@"; do
    jobs_=()
    for i in "${!JUDGES[@]}"; do
        python "$BENCH_DIR/evaluation/llm_judge.py" --pred_file "$f" --judge_model "${JUDGES[$i]}" \
            --judge_api_base "http://localhost:$((PORT + i))/v1" --output_dir "$EVAL_DIR" &
        jobs_+=($!)
    done
    for j in "${jobs_[@]}"; do wait "$j"; done
done

python "$BENCH_DIR/summarize.py" --eval_dir "$EVAL_DIR" $(for f in "$@"; do basename "$f" _predictions.json; done)
