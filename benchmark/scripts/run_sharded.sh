#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Data-parallel benchmark inference: one vLLM server per GPU, the QA file split
# into clip-balanced shards, predictions merged at the end.
#
# This is how the fine-tuned model numbers were produced (8 shards, 48 frames).
# Re-running the same command resumes; it exits non-zero if any question is
# still unanswered, so a partial file is never mistaken for a full run.
#
# Usage:
#   MODEL=<hf-id-or-local-dir> bash benchmark/scripts/run_sharded.sh [gpu_ids] [base_port]
#
# Examples:
#   # our object-centric fine-tuned model (48 frames, as reported)
#   MODEL=training/stage2_object_centric/runs/stage2_object_centric/final_merged \
#   NAME=procobject_ft NUM_FRAMES=48 \
#       bash benchmark/scripts/run_sharded.sh 0,1,2,3,4,5,6,7
#
#   # zero-shot baseline (64 frames, the baseline protocol)
#   MODEL=Qwen/Qwen3-VL-4B-Instruct bash benchmark/scripts/run_sharded.sh 0,1,2,3
#
# Env: MODEL (required), NAME (served name = output file name; default: basename
#      of MODEL), MODEL_TYPE (vllm, or text_llm for blind LLMs), NUM_FRAMES (default 64),
#      DATA_FILE (default data/testing.json), CLIP_DIR / VIDEO_ROOT (see
#      run_inference.py), OUTPUT_DIR (default benchmark/pred_results),
#      GPU_MEM_UTIL (default 0.45), MAX_MODEL_LEN (default 32768).
#      Shards and logs are kept in <OUTPUT_DIR>/.shards/<name>/.
#
# NOTE: two runs sharing a port range collide silently — use a distinct
# base_port if another run may still be alive.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "$SCRIPT_DIR")"
REPO_DIR="$(dirname "$BENCH_DIR")"

GPU_IDS="${1:-0,1,2,3,4,5,6,7}"
BASE_PORT="${2:-8200}"
MODEL="${MODEL:?set MODEL=<hf-id-or-local-dir>}"
NAME="${NAME:-$(basename "$MODEL")}"
MODEL_TYPE="${MODEL_TYPE:-vllm}"
NUM_FRAMES="${NUM_FRAMES:-64}"
DATA_FILE="${DATA_FILE:-${REPO_DIR}/data/testing.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${BENCH_DIR}/pred_results}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.45}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
OUT_NAME="$NAME"; MM_ARGS=(--limit-mm-per-prompt '{"image": 64}')
if [ "$MODEL_TYPE" = text_llm ]; then OUT_NAME="${NAME}_blind"; MM_ARGS=(); fi
VIDEO_ARGS=()
[ -n "${CLIP_DIR:-}" ] && VIDEO_ARGS+=(--clip_dir "$CLIP_DIR")
[ -n "${VIDEO_ROOT:-}" ] && VIDEO_ARGS+=(--video_root "$VIDEO_ROOT")

IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
NUM_SHARDS=${#GPU_ARRAY[@]}
WORK_DIR="$OUTPUT_DIR/.shards/$OUT_NAME"
mkdir -p "$WORK_DIR/preds" "$WORK_DIR/logs" "$OUTPUT_DIR"

echo "============================================"
echo "Sharded inference"
echo "  model:   $MODEL  (served as $NAME, type $MODEL_TYPE)"
echo "  data:    $DATA_FILE   frames: $NUM_FRAMES"
echo "  GPUs:    $GPU_IDS  ($NUM_SHARDS shards, ports ${BASE_PORT}..$((BASE_PORT + NUM_SHARDS - 1)))"
echo "  work:    $WORK_DIR"
echo "  output:  $OUTPUT_DIR/${OUT_NAME}_predictions.json"
echo "============================================"

python "$SCRIPT_DIR/shard_data.py" --input "$DATA_FILE" \
    --output_prefix "$WORK_DIR/shard" --num_shards "$NUM_SHARDS"

SERVER_PIDS=()
stop_all() {
    for pid in "${SERVER_PIDS[@]:-}"; do
        [ -n "${pid:-}" ] && (kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true)
    done
    sleep 3
    for pid in "${SERVER_PIDS[@]:-}"; do
        [ -n "${pid:-}" ] && (kill -9 -- "-$pid" 2>/dev/null || true)
    done
}
trap stop_all EXIT

for i in "${!GPU_ARRAY[@]}"; do
    setsid env CUDA_VISIBLE_DEVICES="${GPU_ARRAY[$i]}" python -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" --served-model-name "$NAME" --port $((BASE_PORT + i)) \
        --tensor-parallel-size 1 --max-model-len "$MAX_MODEL_LEN" --trust-remote-code \
        --dtype auto "${MM_ARGS[@]}" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        > "$WORK_DIR/logs/vllm_s${i}.log" 2>&1 &
    SERVER_PIDS+=($!)
done

echo "waiting for $NUM_SHARDS server(s) (up to 15 min) ..."
ELAPSED=0
while :; do
    ready=0
    for i in "${!GPU_ARRAY[@]}"; do
        curl -s "http://localhost:$((BASE_PORT + i))/health" > /dev/null 2>&1 && ready=$((ready + 1))
    done
    [ "$ready" -eq "$NUM_SHARDS" ] && { echo "all ready (${ELAPSED}s)"; break; }
    [ "$ELAPSED" -ge 900 ] && { echo "ERROR: $ready/$NUM_SHARDS ready; see $WORK_DIR/logs"; exit 1; }
    sleep 10; ELAPSED=$((ELAPSED + 10))
done

INFER_PIDS=()
for i in "${!GPU_ARRAY[@]}"; do
    python "$BENCH_DIR/run_inference.py" \
        --model_type "$MODEL_TYPE" --model_name "$NAME" \
        --data_file "$WORK_DIR/shard_s${i}.json" --output_dir "$WORK_DIR/preds/s${i}" \
        --num_frames "$NUM_FRAMES" --api_base "http://localhost:$((BASE_PORT + i))/v1" \
        "${VIDEO_ARGS[@]}" > "$WORK_DIR/logs/infer_s${i}.log" 2>&1 &
    INFER_PIDS+=($!)
done
fail=0
for pid in "${INFER_PIDS[@]}"; do wait "$pid" || fail=$((fail + 1)); done
[ "$fail" -gt 0 ] && echo "WARNING: $fail shard(s) failed — see $WORK_DIR/logs"

python "$SCRIPT_DIR/merge_shards.py" --expected "$DATA_FILE" \
    --shards "$WORK_DIR"/preds/s*/"${OUT_NAME}"_predictions.json \
    --output "$OUTPUT_DIR/${OUT_NAME}_predictions.json"
echo "done: $OUTPUT_DIR/${OUT_NAME}_predictions.json   (logs in $WORK_DIR/logs)"
