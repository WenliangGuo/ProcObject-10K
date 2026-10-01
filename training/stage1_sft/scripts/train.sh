#!/bin/bash
# Stage 1 — evidence-prediction LoRA SFT of Qwen3-VL-4B with ms-swift.
#
#   bash training/stage1_sft/scripts/train.sh [NUM_GPUS]      # default 8; effective batch is 64 for any NUM_GPUS dividing 64
#
# Reads training/stage1_sft/data/{train,val}.jsonl (scripts/convert_data.sh) and
# writes training/stage1_sft/evidence_pred_output/, which Stage 2 continues.
# Restarting resumes from the newest checkpoint.
set -e
MODULE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${MODULE_DIR}/data}"
OUTPUT_DIR="${OUTPUT_DIR:-${MODULE_DIR}/evidence_pred_output}"
NUM_GPUS="${1:-8}"
GRAD_ACCUM=$((64 / NUM_GPUS))

# Frame sampling and visual token budget (shared with Stage 2)
export FPS=2.0 FPS_MAX_FRAMES=48 VIDEO_MAX_TOKEN_NUM=1024 IMAGE_MAX_TOKEN_NUM=256 MAX_RATIO=64
export VIDEO_READER_BACKEND=decord
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:512'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CV2_NUM_THREADS=0 TOKENIZERS_PARALLELISM=false
ulimit -n 65535 2>/dev/null || true

RESUME=()
LAST_CKPT=$(ls -d "${OUTPUT_DIR}"/*/checkpoint-* 2>/dev/null | sort -V | tail -1)
[ -n "${LAST_CKPT}" ] && RESUME=(--resume_from_checkpoint "${LAST_CKPT}") && echo "resuming from ${LAST_CKPT}"

NPROC_PER_NODE="${NUM_GPUS}" swift sft \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --dataset "${DATA_DIR}/train.jsonl" \
    --val_dataset "${DATA_DIR}/val.jsonl" \
    --tuner_type lora --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true \
    --torch_dtype bfloat16 --attn_impl flash_attn --use_liger_kernel true \
    --gradient_checkpointing true --torch_empty_cache_steps 1 \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate 5e-5 --weight_decay 0.01 --lr_scheduler_type cosine --warmup_ratio 0.05 \
    --num_train_epochs 3 --max_length 16384 \
    --eval_strategy steps --eval_steps 50 --save_strategy steps --save_steps 50 --save_total_limit 3 \
    --logging_steps 10 --dataloader_num_workers 4 \
    --output_dir "${OUTPUT_DIR}" "${RESUME[@]}"
