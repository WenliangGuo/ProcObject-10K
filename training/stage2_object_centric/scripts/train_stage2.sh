#!/bin/bash
# Stage 2 — object-centric fine-tuning (8 GPUs, effective batch 64).
#
#   bash training/stage2_object_centric/scripts/train_stage2.sh
#   NUM_GPUS=4 bash ... --grad_accum 16          # keep NUM_GPUS x grad_accum = 64
#   USE_WANDB=true bash ...                       # log to Weights & Biases
#
# Extra arguments go to train_stage2.py (--help). Restarting resumes from the
# newest checkpoint-*. For long runs prefer `setsid bash ... & disown` over
# `nohup`, which dies with its parent shell's process group.
set -e
cd "$(dirname "$0")/.."

# Frames: identical to the supervision .npz and to Stage 1 (2 FPS, <= 48, uniform).
# Visual budget: 448 tokens per 2-frame temporal patch (Stage 1: VIDEO_MAX_TOKEN_NUM=1024);
# 448 keeps every 48-frame sample under the 16,384-token limit.
export FPS=2.0 FPS_MAX_FRAMES=48 VIDEO_MAX_TOKEN_NUM=448
export AUX_FRAME_CHUNK=8                      # frames per vision pass of the aux branch
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:512'
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CV2_NUM_THREADS=0
export USE_WANDB="${USE_WANDB:-false}"

torchrun --standalone --nproc_per_node="${NUM_GPUS:-8}" --master_port="${MASTER_PORT:-29500}" \
    train_stage2.py "$@"
