#!/bin/bash
# QA -> ms-swift JSONL for Stage 1 (needs data/clips/ from preprocess/prepare_videos.py).
#   bash training/stage1_sft/scripts/convert_data.sh [--clip_dir DIR]
set -e
MODULE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
python "${MODULE_DIR}/convert_data.py" "$@"
