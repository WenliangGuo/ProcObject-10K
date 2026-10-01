#!/bin/bash
# Build the Stage-2 pseudo supervision (Grounding DINO on the released object
# phrases) for one split. Resumable.
#
#   SPLIT=train bash training/stage2_object_centric/scripts/extract_supervision.sh
#   SPLIT=val   bash training/stage2_object_centric/scripts/extract_supervision.sh
#   SPLIT=train GPUS=0,1,2,3,4,5,6,7 bash ...    # one shard per GPU (~9 s/sample/GPU)
#   SPLIT=train LIMIT=20 bash ...                # smoke test
set -e
cd "$(dirname "$0")/.."
export FPS=2.0 FPS_MAX_FRAMES=48              # must match training
SPLIT="${SPLIT:-train}"
IFS=',' read -ra GPU_LIST <<< "${GPUS:-0}"
N=${#GPU_LIST[@]}

pids=()
for i in "${!GPU_LIST[@]}"; do
    GROUNDING_DEVICE="cuda:${GPU_LIST[$i]}" python extract_supervision.py \
        --split "$SPLIT" --shard "$i/$N" ${LIMIT:+--limit "$LIMIT"} "$@" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
