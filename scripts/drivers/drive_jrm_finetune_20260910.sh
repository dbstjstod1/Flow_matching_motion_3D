#!/usr/bin/env bash
# User-requested fine-tuning: released JRM-ADM prior, our train split, GPU 1, 300k updates.
set -euo pipefail

JRM_PROJECT_ROOT=/home/mirlab/Desktop/Flow_matching_motion_3D
JRM_PYTHON=/home/mirlab/anaconda3/envs/jrm_adm/bin/python
JRM_LOG_DIR="$JRM_PROJECT_ROOT/logs/jrm_finetune_released_300k_20260910"
JRM_OUTPUT_DIR="$JRM_PROJECT_ROOT/refs/jrm-adm/weights_finetune_released_300k_20260910"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
export MPLCONFIGDIR=/tmp/jrm_finetune_mpl
export PYTHONUNBUFFERED=1
export PYTHONPATH="$JRM_PROJECT_ROOT/refs/jrm-adm"

mkdir -p "$JRM_LOG_DIR"
cd "$JRM_PROJECT_ROOT/refs/jrm-adm"
date -Is > "$JRM_LOG_DIR/started_at.txt"

"$JRM_PYTHON" -u "$JRM_LOG_DIR/train_w3dm_snapshot.py" \
    --init-weights "$JRM_PROJECT_ROOT/refs/jrm-adm/weights/model_state_dict.pth" \
    --data "$JRM_PROJECT_ROOT/refs/jrm-adm/data/train_volumes" \
    --out "$JRM_OUTPUT_DIR" \
    --iters 300000 --batch 1 --lr 1e-5 --opt adam --ema 0.9999 \
    --augment --workers 2 --seed 0 --save_every 5000 --log-every 100 &
JRM_TRAIN_PID=$!
printf '%s\n' "$JRM_TRAIN_PID" > "$JRM_LOG_DIR/train.pid"
set +e
wait "$JRM_TRAIN_PID"
JRM_EXIT_CODE=$?
set -e
printf '%s\n' "$JRM_EXIT_CODE" > "$JRM_LOG_DIR/exit_code.txt"
date -Is > "$JRM_LOG_DIR/finished_at.txt"
exit "$JRM_EXIT_CODE"
