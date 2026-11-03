#!/usr/bin/env bash
# Phase 2: fine-tune the tracker on adjacent-slice clips (tracker_data/) with the detector frozen.
# SAM3_DETECTOR_CHECKPOINT selects the detector (default: outputs/drsam3_detector/checkpoints/checkpoint_10.pt).
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export SAM3_WORKSPACE_ROOT="${SAM3_WORKSPACE_ROOT:-$PWD}"
export SAM3_ENABLE_WANDB="${SAM3_ENABLE_WANDB:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

NUM_GPUS="${NUM_GPUS:-8}"
CONFIG="${CONFIG:-configs/BiomedSeg2d/drsam3_tracker.yaml}"

python -m sam3.train.train \
  -c "$CONFIG" \
  --use-cluster 0 \
  --num-gpus "$NUM_GPUS"
