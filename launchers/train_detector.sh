#!/usr/bin/env bash
# Phase 1: fine-tune the SAM3 detector on 2D slices (data/detector_2d_coco), 8 GPUs by default.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export SAM3_ENABLE_WANDB="${SAM3_ENABLE_WANDB:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

NUM_GPUS="${NUM_GPUS:-8}"
CONFIG="${CONFIG:-configs/BiomedSeg2d/drsam3_detector.yaml}"
OUTPUT_DIR="${DETECTOR_OUTPUT_DIR:-$PWD/outputs/drsam3_detector}"

SAM3_EXPERIMENT_LOG_DIR="$OUTPUT_DIR" python -m sam3.train.train \
  -c "$CONFIG" \
  --use-cluster 0 \
  --num-gpus "$NUM_GPUS"
