#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

CHECKPOINT="${CHECKPOINT:-checkpoints/drsam3_detector.pt}"
COCO_ROOT="${COCO_ROOT:-data/detector_2d_coco}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/2d_eval}"
MODALITY="${MODALITY:-}"

args=(
  --checkpoint "$CHECKPOINT"
  --coco_root "$COCO_ROOT"
  --output_dir "$OUTPUT_DIR"
  --use_modality_prefix
)

if [[ -n "$MODALITY" ]]; then
  args+=(--modality "$MODALITY")
fi

python scripts/cvpr_2d_eval/run_2d_eval_generic.py "${args[@]}" "$@"
