#!/usr/bin/env bash
# Dr.SAM3-D (detector only) evaluation on the CVPR-BiomedSegFM 3D validation set.
# One modality per call; split the work with SHARD_ID/NUM_SHARDS.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

DATA_ROOT="${SAM3_CVPR_DATA_ROOT:-data/CVPR-BiomedSegFM_data}"
MODALITY="${MODALITY:-CT}"
SHARD_ID="${SHARD_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/3d_eval/detector/$MODALITY/shard_${SHARD_ID}_of_${NUM_SHARDS}}"
DETECTOR_CHECKPOINT="${DETECTOR_CHECKPOINT:-checkpoints/drsam3_detector.pt}"

EXTRA_ARGS=()
if [[ "${GT_PRESENT_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--gt_present_only)
fi

python scripts/cvpr_3d_eval/eval_detector_only.py \
  --exp_name "$OUTPUT_DIR" \
  --modality "$MODALITY" \
  --shard_id "$SHARD_ID" \
  --num_shards "$NUM_SHARDS" \
  --val_npz_path "$DATA_ROOT/3D_val_npz" \
  --val_gt_path "$DATA_ROOT/3D_val_gt/3D_val_gt_text" \
  --json_path "$DATA_ROOT/CVPR25_TextSegFMData_with_class.json" \
  --detector_checkpoint_path "$DETECTOR_CHECKPOINT" \
  --batch_size "${BATCH_SIZE:-8}" \
  --assembly_mode "${ASSEMBLY_MODE:-confidence}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
