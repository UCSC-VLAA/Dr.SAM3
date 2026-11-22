#!/usr/bin/env bash
# Dr.SAM3-T (detector + tracker) evaluation on the CVPR-BiomedSegFM 3D validation set.
# One modality per call; split the work with SHARD_ID/NUM_SHARDS.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

DATA_ROOT="${SAM3_CVPR_DATA_ROOT:-data/CVPR-BiomedSegFM_data}"
MODALITY="${MODALITY:-CT}"
SHARD_ID="${SHARD_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/3d_eval/tracker/$MODALITY/shard_${SHARD_ID}_of_${NUM_SHARDS}}"
DETECTOR_CHECKPOINT="${DETECTOR_CHECKPOINT:-checkpoints/drsam3_detector.pt}"
TRACKER_CHECKPOINT="${TRACKER_CHECKPOINT:-checkpoints/drsam3_tracker.pt}"
# Base SAM3 weights are loaded first and then overridden by the fine-tuned detector
# and tracker; parameters that are only in the base checkpoint come from here.
BASE_CHECKPOINT="${SAM3_CHECKPOINT_PATH:-checkpoints/sam3.pt}"
[[ -f "$BASE_CHECKPOINT" ]] || { echo "Missing base SAM3 checkpoint: $BASE_CHECKPOINT (set SAM3_CHECKPOINT_PATH)" >&2; exit 1; }

EXTRA_ARGS=()
if [[ "${GT_PRESENT_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--gt_present_only)
fi
if [[ "${SAVE_PREDICTIONS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--save_predictions)
fi
# Cross-view label voting on semantic CT/MR/PET volumes (the paper's Dr.SAM3-T); VOTING=0 for the axial pass only.
if [[ "${VOTING:-1}" == "0" ]]; then
  EXTRA_ARGS+=(--no-voting)
fi

python scripts/cvpr_3d_eval/eval.py \
  --exp_name "$OUTPUT_DIR" \
  --modality "$MODALITY" \
  --shard_id "$SHARD_ID" \
  --num_shards "$NUM_SHARDS" \
  --val_npz_path "$DATA_ROOT/3D_val_npz" \
  --val_gt_path "$DATA_ROOT/3D_val_gt/3D_val_gt_text" \
  --json_path "$DATA_ROOT/CVPR25_TextSegFMData_with_class.json" \
  --checkpoint_path "$BASE_CHECKPOINT" \
  --detector_checkpoint_path "$DETECTOR_CHECKPOINT" \
  --tracker_checkpoint_path "$TRACKER_CHECKPOINT" \
  --assembly_mode "${ASSEMBLY_MODE:-confidence}" \
  --force_json_prompts \
  --disable_hf_download \
  "${EXTRA_ARGS[@]}" \
  "$@"
