#!/usr/bin/env bash
# Dr.SAM3-D predictions in the CVPR-BiomedSegFM submission format (one segs array per case).
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

INPUT_DIR="${INPUT_DIR:-data/CVPR-BiomedSegFM_data/3D_val_npz}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/submission_predictions}"
CHECKPOINT="${CHECKPOINT:-checkpoints/drsam3_detector.pt}"
JSON_PATH="${JSON_PATH:-${SAM3_CVPR_DATA_ROOT:-data/CVPR-BiomedSegFM_data}/CVPR25_TextSegFMData_with_class.json}"

# The official challenge NPZ files store their prompts as pickled objects; only
# run this on trusted files.
python scripts/cvpr_3d_eval/predict_submission.py \
  --input_dir "$INPUT_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --checkpoint "$CHECKPOINT" \
  --json_path "$JSON_PATH" \
  --img_size "${IMG_SIZE:-504}" \
  --batch_size "${BATCH_SIZE:-8}" \
  --assembly_mode "${ASSEMBLY_MODE:-confidence}" \
  --allow_pickle \
  "$@"
