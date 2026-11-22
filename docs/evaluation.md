# Evaluation

## MedSegFM 3D validation

`launchers/eval_3d_detector.sh` (Dr.SAM3-D) and `launchers/eval_3d.sh` (Dr.SAM3-T) evaluate one
modality of the CVPR-BiomedSegFM 3D validation set. They are configured through environment
variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODALITY` | `CT` | `CT`, `MR`, `Ultrasound`, `PET` or `Microscopy` |
| `SHARD_ID`, `NUM_SHARDS` | `0`, `1` | evaluate every `NUM_SHARDS`-th volume starting at `SHARD_ID` |
| `OUTPUT_DIR` | `outputs/3d_eval/{detector,tracker}/<modality>/shard_<i>_of_<n>` | must be new or empty |
| `SAM3_CVPR_DATA_ROOT` | `data/CVPR-BiomedSegFM_data` | contains `3D_val_npz/`, `3D_val_gt/3D_val_gt_text/` and the class JSON |
| `DETECTOR_CHECKPOINT` | `checkpoints/drsam3_detector.pt` | |
| `TRACKER_CHECKPOINT` | `checkpoints/drsam3_tracker.pt` | tracker only |
| `SAM3_CHECKPOINT_PATH` | `checkpoints/sam3.pt` | base SAM3 weights, tracker only |
| `ASSEMBLY_MODE` | `confidence` | `overwrite` gives the label-order baseline |
| `BATCH_SIZE` | `8` | detector slices per batch (halved automatically after a CUDA OOM) |
| `SAVE_PREDICTIONS` | `0` | tracker only: `1` also saves per-prompt masks, confidence maps and assembled label maps |
| `VOTING` | `1` | tracker only: `0` skips cross-view label voting (axial pass only) |
| `GT_PRESENT_ONLY` | `0` | `1` prompts only classes present in the reference (uses the GT; analysis only) |

Extra arguments after the variables are passed to the Python script (e.g. `--case_type semantic`).
`scripts/cvpr_3d_eval/summarize.py <dir> [<dir> ...] --output merged.csv` merges the
`volume_3d_results.csv` files of all shards, prints the modality table, writes the merged rows and
warns about volumes listed in `failed_cases.csv`. It refuses conflicting duplicate rows, so pass
each run once.

### Protocol

- **Prompts.** Every official per-case prompt is run, including classes that are absent from a given
  volume (about a third of the CT and MR prompts). Prompts are the canonical class names of
  `CVPR25_TextSegFMData_with_class.json` with a modality prefix, e.g. `CT Liver`.
- **Semantic volumes** are scored on one assembled label map per volume: mean DSC and NSD (2 mm
  tolerance) over the classes present in the reference. A prediction for an absent class is not
  scored directly; it lowers the score only where it takes voxels of a present class.
- **Instance volumes** are scored with instance F1 (Hungarian matching at IoU >= 0.5) and the mean
  DSC of matched pairs (DSC-TP). Instances are 6-connected 3D components of each prompt's
  prediction. For microscopy vessels, Dr.SAM3-D keeps the components of each in-plane quadrant
  (the quadrants are predicted separately); Dr.SAM3-T uses whole-volume components.
- Volume-level metrics follow the [official evaluator](https://github.com/JunMa11/CVPR-MedSegFMCompetition)
  with int32 labels, so volumes with more than 255 instances are scored correctly.
- One volume, `MR_totalseg_mr_s0165`, has no positive annotation and is skipped, leaving 2,143
  scored volumes (1,457 semantic, 686 instance).

### Confidence-based assembly

Each class is predicted separately. Where class masks overlap, a voxel goes to the class with the
highest confidence; exact ties go to the smaller label ID.

- **Detector** (`object-score-x-mask-prob-v1`): the confidence of a class at a voxel is the maximum,
  over the class's accepted objects whose mask covers the voxel, of object score x pixel mask
  probability. The object score is `sigmoid(class_logit) * sigmoid(presence_logit)`; objects with a
  score above 0.5 are kept and their masks are pixels with probability above 0.5.
- **Tracker** (`object-confidence-v1`): the maximum object score (the detection score that started
  the track) of the tracked objects covering the voxel.

`ASSEMBLY_MODE=overwrite` paints classes in label order instead (the largest label ID wins).

### Cross-view label voting (Dr.SAM3-T)

Dr.SAM3-T propagates one mask per prompt, so several semantic prompts can claim the same voxel.
On semantic CT, MR and PET volumes, the reported Dr.SAM3-T label map re-decides only those voxels
(`drsam3/voting.py`):

1. The axial pass is run as above and its per-prompt masks and confidences are kept.
2. If any voxel is claimed by two or more prompts, the volume is also segmented along the coronal
   and the sagittal axis with the same weights and prompts. For these passes the volume is
   resampled to an isotropic grid (the finest voxel spacing, coarsened if needed so that the
   longest side has at most 320 voxels; linear interpolation), every frame is zero-padded to a
   square, and the masks and confidences are mapped back to the original grid by nearest
   neighbour. Each pass is assembled by confidence into one label map.
3. At a voxel claimed by several axial prompts, each of the two off-axis label maps casts one vote;
   the claimant with the most votes wins, ties go to the higher axial confidence (then the smaller
   label ID). All other voxels keep the axial label.

No reference labels and no tuned threshold are involved. Voting is not applied to ultrasound
(mostly 2D+t sequences in the validation set) or to instance volumes, and needs confidence
assembly. The three passes take about 2.8 times the compute of the axial pass alone; the coronal
and sagittal passes are skipped when no voxel is claimed twice. `volume_3d_results.csv` then
reports the voted label map in `vol_dsc`/`vol_nsd` and the axial-only values in
`vol_dsc_axial`/`vol_nsd_axial`; `VOTING=0` (or `--no-voting`) runs the axial pass only.

### Output files

| File | Content |
| --- | --- |
| `volume_3d_results.csv` | one row per volume: `vol_dsc`, `vol_nsd` (semantic) or `vol_f1`, `vol_dsc_tp` (instance); tracker: also `vol_dsc_axial`, `vol_nsd_axial` and the voting voxel counts |
| `modality_3d_volume_scores.csv` | volume means per modality |
| `detailed_3d_results.csv` | tracker only: per-prompt diagnostics (binary Dice, voxel counts, `gt_present`) |
| `modality_3d_scores.csv`, `overall_3d_dice_summary.csv`, `text_prompt_3d_dice_scores.csv` | tracker only: per-prompt diagnostics, not the reported metrics |
| `assembly_protocol.json` | tracker only: assembly mode, score policy, prompt protocol and voting settings |
| `failed_cases.csv` | volumes that ran out of GPU memory (the run exits with status 3) |

With `SAVE_PREDICTIONS=1` the tracker evaluation also writes `assembled_predictions/<case>.npz`
(after voting), `view_predictions/<case>.npz` (the coronal and sagittal label maps, when voting ran)
and, per semantic case, the axial per-class masks with their confidence maps and a `manifest.json`.
`scripts/analysis/reassemble_scores.py --manifest <case>/manifest.json --assembly overwrite
--output <file>.npz` re-assembles such a case under another rule without re-running the model
(axial pass only).

## Submission-format prediction

`launchers/predict_submission.sh` runs Dr.SAM3-D on challenge-style input files and writes one
`segs` array per case (the challenge submission format):

```bash
INPUT_DIR=data/CVPR-BiomedSegFM_data/3D_val_npz OUTPUT_DIR=outputs/submission \
  launchers/predict_submission.sh
```

The official input files store their prompts as pickled objects, which the launcher reads with
`--allow_pickle`; use it only with trusted files. Raw prompts are matched to the canonical names in
the class JSON (by label ID and text, then by text alone) before the modality prefix is added.
Inference uses bf16 autocast (`DRSAM3_AMP=0` for FP32) except for microscopy vessel prompts, which
run in FP32 on four in-plane quadrants. `--score_dir` keeps the per-class confidence maps.

## 2D detector evaluation

`launchers/eval_2d.sh` scores the detector on a COCO-format 2D split (`COCO_ROOT`, default
`data/detector_2d_coco`; see [training.md](training.md)), as used for the detector ablations.

## Inference latency

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/bench/benchmark_inference.py --backend detector \
  --input-dir inputs --detector-checkpoint checkpoints/drsam3_detector.pt \
  --output-dir outputs/latency_d --warmups 2 --repeats 5 --require-idle
```

The inputs are prepared `.npz` cases as for `scripts/predict.py --input-dir` (`imgs`,
`text_prompts_json`); the official challenge files, which store pickled prompts, are not accepted.
Each measurement covers one case from reading the input to writing the prediction; model loading
and warm-up runs are excluded. Use `--backend tracker --tracker-checkpoint
checkpoints/drsam3_tracker.pt` (with `SAM3_CHECKPOINT_PATH` set) for Dr.SAM3-T, one visible GPU,
and the same cases for every model. The tracker timing covers the axial pass; cross-view label
voting adds the coronal and sagittal passes, which can run in parallel on other GPUs. `--dry-run` validates the inputs without loading a model.

## Paired bootstrap

`scripts/analysis/paired_bootstrap.py` computes percentile confidence intervals for the difference
between two models from per-volume CSV files (10,000 paired resamples by default):

```bash
python scripts/analysis/paired_bootstrap.py \
  --left detector_volumes.csv --right baseline_volumes.csv \
  --metric vol_f1 --id-column sample_id --filter instance_label=1 \
  --strata-column modality --estimand modality-macro --output-dir outputs/bootstrap
```

`detector_volumes.csv` is the merged output of `summarize.py --output`.
`--estimand modality-macro` weights the modalities equally (as in the result tables);
`--cluster-column` resamples whole subjects. Differences are left minus right, and every output
records the paired and excluded IDs.
