# Training

Dr.SAM3 is trained in two phases, both starting from the public SAM3 checkpoint:

1. **Detector**: the SAM3 detector, image encoder and text encoder are fine-tuned on 2D axial
   slices with modality-prefixed prompts, modality-balanced volume caps and volume-level repeat
   factor sampling (10 epochs, global batch 256, about 160 A100 GPU-hours).
2. **Tracker**: with the detector, prompt and image pathways frozen, the tracker (memory attention,
   memory encoder, mask decoder) is fine-tuned on 8-slice clips of adjacent slices that start at the
   middle of the volume (10 epochs, about 224 A100 GPU-hours).

Both launchers use 8 GPUs by default (`NUM_GPUS`); the paper used 8 A100 80 GB GPUs.

## Data

Download the MedSegFM training volumes and class metadata:

```bash
for pattern in "3D_train_npz_all/*" "3D_train_npz_random_10percent_16G/*" "3D_val_npz/*" \
               "3D_val_gt/3D_val_gt_text/*" "CVPR25_TextSegFMData_with_class.json"; do
  hf download junma/CVPR-BiomedSegFM --repo-type dataset --local-dir data/CVPR-BiomedSegFM_data --include "$pattern"
done
```

`3D_train_npz_all/` is the full training set, used for the released detector and tracker.
`3D_train_npz_random_10percent_16G/` is the official 10% coreset, used only for the detector
ablations; skip it otherwise.

### Detector data (2D COCO)

```bash
python scripts/data_prep/prepare_cvpr_biosegfm_detector_data.py \
  --cvpr-root data/CVPR-BiomedSegFM_data --train-subdir 3D_train_npz_all \
  --output-dir data/detector_2d_coco
```

Every non-blank axial slice becomes a JPEG image with COCO RLE instance masks; slices without
targets are kept as negatives (their share is capped at training time). Categories are the
canonical class names from the class JSON. The script writes

```text
data/detector_2d_coco/
  train_images/<Modality>/<Dataset>/<case>_ax_<slice>.jpg
  annotations/train.coco.json
  annotations/train_with_patches.coco.json   # used for training
```

`train_with_patches.coco.json` adds four-quadrant patches of every microscopy vessel image and of
any image with more than 200 annotations of one class (the detector's query budget). The full
training set produces about 4.3M slices and 17.4M annotations and needs substantial disk space.
Use `--split val` with a held-out set of volumes to build `val_images/` and
`annotations/val.coco.json` for `launchers/eval_2d.sh`.

Image metadata include `modality`, `dataset` and `volume_name`, which the volume-aware sampler
uses for the volume caps and repeat factor sampling. The repeat-factor cache is computed on the
first run and stored next to the annotations.

### Tracker data (COCO video)

```bash
python scripts/data_prep/prepare_cvpr_biosegfm_tracker_data.py \
  --cvpr-root data/CVPR-BiomedSegFM_data --output-dir tracker_data
```

`--train-subdir` selects the training volumes (default: the full set); `--skip-volume-copy` skips
the copies of the source volumes under `{train,val}_volumes_3d/`, which training does not read.
Each volume is split at
its middle slice into two clips that start there, as at inference; microscopy vessel volumes are
also split into in-plane quadrants. Every class (semantic) or instance (instance datasets) becomes
one masklet. Output:

```text
tracker_data/
  train_video/<Modality>/<Dataset>/<video>/<frame>.jpg
  val_video/...
  annotations/train.coco.json
  annotations/val.coco.json
```

The validation clips come from the official validation set and are evaluated after every epoch
for monitoring only; the final (10th) epoch is used, no checkpoint is selected with them.

## Training

```bash
SAM3_CHECKPOINT_PATH=checkpoints/sam3.pt launchers/train_detector.sh
# -> outputs/drsam3_detector/checkpoints/checkpoint_10.pt

SAM3_BASE_TRACKER_CHECKPOINT=checkpoints/sam3.pt \
SAM3_DETECTOR_CHECKPOINT=outputs/drsam3_detector/checkpoints/checkpoint_10.pt \
  launchers/train_tracker.sh
# -> train_runs/drsam3_tracker/checkpoints/checkpoint_10.pt
```

To train only the tracker on top of the released detector, set
`SAM3_DETECTOR_CHECKPOINT=checkpoints/drsam3_detector.pt`. `CONFIG` selects another config (path
relative to `sam3/train/`, e.g. `CONFIG=configs/BiomedSeg2d/detector_prefix_rfs.yaml`). The batch
size is per GPU (32 for the final configs), so `NUM_GPUS` also changes the global batch (256 on 8 GPUs).

| Config | Phase |
| --- | --- |
| `sam3/train/configs/BiomedSeg2d/drsam3_detector.yaml` | final detector |
| `sam3/train/configs/BiomedSeg2d/drsam3_tracker.yaml` | final tracker (8-slice clips, stride 1) |
| `detector_base_image.yaml` -> `detector_patchsplit.yaml` -> `detector_prefix_prompt.yaml` -> `detector_prefix_rfs.yaml` | detector ablation steps (each config adds one component); trained on the 10% coreset and validated on `annotations/val.coco.json`, a 2D split of held-out volumes built with `--split val` |
| `detector_v4_*.yaml` | intermediate steps of the final detector config (full data, batch size, schedule) |

Environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `NUM_GPUS` | `8` | GPUs per node |
| `CONFIG` | final detector/tracker config | config path relative to `sam3/train/` |
| `SAM3_BIOMEDSEG_ROOT` | `data/detector_2d_coco` | detector data |
| `SAM3_CHECKPOINT_PATH` | `checkpoints/sam3.pt` | base SAM3 weights for the detector |
| `DETECTOR_OUTPUT_DIR` | `outputs/drsam3_detector` | detector run directory |
| `SAM3_WORKSPACE_ROOT` | repository root | tracker data is `$SAM3_WORKSPACE_ROOT/tracker_data`, runs go to `train_runs/` |
| `SAM3_BASE_TRACKER_CHECKPOINT` | `checkpoints/sam3.pt` | base SAM3 weights for the tracker |
| `SAM3_DETECTOR_CHECKPOINT` | `outputs/drsam3_detector/checkpoints/checkpoint_10.pt` | detector loaded into the tracker |
| `SAM3_TRACKER_RUN_NAME` | `drsam3_tracker` | tracker run name |
| `SAM3_ENABLE_WANDB`, `WANDB_PROJECT`, `WANDB_MODE` | `0`, `drsam3`, `disabled` | Weights & Biases logging (`pip install wandb`) |
| `SAM3_ENABLE_TENSORBOARD` | `0` | TensorBoard logging |

Training checkpoints contain the optimizer state; they load directly for inference. The released
files are weights-only exports of `checkpoint_10.pt` of each phase:

```python
import torch
ckpt = torch.load("outputs/drsam3_detector/checkpoints/checkpoint_10.pt", map_location="cpu", weights_only=False)
torch.save({"model": ckpt["model"]}, "checkpoints/my_detector.pt")
```

## Training on a new dataset

Convert each case to an `.npz` file with `imgs` (Z, H, W, intensities in [0, 255]) and `gts`
(Z, H, W integer labels; 0 is background). The dataset folder name must equal its key in the class
JSON, including the modality prefix, e.g. `data/CVPR-BiomedSegFM_data/3D_train_npz_all/CT/CT_MyDataset/case001.npz`.
Add the dataset to the class JSON:

```json
{
  "CT_MyDataset": {"1": ["Liver"], "2": ["Spleen"], "instance_label": 0}
}
```

Use `"instance_label": 1` with a single class when each nonzero label is one object (e.g. lesions).
The first prompt of each class is used as its name. Then run the two data scripts with
`--cvpr-root <root>` and train as above.
