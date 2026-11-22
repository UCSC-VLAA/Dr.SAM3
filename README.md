<div align="center">

# Dr. SAM3: Towards Generalizable Text-Prompted 3D Medical Segmentation

![Paper](https://img.shields.io/badge/Paper-coming%20soon-b31b1b?logo=arxiv&logoColor=white)
[![Project page](https://img.shields.io/badge/Project-page-0d9488)](https://ucsc-vlaa.github.io/Dr.SAM3)
[![Model weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20weights-ffc107)](https://huggingface.co/UCSC-VLAA/Dr.SAM3)
[![License](https://img.shields.io/badge/License-SAM-blue)](LICENSE)

</div>

<p align="center"><img src="assets/teaser.png" width="95%" alt="Dr. SAM3 on external CT and PET scans and on MedSegFM validation volumes"></p>

Dr. SAM3 adapts [SAM3](https://github.com/facebookresearch/sam3) to text-prompted 3D medical
segmentation by changing only its training and inference, not its detector-tracker architecture.
Given a volume and a class name such as `CT liver tumor`, it segments the target across CT, MR,
ultrasound, PET and microscopy.
Fine-tuning on MedSegFM, the public training data of the CVPR 2025 BiomedSegFM challenge
([CVPR-BiomedSegFM](https://huggingface.co/datasets/junma/CVPR-BiomedSegFM) on Hugging Face), gives
two models:

- **Dr.SAM3-D**: the fine-tuned detector, applied slice by slice.
- **Dr.SAM3-T**: the detector plus a fine-tuned tracker that propagates masks through adjacent slices,
  with cross-view label voting: voxels claimed by several prompts are re-decided by coronal and
  sagittal passes of the same model.

Detector training rebalances the data with modality-balanced volume caps, density-triggered patch
splitting, modality-prefixed prompts, volume-level repeat factor sampling for rare classes and a
ratio-triggered negative-slice cap. Tracker training uses clips of adjacent slices that run from the
center of a volume outward, with masked padding for short clips. See the
[project page](https://ucsc-vlaa.github.io/Dr.SAM3) for an overview and results.

## Installation

Python 3.10+ and a CUDA GPU are required for inference and training (tested with Python 3.12,
PyTorch 2.7.1 + CUDA 12.8). Install PyTorch for your CUDA version first.

```bash
git clone https://github.com/UCSC-VLAA/Dr.SAM3.git
cd Dr.SAM3
conda create -n drsam3 python=3.12 -y && conda activate drsam3
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

Optional: `pip install -e '.[test]' && pytest` runs the CPU unit tests.

## Model weights

Download the Dr.SAM3 weights from [Hugging Face](https://huggingface.co/UCSC-VLAA/Dr.SAM3) and the
base SAM3 checkpoint from [facebook/sam3](https://huggingface.co/facebook/sam3) (gated: request access
on its model page first and log in with `hf auth login`).

```bash
hf download UCSC-VLAA/Dr.SAM3 drsam3_detector.pt drsam3_tracker.pt --local-dir checkpoints
hf download facebook/sam3 sam3.pt --local-dir checkpoints
```

| File | Used by | Size |
| --- | --- | --- |
| `drsam3_detector.pt` | Dr.SAM3-D, Dr.SAM3-T | 3.4 GB |
| `drsam3_tracker.pt` | Dr.SAM3-T | 1.9 GB |
| `sam3.pt` (base SAM3) | Dr.SAM3-T | 3.5 GB |

Dr.SAM3-T loads the base SAM3 weights first and then the fine-tuned detector and tracker; a few
tracker modules (the SAM2-style neck) are taken from the base checkpoint.
`python scripts/check_env.py --inference --gpu` verifies the downloaded Dr.SAM3 checkpoints, the
packages and the GPU.

## Quick start

Segment a NIfTI volume with class-name prompts:

```bash
# Dr.SAM3-D (detector only)
python scripts/predict.py --image ct.nii.gz --modality CT \
  --prompts liver spleen "left kidney" "right kidney" --output ct_seg.nii.gz

# Dr.SAM3-T (detector + tracker)
python scripts/predict.py --backend tracker --image ct.nii.gz --modality CT \
  --prompts liver spleen "left kidney" "right kidney" --output ct_seg_t.nii.gz
```

The output is a label map on the input grid in which value *i* is the *i*-th prompt. Classes are
predicted separately and overlapping voxels go to the most confident class. For CT, MR and PET,
Dr.SAM3-T then re-decides the voxels claimed by several prompts with cross-view label voting: two
extra passes along the coronal and sagittal axes each cast one vote, and ties follow the axial
confidence (`--no-voting` keeps the axial pass only, about a third of the compute).

- `--modality`: `CT`, `MR`, `PET`, `US` or `Microscopy`; it is added to every prompt (e.g. `CT liver`;
  `--no-modality-prefix` passes the prompts unchanged).
- Prompts work best with the class names the models were trained on (257 classes, listed in
  `CVPR25_TextSegFMData_with_class.json` of the dataset), e.g. `liver`, `left kidney`, `lesions`.
- Intensities: MedSegFM images are stored in [0, 255]. For raw CT in Hounsfield units, add a window,
  e.g. `--window -160 240` (abdominal soft tissue).
- The volume is reoriented to the closest canonical (RAS) orientation, as the MedSegFM data were,
  and the output is mapped back to the input grid (`--no-reorient` to disable).
- `--instance` with a single prompt (e.g. `--prompts lesions --instance`) gives every connected
  component its own value instead.
- `--input-dir`/`--output-dir` process a folder of `.npz` cases instead (`imgs` (Z, H, W),
  `text_prompts_json` such as `{"1": "liver", "instance_label": 0}`, `spacing` as (z, y, x), modality
  in the file name such as `CT_case001.npz`); see `python scripts/predict.py --help`.

Dr.SAM3-D needs about 14 GB of GPU memory at the default batch of 8 slices (`--batch-size` lowers
it); Dr.SAM3-T needs about 7 GB.

## Evaluation on MedSegFM

Download the validation set (2,144 volumes) and the class list:

```bash
for pattern in "3D_val_npz/*" "3D_val_gt/3D_val_gt_text/*" "CVPR25_TextSegFMData_with_class.json"; do
  hf download junma/CVPR-BiomedSegFM --repo-type dataset --local-dir data/CVPR-BiomedSegFM_data --include "$pattern"
done
```

Run one modality per call (`CT`, `MR`, `Ultrasound`, `PET`, `Microscopy`), optionally split into
shards, then merge the results:

```bash
for m in CT MR Ultrasound PET Microscopy; do
  MODALITY=$m launchers/eval_3d_detector.sh   # Dr.SAM3-D
  MODALITY=$m launchers/eval_3d.sh            # Dr.SAM3-T
done
python scripts/cvpr_3d_eval/summarize.py outputs/3d_eval/detector --output detector_volumes.csv
python scripts/cvpr_3d_eval/summarize.py outputs/3d_eval/tracker --output tracker_volumes.csv

# Parallel shards, e.g. 8 per modality on 8 GPUs:
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i MODALITY=CT SHARD_ID=$i NUM_SHARDS=8 launchers/eval_3d_detector.sh &
done; wait
```

Every official per-case prompt is run, including classes absent from a given volume; the reference
is used only for scoring. Semantic volumes report DSC and NSD (2 mm), instance volumes report F1 and
DSC-TP (Hungarian matching at IoU >= 0.5 on 3D connected components), following the official
evaluator; `summarize.py` prints volume means per modality (2,143 scored volumes in total).
Dr.SAM3-T applies cross-view label voting to semantic CT and MR volumes and also reports the
axial-only values (`VOTING=0` skips voting). Each run needs a new or empty output directory. A full
Dr.SAM3-D run takes under an hour on 8 GPUs; Dr.SAM3-T takes several hours, and voting roughly
triples the CT and MR time.

See [docs/evaluation.md](docs/evaluation.md) for the assembly rule, output files, the
submission-format predictor and the latency benchmark.

## External benchmarks

The paper evaluates frozen models on RAOS-Real (CT, 93 cases that are not WORD scans), LiQA (MR)
and QUADRA-HC (PET). These datasets are not redistributed here; obtain them from their providers.
`scripts/data_prep/prepare_<dataset>_3d_eval.py` converts a dataset from an explicit case manifest
(including the paper's intensity conversion, e.g. the W400/L40 CT window),
`scripts/run_model_suite.py` runs Dr.SAM3-D/T on it and `scripts/analysis/score_external.py`
scores predictions from any method, per case and per class. See
[docs/external_benchmarks.md](docs/external_benchmarks.md).

## Training

Training follows a detector-then-tracker schedule on 8 GPUs (A100 80 GB in the paper). After
downloading the training volumes (see [docs/training.md](docs/training.md)):

```bash
python scripts/data_prep/prepare_cvpr_biosegfm_detector_data.py \
  --cvpr-root data/CVPR-BiomedSegFM_data --output-dir data/detector_2d_coco
python scripts/data_prep/prepare_cvpr_biosegfm_tracker_data.py \
  --cvpr-root data/CVPR-BiomedSegFM_data --output-dir tracker_data
launchers/train_detector.sh   # detector, 10 epochs
launchers/train_tracker.sh    # tracker on adjacent-slice clips, detector frozen
```

[docs/training.md](docs/training.md) describes the data formats, preparation, configurations and
how to train on a new dataset.

## Repository layout

```text
drsam3/                 assembly, cross-view label voting, metrics, inference adapters, external-benchmark tools
sam3/                   SAM3 model and training code with the Dr.SAM3 changes
  train/configs/BiomedSeg2d/   detector and tracker training configs
scripts/
  predict.py            segment your own volumes
  check_env.py          check packages, checkpoints and GPU
  cvpr_3d_eval/         MedSegFM 3D evaluation (detector, tracker), summary and submission predictor
  cvpr_2d_eval/         2D detector evaluation
  data_prep/            detector/tracker training data and external-benchmark converters
  run_model_suite.py    run Dr.SAM3 on a prepared external benchmark
  analysis/             external scoring, paired bootstrap, qualitative figures
  bench/                inference latency benchmark
launchers/              shell entry points for evaluation and training
configs/external/       model configuration example and the RAOS-Real case list for the external benchmarks
tests/                  CPU unit tests
```

## Questions and issues

Please open an issue on this repository. Dr. SAM3 is a research prototype and is not intended for
clinical use.

## Acknowledgements

This work builds on [SAM3](https://github.com/facebookresearch/sam3). Training and in-distribution
evaluation use the data of the [CVPR 2025 BiomedSegFM challenge](https://huggingface.co/datasets/junma/CVPR-BiomedSegFM),
and the metrics follow its [official evaluation code](https://github.com/JunMa11/CVPR-MedSegFMCompetition).

## License

The code and the Dr.SAM3 model weights are released under the [SAM License](LICENSE), except the
third-party files listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The MedSegFM data are
distributed by their providers under CC BY-NC-SA 4.0; the other datasets have their own terms.
