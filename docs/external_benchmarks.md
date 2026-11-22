# External benchmarks

The paper evaluates frozen models, without fine-tuning on the target data, on three datasets that
are not part of the MedSegFM training data. The datasets are not redistributed here; obtain them
from their providers and follow their terms.

| Dataset | Modality | Cohort used in the paper | Prompts given to Dr.SAM3 | Intensity conversion (`normalization`) |
| --- | --- | --- | --- | --- |
| RAOS-Real | CT | 93 cases that are not WORD scans ([list](../configs/external/raos_word_free_93.txt)), 12 organs (57-93 cases per organ) | `CT <organ>` with the RAOS organ names, for the organs annotated in the case | W400/L40 window: `{"method": "uint8_window", "low": -160, "high": 240}` |
| LiQA | MR | 30 hepatobiliary-phase (GE D4) liver volumes from the training release | `MR Liver` | `{"method": "uint8_percentile", "lower": 0.5, "upper": 99.5, "voxels": "nonzero"}` |
| QUADRA-HC | PET | 48 subjects x test/retest = 96 volumes, 4 organs | organ name only: `Liver`, `Left kidney`, `Right kidney`, `Urinary bladder` | `{"method": "uint8_percentile", "lower": 0.5, "upper": 99.5, "scope": "slice"}` |

- **RAOS-Real.** The 12 organs are liver (1), spleen (2), left kidney (3), right kidney (4), stomach
  (5), gallbladder (6), esophagus (7), pancreas (8), duodenum (9), colon (10), intestine (11) and
  bladder (15), prompted with the RAOS names (`Liver`, ..., `Intestine`, `Bladder`). The 93 cases
  are `CancerImages(Set1)/imagesVal`, `AfterSurgery(Set2)/imagesTs` and `MissingOrgans(Set3)/imagesTs`
  minus the scans listed in the dataset's `overlap_with_word.json` (WORD is a source of MedSegFM).
  The paper also reports two further conversions of the same cases: the clipping range of the RAOS
  authors' nnU-Net (`{"method": "uint8_window", "low": -951, "high": 764.65}`) and a per-volume
  0.5-99.5 percentile stretch (`{"method": "uint8_percentile", "lower": 0.5, "upper": 99.5}`).
- **QUADRA-HC** references are automatic CT-derived (MOOSE) labels transferred to the PET grid, so
  its results are exploratory. The labels must be resampled to the PET grid beforehand (nearest
  neighbour through the NIfTI affines); the converter does not register or resample. Dr.SAM3 is
  prompted without the modality word: set `"modality_prefix": false` in the model parameters (or
  `--no-modality-prefix` for `scripts/predict.py`). The paper's 8-bit volumes were made from SUV
  volumes stored as float16; the same rule applied to float32 SUV changes about 0.4% of the voxels
  by one gray level.

All datasets use DSC and NSD with a 2 mm tolerance. For RAOS-Real and QUADRA-HC, write **one
manifest row per volume** whose prompts and `label_map` cover all of its organs (for RAOS, the
organs annotated in that case; `organ` is required for QUADRA-HC, use `"all"`). Dr.SAM3-T needs all
prompts of a volume together for cross-view label voting, which re-decides the voxels claimed by
more than one prompt (see [evaluation.md](evaluation.md#cross-view-label-voting-drsam3-t)). The
scorer then reports every organ in `per_class.csv` and the per-organ means with their unweighted
average (`class average`, the number in the paper) in `class_aggregate.csv`. The paper's Dr.SAM3-D
numbers score each prompt's own mask, overlaps included; one row per volume and organ (a single
prompt and a `label_map` with only that organ, e.g. `{"6": 1}`) reproduces this exactly, and the
per-organ means are then in `aggregate.csv`. The modality word (`CT`, `MR`, `PET`) is added to each
prompt unless `modality_prefix` is false.

`prepare_cetus_3d_eval.py` additionally converts CETUS (3D echocardiography); CETUS is not part of
the paper's evaluation.

The workflow is: convert each dataset from an explicit manifest, run Dr.SAM3-D/T with the model
suite, and score the predictions (from Dr.SAM3 or any other method) with the same scorer.

## 1. Convert a dataset

```bash
python scripts/data_prep/prepare_liqa_3d_eval.py --manifest cases.json --output-dir prepared/liqa
```

The converters read the cases listed in a JSON or CSV manifest; they do not search raw folders,
download data, register or resample labels, or derive prompts from the labels. Paths resolve
relative to the manifest. A minimal LiQA manifest:

```json
{
  "dataset": "liqa",
  "defaults": {
    "axes": "XYZ",
    "spacing_unit": "mm",
    "prompts": {"1": "Liver", "instance_label": 0},
    "normalization": {"method": "uint8_percentile", "lower": 0.5, "upper": 99.5, "voxels": "nonzero"}
  },
  "cases": [
    {
      "case_id": "GE_D4_001",
      "subject_id": "patient001",
      "image_path": "raw/image001.nii.gz",
      "label_path": "raw/label001.nii.gz"
    }
  ]
}
```

Required fields are `case_id`, `image_path`, `label_path`, `axes`, `spacing_unit` and `prompts`;
`spacing` is required when the file does not store it. `.npy`, `.npz` and NIfTI (`.nii`, `.nii.gz`,
needs `nibabel`) inputs are supported; pickled objects are refused.

- `axes` names the three index axes of the source array as a permutation of `XYZ`. Outputs are
  always `ZYX` (axial slices first); transposition does not change world positions.
- `image_key` / `label_key`: NPZ keys (default `imgs` / `gts`).
- `label_axes`, `label_spacing`, `label_spacing_unit`: reference geometry when it differs from the
  image. Shapes, spacings and affines (from NIfTI or NPZ `affine`, or `image_affine` /
  `label_affine`) must agree; sheared grids are refused.
- `allow_header_unit_override`: acknowledge a file whose stored unit is wrong (needed for CETUS).
- `subject_id`, `session`, `organ`: grouping metadata (required for QUADRA_HC).
- `surface_tolerance` (default 2, in mm).
- `normalization`: default `"none"`. Image-only conversion to uint8: a window
  `{"method": "uint8_window", "low": -160, "high": 240}`, or percentile scaling
  `{"method": "uint8_percentile", "lower": 0.5, "upper": 99.5}` with optional `"scope": "slice"`
  (per output-Z slice instead of per volume) or `"voxels": "nonzero"` (percentiles of the nonzero
  voxels). Values are truncated to integers after scaling.
- `label_map`: source-to-target label IDs, e.g. `{"5": 1}`; unlisted IDs become background.

Dataset-specific rules:

- **CETUS** headers declare millimetres but store metre-scale spacing (about `0.0005763`). Set
  `"spacing_unit": "m"` and `"allow_header_unit_override": true`; the prepared spacing (about
  0.58 mm) must lie between 0.1 and 5 mm.
- **QUADRA_HC** needs `subject_id`, `session` (`test`/`retest`), `organ` and
  `"labels_pre_aligned": true`: the CT-derived labels must already be on the PET grid. Bootstrap
  clusters keep both sessions of a subject together. With MOOSE organ IDs, e.g.
  `"label_map": {"8": 1, "6": 2, "7": 3, "3": 4}` and
  `"prompts": {"1": "Liver", "2": "Left kidney", "3": "Right kidney", "4": "Urinary bladder", "instance_label": 0}`.
- **RAOS-Real**: list the cases, prompts and `label_map` explicitly, e.g.
  `"prompts": {"1": "Liver", "2": "Spleen", ..., "15": "Bladder", "instance_label": 0}` restricted to
  the organs annotated in the case, and a `label_map` that keeps those IDs.

The output directory contains `inputs/<modality>/<case_id>.npz` (image, spacing and JSON prompts,
no labels), `labels/<case_id>.npz`, `prepared_manifest.csv`, `conversion_manifest.csv` (source
hashes and geometry), `suite_config.json` and `provenance.json`. Conversion is staged: a failed case
publishes no partial output, and an existing output is replaced only with `--overwrite`.
Differences from the paper's case counts are printed as warnings.

## 2. Run Dr.SAM3

```bash
cp configs/external/models.example.json configs/external/models.local.json   # adjust paths
export SAM3_CHECKPOINT_PATH=checkpoints/sam3.pt                              # for the tracker
python scripts/run_model_suite.py --suite prepared/liqa/suite_config.json \
  --models configs/external/models.local.json --output-dir outputs/liqa --dry-run
python scripts/run_model_suite.py --suite prepared/liqa/suite_config.json \
  --models configs/external/models.local.json --output-dir outputs/liqa
```

`--dry-run` checks the configuration and files without loading a model; `--model <name>` selects
models. Model `parameters` may also set `"voting"` (`null` = on for the tracker, as in the paper;
`false` for the axial pass only) and `"modality_prefix"` (`false` for QUADRA-HC). Checkpoint hashes are recorded and compared with `checkpoint_sha256` in the models file. Each model
writes its predictions, per-case and aggregate scores, and provenance (input and checkpoint
hashes) under `outputs/liqa/models/<name>/`. Other methods are compared by adding their own
predictions with `"backend": "predictions"`: one `<case_id>.npz` with an integer `segs` array on the
prepared grid per case. Missing or malformed predictions are reported as failures, never filled in.

## 3. Score predictions

```bash
python scripts/analysis/score_external.py --manifest prepared/liqa/prepared_manifest.csv \
  --predictions path/to/predictions --model my_method --output-dir outputs/my_method_scores
```

This writes `per_case.csv` and `aggregate.csv` (DSC, NSD and, for instance references, F1 and
DSC-TP) without loading a model, and for multi-class semantic cases `per_class.csv` and
`class_aggregate.csv`. Paired confidence intervals between two models:

```bash
python scripts/analysis/paired_bootstrap.py --left outputs/a/per_case.csv --right outputs/b/per_case.csv \
  --metric dice --id-column case_id --output-dir outputs/bootstrap
```

Use `--cluster-column subject_id` for QUADRA_HC.

## Qualitative figures

```bash
python scripts/analysis/make_qualitative_report.py \
  --manifest prepared/liqa/prepared_manifest.csv \
  --predictions outputs/liqa/models/drsam3_detector/predictions \
  --model drsam3_detector --case-ids GE_D4_001 --output-dir outputs/qualitative
```

This renders the selected cases (middle slice by default) into an HTML page.
