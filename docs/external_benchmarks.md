# External benchmarks

The paper evaluates frozen models on four datasets that are not part of the MedSegFM training data.
The datasets are not redistributed here; obtain them from their providers and follow their terms.

| Dataset | Modality | Cohort used in the paper | Prompt(s) | Converter |
| --- | --- | --- | --- | --- |
| RAOS-Real | CT | 126 cases, 12 abdominal organs (86-126 cases per organ) | organ names, e.g. `liver` | `prepare_raos_3d_eval.py` |
| LiQA | MR | 30 hepatobiliary-phase (GE D4) liver volumes from the training release | `liver` | `prepare_liqa_3d_eval.py` |
| CETUS | 3D ultrasound | 45 patients x end-diastole/end-systole = 90 volumes | `left ventricle` | `prepare_cetus_3d_eval.py` |
| QUADRA_HC | PET | 48 subjects x test/retest = 96 volumes, 5 organs | liver, spleen, left/right kidney, urinary bladder | `prepare_quadra_3d_eval.py` |

All four use DSC and NSD with a 2 mm tolerance. Multi-organ datasets (RAOS-Real, QUADRA_HC) are
converted with one manifest row per case and organ: set `organ`, a single prompt and a `label_map`
that keeps only that organ (e.g. `{"6": 1}`). Scores are then reported per organ in `aggregate.csv`;
the class average of the paper is the unweighted mean of the organ rows.
QUADRA_HC references are automatic CT-derived (MOOSE) labels transferred to PET, so its results are
exploratory. The modality prefix (`CT`, `MR`, `ultrasound`, `PET`) is added to each prompt.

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
    "prompts": {"1": "liver", "instance_label": 0}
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
- `normalization`: default `"none"`. Image-only percentile scaling, e.g.
  `{"method": "uint8_percentile", "lower": 0.5, "upper": 99.5, "scope": "slice"}`.
- `label_map`: source-to-target label IDs, e.g. `{"5": 1}`; unlisted IDs become background.

Dataset-specific rules:

- **CETUS** headers declare millimetres but store metre-scale spacing (about `0.0005763`). Set
  `"spacing_unit": "m"` and `"allow_header_unit_override": true`; the prepared spacing (about
  0.58 mm) must lie between 0.1 and 5 mm.
- **QUADRA_HC** needs `subject_id`, `session` (`test`/`retest`), `organ` and
  `"labels_pre_aligned": true`: the CT-derived labels must already be on the PET grid. Bootstrap
  clusters keep both sessions of a subject together.
- **RAOS-Real**: list the cases, prompts and `label_map` explicitly.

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
models. Checkpoint hashes are recorded and compared with `checkpoint_sha256` in the models file. Each model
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
DSC-TP) without loading a model. Paired confidence intervals between two models:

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
