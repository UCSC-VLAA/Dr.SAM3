#!/usr/bin/env python3
"""Segment 3D volumes with Dr.SAM3-D (detector) or Dr.SAM3-T (detector + tracker).

One NIfTI volume:

    python scripts/predict.py --image ct.nii.gz --modality CT \\
        --prompts liver spleen "left kidney" --output ct_seg.nii.gz

writes a label map with value i for the i-th prompt (or, with --instance and a single
prompt, one value per connected component), on the same grid and affine as the input.
With --backend tracker (Dr.SAM3-T), voxels claimed by several prompts of a CT, MR or PET
volume are re-decided by cross-view label voting: two extra passes along the coronal and
sagittal axes (the three passes take about 2.8 times the axial compute; --no-voting runs
the axial pass only).
The volume is reoriented to the closest canonical (RAS) orientation, as the MedSegFM
data were, and sliced along its superior-inferior axis; the result is mapped back to
the input orientation. MedSegFM images have intensities in [0, 255]; for raw CT in
Hounsfield units pass a window, e.g. --window -160 240 (abdominal soft tissue).

A directory of prepared cases (--input-dir/--output-dir): every ``*.npz`` file holds

    imgs               (Z, H, W) numeric volume, axial slices first
    spacing            (3,) voxel spacing (optional)
    text_prompts_json  JSON string such as {"1": "liver", "2": "spleen", "instance_label": 0}

and its modality is taken from the file name (e.g. ``CT_case001.npz``). Each output
``*.npz`` holds ``segs`` with the prompt IDs. The spacing is read as (z, y, x), the order
written by scripts/data_prep; MedSegFM NPZs store (x, y, z) (--spacing-order xyz).
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drsam3.inference import predict_directory

MODALITIES = ("CT", "MR", "PET", "US", "Microscopy")
REPO_ROOT = Path(__file__).resolve().parents[1]


def predict_nifti(args, run):
    """Convert one NIfTI volume to a prepared case, run the model and write a NIfTI label map."""
    import nibabel as nib

    image = nib.load(args.image)
    if args.instance and len(args.prompts) != 1:
        raise SystemExit("--instance takes exactly one prompt")
    if len(image.shape) == 4 and image.shape[3] == 1:
        image = image.slicer[..., 0]
    if len(image.shape) != 3:
        raise SystemExit(f"Expected a 3D image, got shape {image.shape}")
    work = nib.as_closest_canonical(image) if args.reorient else image
    data = np.asanyarray(work.dataobj).astype(np.float32)
    if args.window:
        low, high = args.window
        data = (np.clip(data, low, high) - low) / (high - low) * 255
    volume = np.ascontiguousarray(data.transpose(2, 1, 0))  # (Z, Y, X): slices along the third axis
    spacing = np.asarray(work.header.get_zooms()[:3], dtype=np.float32)[::-1]
    prompts = {str(i): text for i, text in enumerate(args.prompts, start=1)}
    prompts["instance_label"] = int(args.instance)
    with tempfile.TemporaryDirectory(prefix="drsam3_") as tmp:
        inputs, outputs = Path(tmp, "inputs"), Path(tmp, "outputs")
        inputs.mkdir()
        np.savez(inputs / f"{args.modality}_case.npz", imgs=volume, spacing=spacing,
                 text_prompts_json=json.dumps(prompts))
        run(inputs, outputs)
        with np.load(outputs / f"{args.modality}_case.npz") as result:
            segs = result["segs"]
    labels = segs.transpose(2, 1, 0)
    if args.reorient:  # back to the input orientation and voxel grid
        to_input = nib.orientations.ornt_transform(nib.io_orientation(work.affine), nib.io_orientation(image.affine))
        labels = nib.orientations.apply_orientation(labels, to_input)
    labels = np.ascontiguousarray(labels.astype(np.uint8 if labels.max(initial=0) < 256 else np.int32))
    header = image.header.copy()
    header.set_data_dtype(labels.dtype)
    header.set_slope_inter(1, 0)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(labels, image.affine, header), args.output)
    if args.instance:
        print(f"Wrote {args.output}: {int(labels.max())} instances of '{args.prompts[0]}'")
    else:
        found = set(np.unique(labels).tolist())
        print(f"Wrote {args.output}")
        word = f"{args.modality} " if getattr(args, "modality_prefix", True) else ""
        for i, text in enumerate(args.prompts, start=1):
            print(f"  {i}: {word}{text}" + ("" if i in found else "  (not found)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("detector", "tracker"), default="detector",
                        help="detector: Dr.SAM3-D (default); tracker: Dr.SAM3-T")
    single = parser.add_argument_group("one NIfTI volume")
    single.add_argument("--image", help="Input .nii or .nii.gz")
    single.add_argument("--modality", choices=MODALITIES, help="Imaging modality of --image")
    single.add_argument("--prompts", nargs="+", help="Class names, e.g. liver spleen \"left kidney\"")
    single.add_argument("--output", help="Output .nii.gz label map")
    single.add_argument("--instance", action="store_true",
                        help="Label each connected component of a single prompt separately (e.g. lesions)")
    single.add_argument("--window", nargs=2, type=float, metavar=("LOW", "HIGH"),
                        help="Clip intensities to [LOW, HIGH] and rescale to [0, 255] (e.g. -160 240 for raw CT)")
    single.add_argument("--no-reorient", dest="reorient", action="store_false",
                        help="Keep the file's voxel order instead of reorienting to canonical RAS")
    batch = parser.add_argument_group("a directory of prepared .npz cases")
    batch.add_argument("--input-dir")
    batch.add_argument("--output-dir", help="New or empty directory")
    parser.add_argument("--detector-checkpoint", default=str(REPO_ROOT / "checkpoints/drsam3_detector.pt"))
    parser.add_argument("--tracker-checkpoint", default=str(REPO_ROOT / "checkpoints/drsam3_tracker.pt"))
    parser.add_argument("--sam3-checkpoint", default=str(REPO_ROOT / "checkpoints/sam3.pt"),
                        help="Base SAM3 weights (tracker backend only)")
    parser.add_argument("--batch-size", type=int, default=8, help="Detector slices per batch")
    parser.add_argument("--assembly-mode", choices=("confidence", "overwrite"), default="confidence")
    parser.add_argument("--no-voting", dest="voting", action="store_false",
                        help="Tracker only: skip cross-view label voting (axial pass only)")
    parser.add_argument("--no-modality-prefix", dest="modality_prefix", action="store_false",
                        help="Pass the prompts without the modality word (e.g. 'liver' instead of 'CT liver')")
    parser.add_argument("--spacing-order", choices=("zyx", "xyz"), default="zyx",
                        help="Order of the spacing stored in --input-dir NPZs (MedSegFM: xyz)")
    args = parser.parse_args()

    tracker = args.backend == "tracker"
    needed = [args.detector_checkpoint] + ([args.tracker_checkpoint, args.sam3_checkpoint] if tracker else [])
    missing = [path for path in needed if not Path(path).is_file()]
    if missing:
        parser.error("checkpoint not found: " + ", ".join(missing) + " (see 'Model weights' in the README)")

    def run(input_dir, output_dir):
        return predict_directory(
            args.backend, input_dir, output_dir,
            detector_checkpoint=args.detector_checkpoint,
            tracker_checkpoint=args.tracker_checkpoint if tracker else None,
            batch_size=args.batch_size, assembly_mode=args.assembly_mode,
            base_checkpoint=args.sam3_checkpoint if tracker else None,
            voting=tracker and args.voting and args.assembly_mode == "confidence",
            modality_prefix=args.modality_prefix, spacing_order=args.spacing_order,
        )

    if args.image:
        missing = [name for name in ("modality", "prompts", "output") if not getattr(args, name)]
        if missing:
            parser.error("--image needs " + ", ".join(f"--{name}" for name in missing))
        predict_nifti(args, run)
    elif args.input_dir and args.output_dir:
        print(f"Wrote {run(args.input_dir, args.output_dir)} predictions to {args.output_dir}")
    else:
        parser.error("use --image/--modality/--prompts/--output, or --input-dir/--output-dir")


if __name__ == "__main__":
    main()
