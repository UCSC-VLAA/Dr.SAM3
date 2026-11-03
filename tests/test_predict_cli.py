"""scripts/predict.py NIfTI mode with a fake model run."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from scripts.predict import predict_nifti  # noqa: E402


def test_nifti_roundtrip_keeps_grid_and_maps_prompts(tmp_path):
    data = np.random.default_rng(0).normal(size=(5, 6, 7)).astype(np.float32)  # (X, Y, Z)
    affine = np.diag([0.8, 0.9, 2.5, 1.0])
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "ct.nii.gz")
    seen = {}

    def fake_run(inputs, outputs):
        case = inputs / "CT_case.npz"
        with np.load(case) as z:
            seen["shape"] = z["imgs"].shape
            seen["spacing"] = z["spacing"].tolist()
            seen["prompts"] = json.loads(str(z["text_prompts_json"]))
        outputs.mkdir()
        segs = np.zeros(seen["shape"], np.uint8)
        segs[1, 2, 3] = 2  # (z, y, x)
        np.savez(outputs / "CT_case.npz", segs=segs)

    args = SimpleNamespace(image=str(tmp_path / "ct.nii.gz"), modality="CT", prompts=["liver", "left kidney"],
                           output=str(tmp_path / "out/seg.nii.gz"), instance=False, reorient=True, window=None)
    predict_nifti(args, fake_run)
    assert seen["shape"] == (7, 6, 5)
    assert seen["spacing"] == pytest.approx([2.5, 0.9, 0.8])
    assert seen["prompts"] == {"1": "liver", "2": "left kidney", "instance_label": 0}
    out = nib.load(tmp_path / "out/seg.nii.gz")
    np.testing.assert_allclose(out.affine, affine)
    labels = np.asarray(out.dataobj)
    assert labels.shape == (5, 6, 7) and labels.dtype == np.uint8
    assert labels[3, 2, 1] == 2 and labels.sum() == 2


def test_instance_mode_needs_one_prompt(tmp_path):
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), tmp_path / "x.nii.gz")
    args = SimpleNamespace(image=str(tmp_path / "x.nii.gz"), modality="MR", prompts=["a", "b"],
                           output=str(tmp_path / "y.nii.gz"), instance=True, reorient=True, window=None)
    with pytest.raises(SystemExit, match="exactly one prompt"):
        predict_nifti(args, lambda *a: None)


def test_reorientation_and_window_are_undone_on_output(tmp_path):
    data = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6) - 1000  # raw "HU"
    affine = np.diag([-1.0, 1.0, 2.0, 1.0])  # x axis flipped (LAS); canonical is RAS
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "las.nii.gz")
    seen = {}

    def fake_run(inputs, outputs):
        with np.load(inputs / "CT_case.npz") as z:
            seen["imgs"] = z["imgs"]
        outputs.mkdir()
        segs = np.zeros(seen["imgs"].shape, np.uint8)
        segs[0, 0, 0] = 1  # canonical (z, y, x) = (0, 0, 0)
        np.savez(outputs / "CT_case.npz", segs=segs)

    args = SimpleNamespace(image=str(tmp_path / "las.nii.gz"), modality="CT", prompts=["liver"],
                           output=str(tmp_path / "seg.nii.gz"), instance=False, reorient=True, window=(-1000.0, -900.0))
    predict_nifti(args, fake_run)
    assert seen["imgs"].min() == 0 and seen["imgs"].max() == 255
    # canonical x index 0 is the last x index of the LAS file
    np.testing.assert_allclose(seen["imgs"][0, 0, 0], (np.clip(data[3, 0, 0], -1000, -900) + 1000) / 100 * 255)
    labels = np.asarray(nib.load(tmp_path / "seg.nii.gz").dataobj)
    assert labels.shape == data.shape and labels[3, 0, 0] == 1 and labels.sum() == 1
