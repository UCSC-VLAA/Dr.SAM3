"""CPU tests for prediction inputs, score artifacts, reassembly and output post-processing."""

import json

import numpy as np
import pytest

from drsam3.assembly import DETECTOR_SCORE_POLICY, file_sha256, load_scored_mask, save_scored_mask
from drsam3.inference import _label_detector_instances
from drsam3.io import load_prediction_input, reassemble
from drsam3.suite import _data_provenance


def _write(path, imgs, prompts):
    np.savez(path, imgs=imgs, spacing=np.ones(3), text_prompts_json=np.asarray(json.dumps(prompts)))


def test_raw_prompts_and_nonfinite_voxels(tmp_path):
    path = tmp_path / "CT_case.npz"
    imgs = np.ones((2, 3, 3), np.float32)
    imgs[0, 0, 0] = np.nan
    _write(path, imgs, {"1": "Liver", "instance_label": 0})
    _, raw, _ = load_prediction_input(path, prefix=False)
    _, prefixed, _ = load_prediction_input(path)
    assert raw["1"] == "Liver"
    assert prefixed["1"] == "CT Liver"


def test_suite_rejects_case_id_stem_mismatch_before_inference(tmp_path):
    inputs, labels = tmp_path / "inputs", tmp_path / "labels"
    inputs.mkdir()
    labels.mkdir()
    _write(inputs / "CT_liver_001_0000.npz", np.ones((2, 3, 3), np.float32), {"1": "Liver", "instance_label": 0})
    np.save(labels / "liver_001.npy", np.zeros((2, 3, 3), np.uint8))
    context = {"input_dir": inputs, "manifest": tmp_path / "manifest.json",
               "cases": [{"case_id": "liver_001", "image_path": "inputs/CT_liver_001_0000.npz",
                          "label_path": "labels/liver_001.npy"}]}
    with pytest.raises(ValueError, match="must equal case_id"):
        _data_provenance(context)


def test_slab_score_artifact_roundtrip(tmp_path):
    mask = np.zeros((8, 4, 4), bool)
    mask[2:5, 1:3, 1:3] = True
    scores = np.where(mask, 0.75, 0).astype(np.float32)
    save_scored_mask(tmp_path / "slab.npz", mask, scores, 7)
    label, loaded_mask, loaded_scores = load_scored_mask(tmp_path / "slab.npz")
    assert label == 7
    np.testing.assert_array_equal(loaded_mask, mask)
    np.testing.assert_array_equal(loaded_scores, scores)
    with pytest.raises(ValueError, match="finite probabilities"):
        save_scored_mask(tmp_path / "bad.npz", mask, np.full(mask.shape, 1.5, np.float32), 7)


def test_reassembly_treats_missing_slabs_as_no_detection(tmp_path):
    """Detector score files skip slabs without detections; reassembly must not require them."""
    mask = np.zeros((2, 3, 3), bool)
    mask[:, 1, 1] = True
    scores = np.where(mask, 0.8, 0).astype(np.float32)
    digest = save_scored_mask(tmp_path / "label_1_z4.npz", mask, scores, 1, policy=DETECTOR_SCORE_POLICY)
    manifest = {"schema_version": 1, "case_id": "case", "shape": [8, 3, 3], "score_policy": DETECTOR_SCORE_POLICY,
                "assembly_mode": "confidence", "labels": [1, 2],
                "records": [{"label_id": 1, "z_start": 4, "path": "label_1_z4.npz", "sha256": digest}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    seg = reassemble(tmp_path / "manifest.json")
    expected = np.zeros((8, 3, 3), np.int32)
    expected[4:6, 1, 1] = 1
    np.testing.assert_array_equal(seg, expected)
    assert file_sha256(tmp_path / "label_1_z4.npz") == digest
    manifest["records"] = []  # no class detected anywhere
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert not reassemble(tmp_path / "manifest.json").any()


def test_detector_instance_output_gets_component_ids(tmp_path):
    case = tmp_path / "CT_case.npz"
    _write(case, np.zeros((3, 4, 4), np.float32), {"1": "lesion", "instance_label": 1})
    segs = np.zeros((3, 4, 4), np.uint8)
    segs[0, 0, 0] = segs[2, 3, 3] = 1
    np.savez(tmp_path / "out.npz", segs=segs)
    _label_detector_instances(case, tmp_path / "out.npz")
    with np.load(tmp_path / "out.npz") as z:
        assert sorted(np.unique(z["segs"]).tolist()) == [0, 1, 2]
    semantic = tmp_path / "MR_case.npz"
    _write(semantic, np.zeros((3, 4, 4), np.float32), {"1": "liver", "instance_label": 0})
    np.savez(tmp_path / "sem.npz", segs=segs)
    _label_detector_instances(semantic, tmp_path / "sem.npz")
    with np.load(tmp_path / "sem.npz") as z:
        np.testing.assert_array_equal(z["segs"], segs)


def test_tracker_slice_normalization_ignores_nonfinite_voxels():
    from scripts.cvpr_3d_eval.pipeline import normalize_slice
    slice2d = np.arange(16, dtype=np.float32).reshape(4, 4)
    slice2d[0, 0] = np.nan
    slice2d[0, 1] = np.inf
    out = normalize_slice(slice2d)
    assert out.dtype == np.uint8 and out.max() == 255 and out[0, 0] == 0
