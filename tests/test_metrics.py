import subprocess
import sys

import numpy as np
import pytest
from scipy import ndimage

from drsam3 import surface_dice
from drsam3.metrics import (foreground_metrics, instance_metrics, load_numeric_volume, physical_protocol,
                            semantic_metrics, validate_label_volume)


def test_identical_semantic_and_empty_prediction():
    gt = np.zeros((5, 6, 7), dtype=np.uint16)
    gt[1:4, 1:3, 1:4] = 300
    gt[1:4, 4:5, 3:6] = 800
    perfect = semantic_metrics(gt, gt, (3, 1, 0.5), 2)
    assert perfect["dice"] == perfect["nsd"] == 1
    assert perfect["n_classes"] == 2
    missed = semantic_metrics(gt, np.zeros_like(gt), (3, 1, 0.5), 2)
    assert missed["dice"] == missed["nsd"] == 0


def test_area_weighted_nsd_anisotropic_not_voxel_boundary_count():
    gt = np.zeros((7, 8, 9), dtype=np.uint8)
    gt[1:6, 1:7, 1:8] = 1
    pred = gt.copy()
    pred[1:6, 1:4, 1:4] = 0
    spacing, tolerance = (4.0, 1.0, 0.25), 0.5
    scores = semantic_metrics(gt, pred, spacing, tolerance)
    distances = surface_dice.compute_surface_distances(gt.astype(bool), pred.astype(bool), spacing)
    expected = surface_dice.compute_surface_dice_at_tolerance(distances, tolerance)
    assert scores["nsd"] == pytest.approx(expected)
    gt_surface = gt.astype(bool) ^ ndimage.binary_erosion(gt.astype(bool))
    pred_surface = pred.astype(bool) ^ ndimage.binary_erosion(pred.astype(bool))
    gt_dist = ndimage.distance_transform_edt(~gt_surface, sampling=spacing)
    pred_dist = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)
    voxel_count = ((gt_dist[pred_surface] <= tolerance).sum()
                   + (pred_dist[gt_surface] <= tolerance).sum()) / (gt_surface.sum() + pred_surface.sum())
    assert abs(scores["nsd"] - voxel_count) > 0.005
    assert scores["nsd"] != pytest.approx(semantic_metrics(gt, pred, (1, 1, 1), tolerance)["nsd"])


def test_class_macro_includes_missing_prediction_class():
    gt = np.zeros((4, 4, 4), dtype=np.uint8)
    gt[1, 1, 1] = 1
    gt[2, 2, 2] = 2
    pred = gt.copy()
    pred[pred == 2] = 0
    scores = semantic_metrics(gt, pred, (1, 1, 1), 2)
    assert scores["dice"] == scores["nsd"] == 0.5


def test_empty_ground_truth_has_no_semantic_macro():
    empty = np.zeros((3, 3, 3), dtype=np.uint8)
    scores = semantic_metrics(empty, empty, (1, 1, 1), 2)
    assert np.isnan(scores["dice"]) and np.isnan(scores["nsd"])
    assert scores["n_classes"] == 0


def test_instance_hungarian_false_positive_and_no_ground_truth():
    gt = np.zeros((6, 6, 6), dtype=np.uint16)
    gt[1:3, 1:3, 1:3] = 10
    pred = gt.copy()
    pred[4:5, 4:5, 4:5] = 700
    score = instance_metrics(gt, pred)
    assert score["tp"] == 1 and score["fp"] == 1 and score["fn"] == 0
    assert score["instance_f1"] == pytest.approx(2 / 3)
    assert score["dsc_tp"] == 1
    no_gt = instance_metrics(np.zeros_like(gt), pred)
    assert no_gt["instance_f1"] == no_gt["dsc_tp"] == 0
    assert no_gt["fp"] == 2


def test_more_than_255_connected_components_and_high_label_ids():
    gt = np.zeros((11, 11, 11), dtype=np.uint32)
    gt[::2, ::2, ::2] = 1
    score = instance_metrics(gt, gt)
    assert score["n_instances"] == 216
    # 7^3 isolated objects would wrap if their IDs were narrowed to uint8.
    many = np.zeros((13, 13, 13), dtype=np.uint32)
    many[::2, ::2, ::2] = 1
    score = instance_metrics(many, many)
    assert score["n_instances"] == 343
    assert score["instance_f1"] == score["dsc_tp"] == 1
    labels = np.zeros((3, 3, 3), dtype=np.uint64)
    labels[0, 0, 0], labels[2, 2, 2] = 2**63 + 2, 2**63 + 3
    assert instance_metrics(labels, labels)["n_instances"] == 2


def test_six_connectivity_does_not_join_diagonal_objects():
    binary = np.zeros((3, 3, 3), dtype=np.uint8)
    binary[0, 0, 0] = binary[1, 1, 1] = 1
    assert instance_metrics(binary, binary)["n_instances"] == 2


def test_one_explicit_disconnected_instance_is_not_split_into_components():
    gt = np.zeros((3, 3, 3), dtype=np.uint16)
    gt[0, 0, 0] = gt[2, 2, 2] = 300
    pred = np.zeros_like(gt)
    pred[0, 0, 0], pred[2, 2, 2] = 10, 20
    score = instance_metrics(gt, pred)
    assert score["n_instances"] == 1 and score["n_pred_instances"] == 2
    assert score["instance_f1"] == pytest.approx(2 / 3)
    assert score["dsc_tp"] == pytest.approx(2 / 3)
    assert foreground_metrics(gt, pred, (2, 1, 1), 2)["dice"] == 1
    binary_gt = (gt > 0).astype(np.uint8)
    assert instance_metrics(binary_gt, pred)["n_instances"] == 2


@pytest.mark.parametrize("has_gt,has_pred,expected", [
    (False, False, 1), (False, True, 0), (True, False, 0),
])
def test_instance_foreground_empty_mask_convention(has_gt, has_pred, expected):
    gt = np.zeros((3, 3, 3), dtype=np.uint16)
    pred = np.zeros_like(gt)
    if has_gt:
        gt[1, 1, 1] = 300
    if has_pred:
        pred[1, 1, 1] = 800
    metrics = foreground_metrics(gt, pred, (1, 1, 1), 2)
    assert metrics["dice"] == metrics["nsd"] == expected


def test_instance_threshold_includes_exact_half_iou():
    gt = np.zeros((3, 3, 3), dtype=np.uint8)
    gt[1, 1, 1:3] = 1
    pred = np.zeros_like(gt)
    pred[1, 1, 1] = 1
    score = instance_metrics(gt, pred)
    assert score["tp"] == 1 and score["instance_f1"] == 1
    assert score["dsc_tp"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("invalid", [
    np.zeros((3, 3)), np.array([[[np.nan]]]), np.array([[[0.5]]]),
    np.array([[[-1]]]), np.array([[["1"]]]),
])
def test_invalid_labels_rejected(invalid):
    with pytest.raises(ValueError):
        validate_label_volume(invalid)


def test_object_archive_is_never_unpickled(tmp_path):
    path = tmp_path / "unsafe.npz"
    np.savez(path, segs=np.array({"arbitrary": "object"}, dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_numeric_volume(path, ("segs",))


def test_physical_units_required_and_must_match():
    row = {"spacing_z": 2, "spacing_y": 1, "spacing_x": 1, "spacing_unit": "um",
           "surface_tolerance": 2, "surface_tolerance_unit": "um"}
    assert physical_protocol(row) == ((2, 1, 1), 2, "um")
    row["surface_tolerance_unit"] = "mm"
    with pytest.raises(ValueError, match="units must match"):
        physical_protocol(row)
    del row["surface_tolerance_unit"]
    with pytest.raises(ValueError, match="explicitly"):
        physical_protocol(row)


def test_metrics_import_does_not_import_torch():
    subprocess.run([sys.executable, "-c", "import sys; import drsam3.metrics; assert 'torch' not in sys.modules"],
                   check=True, capture_output=True, text=True)
