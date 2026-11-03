"""Tests for the MedSegFM evaluation scripts."""

import numpy as np
import pytest

pytest.importorskip("torch", reason="The evaluation scripts import PyTorch")
pytest.importorskip("skimage")
from scripts.cvpr_3d_eval import eval as cvpr_eval  # noqa: E402


def _loop_overlap(x, y):
    x, y = x.ravel(), y.ravel()
    overlap = np.zeros((1 + x.max(), 1 + y.max()), dtype=np.uint64)
    for i in range(len(x)):
        overlap[x[i], y[i]] += 1
    return overlap


def test_vectorized_label_overlap_matches_loop():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(0, 7, (4, 5, 6)).astype(np.int32)
        y = rng.integers(0, 300, (4, 5, 6)).astype(np.int32)  # ids above uint8 range
        got = cvpr_eval._label_overlap(x, y)
        np.testing.assert_array_equal(got, _loop_overlap(x, y))
        assert got.dtype == np.uint64


def test_tracker_instances_are_3d_components_not_frame_positions():
    from types import SimpleNamespace
    from scripts.cvpr_3d_eval.pipeline import CVPR3DImagePipeline
    pipeline = CVPR3DImagePipeline.__new__(CVPR3DImagePipeline)
    pipeline.model, pipeline.temp_save_path = SimpleNamespace(), None
    def prepare(volume, normalize):
        pipeline.chunk1_path, pipeline.chunk2_path = "first", "second"
    pipeline.process_data = prepare
    a = np.zeros((4, 4), bool)
    a[0, 0] = True
    b = np.zeros((4, 4), bool)
    b[3, 3] = True
    # The object list order changes between frames, so painted list positions would
    # give each object two different values; the binary output does not.
    frames = {0: {"out_obj_ids": np.array([1, 2]), "out_binary_masks": np.stack([a, b]), "out_probs": np.array([.9, .8])},
              1: {"out_obj_ids": np.array([2, 1]), "out_binary_masks": np.stack([b, a]), "out_probs": np.array([.8, .9])}}
    pipeline.process_chunk = lambda *args: frames
    out = pipeline.process_3d(np.zeros((3, 4, 4)), "organ")["masks"]
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 1}
    _, n = cvpr_eval._connected_components_6(out > 0)
    assert n == 2  # one component per object


def test_absent_class_is_not_scored_per_annotation(tmp_path, monkeypatch):
    class FakePipeline:
        def __init__(self, **kwargs):
            pass
        def process_3d(self, volume, prompt, **kwargs):
            return {"masks": np.ones(volume.shape, np.uint8), "scores": np.full(volume.shape, 0.9, np.float32)}
    class FakeLoader:
        def __len__(self):
            return 1
        def get_item(self, index):
            gt = np.zeros((2, 2, 2), np.uint8)
            gt[0] = 1
            return {"volume": np.ones((2, 2, 2)), "modality": "CT",
                    "annotations": {"CT liver": (gt == 1).astype(np.uint8), "CT gallbladder": (gt == 2).astype(np.uint8)},
                    "annotation_labels": {"CT liver": 1, "CT gallbladder": 2}, "class_ids": [1, 2],
                    "instance_label": 0, "raw_masks": gt}, "case"
    monkeypatch.setattr(cvpr_eval, "CVPR3DImagePipeline", FakePipeline)
    assert cvpr_eval.evaluate(FakeLoader(), str(tmp_path / "out"), qual_per_modality=0) == []
    import csv
    rows = {r["text_prompt"]: r for r in csv.DictReader(open(tmp_path / "out/detailed_3d_results.csv"))}
    assert rows["CT gallbladder"]["dice"] == "" and rows["CT gallbladder"]["gt_present"] == "0"
    assert float(rows["CT liver"]["dice"]) > 0


def test_oom_case_is_rolled_back_from_per_annotation_metrics(tmp_path, monkeypatch):
    import csv
    import torch
    class FakePipeline:
        def __init__(self, **kwargs):
            pass
        def process_3d(self, volume, prompt, **kwargs):
            if prompt == "CT kidney":
                raise torch.cuda.OutOfMemoryError("test")
            return {"masks": np.ones(volume.shape, np.uint8), "scores": np.full(volume.shape, 0.9, np.float32)}
    class FakeLoader:
        def __len__(self):
            return 2
        def get_item(self, index):
            gt = np.ones((2, 2, 2), np.uint8)
            prompts = {"CT liver": 1} if index == 0 else {"CT liver": 1, "CT kidney": 2}
            gt[1] = 2 if index == 1 else 1
            return {"volume": np.ones((2, 2, 2)), "modality": "CT",
                    "annotations": {t: (gt == l).astype(np.uint8) for t, l in prompts.items()},
                    "annotation_labels": prompts, "class_ids": sorted(prompts.values()),
                    "instance_label": 0, "raw_masks": gt}, f"case{index}"
    monkeypatch.setattr(cvpr_eval, "CVPR3DImagePipeline", FakePipeline)
    failed = cvpr_eval.evaluate(FakeLoader(), str(tmp_path / "out"), qual_per_modality=0)
    assert [row["sample_id"] for row in failed] == ["case1"]
    rows = list(csv.DictReader(open(tmp_path / "out/detailed_3d_results.csv")))
    assert {r["sample_id"] for r in rows} == {"case0"}  # case1's completed liver row was rolled back
    vol = list(csv.DictReader(open(tmp_path / "out/volume_3d_results.csv")))
    assert {r["sample_id"] for r in vol} == {"case0"}


def test_detector_eval_case_uses_confidence_assembly(monkeypatch):
    from scripts.cvpr_3d_eval import eval_detector_only as det
    gt = np.zeros((2, 1, 3), np.uint8)
    gt[:, 0, :2] = 1
    gt[:, 0, 2] = 2
    item = {"volume": np.zeros((2, 1, 3)), "raw_masks": gt, "instance_label": 0, "class_ids": [1, 2],
            "annotation_labels": {"CT liver": 1, "CT kidney": 2}, "spacing": (1.0, 1.0, 1.0)}
    def fake_predict(pipeline, volume, entries, amp, on_slice):
        for z in range(volume.shape[0]):
            # class 2 over-segments x=1..2; class 1 is more confident at x=1
            on_slice(z, 1, np.array([[True, True, False]]), np.array([[.9, .9, 0]], np.float32))
            on_slice(z, 2, np.array([[False, True, True]]), np.array([[0, .5, .8]], np.float32))
    monkeypatch.setattr(det, "predict_slices", fake_predict)
    pipeline = type("P", (), {"amp": False})()
    confidence, _ = det.evaluate_case(pipeline, item, "confidence")
    overwrite, _ = det.evaluate_case(pipeline, item, "overwrite")
    assert confidence["vol_dsc"] == 1.0  # x=1 goes to class 1 (0.9 > 0.5)
    assert overwrite["vol_dsc"] < 1.0    # label order hands x=1 to class 2
