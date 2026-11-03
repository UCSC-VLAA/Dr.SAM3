"""Detector/tracker inference glue on CPU with fake model responses (no checkpoints)."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Optional CPU tensor backend integration tests")
pytest.importorskip("matplotlib")
pytest.importorskip("skimage")

from drsam3.io import reassemble
from scripts.cvpr_3d_eval import eval as cvpr_eval
from scripts.cvpr_3d_eval import pipeline as tracker_pipeline
from scripts.cvpr_3d_eval import predict_submission as detector
from scripts.cvpr_3d_eval.dataloader import CVPR3DDataLoader


@pytest.mark.parametrize("mode,expected", [("confidence", 1), ("overwrite", 2)])
def test_detector_batched_path_and_score_reassembly(tmp_path, mode, expected):
    class FakePipeline:
        amp, batch_size = False, 2
        processor = SimpleNamespace(set_image_batch=lambda images: {})

        def batch_predictions(self, state, prompt, count, h, w, amp):
            score = .9 if prompt == "higher" else .6
            return [(np.ones((h, w), bool), np.full((h, w), score)) for _ in range(count)]

    input_path, output_path = tmp_path / "case.npz", tmp_path / "out.npz"
    np.savez(input_path, imgs=np.zeros((3, 2, 3), np.uint8),
             text_prompts_json=np.asarray(json.dumps({"1": "higher", "2": "lower"})))
    detector.predict_case(FakePipeline(), input_path, output_path, {}, {}, {}, mode, tmp_path / "scores")
    with np.load(output_path, allow_pickle=False) as output:
        np.testing.assert_array_equal(output["segs"], expected)
        np.testing.assert_array_equal(reassemble(tmp_path / "scores/case/manifest.json", mode), output["segs"])


def test_detector_oom_retry_discards_uncommitted_class_results(tmp_path):
    class FakePipeline:
        amp, batch_size = False, 2
        processor = SimpleNamespace(set_image_batch=lambda images: {})
        failed = False

        def batch_predictions(self, state, prompt, count, h, w, amp):
            if prompt == "second" and not self.failed:
                self.failed = True
                raise RuntimeError("CUDA out of memory")
            score = .9 if not self.failed else .1 if prompt == "first" else .7
            return [(np.ones((h, w), bool), np.full((h, w), score)) for _ in range(count)]

    input_path, output_path = tmp_path / "case.npz", tmp_path / "out.npz"
    np.savez(input_path, imgs=np.zeros((2, 2, 2), np.uint8),
             text_prompts_json=np.asarray(json.dumps({"1": "first", "2": "second"})))
    detector.predict_case(FakePipeline(), input_path, output_path, {}, {}, {})
    with np.load(output_path, allow_pickle=False) as output:
        np.testing.assert_array_equal(output["segs"], 2)


def test_detector_single_slice_output_keeps_accepted_query_scores():
    """Detector confidence = max over covering objects of object score x pixel probability."""
    pipeline = detector.DetectorOnly3DPipeline.__new__(detector.DetectorOnly3DPipeline)
    probs = torch.tensor([[[[.8, .9, .2]]], [[[.1, .7, 1.]]]])
    output = {"masks": probs > .5, "masks_logits": probs, "scores": torch.tensor([.9, .6])}
    mask, score = pipeline.output_prediction(output, 1, 3)
    assert mask.all()
    np.testing.assert_allclose(score, [[.9 * .8, .9 * .9, .6 * 1.]], rtol=1e-6)
    # the second object has the higher pixel probability at x=1 but the lower product
    assert score[0, 1] == np.float32(.9) * np.float32(.9)


def test_tracker_sessions_close_on_failed_prompt():
    pipeline = tracker_pipeline.CVPR3DImagePipeline.__new__(tracker_pipeline.CVPR3DImagePipeline)
    closed = []
    pipeline.start_session = lambda _: ({}, "session")
    pipeline.close_session = closed.append
    def fail(*args):
        raise RuntimeError("model error")
    pipeline.add_text_prompt = fail
    with pytest.raises(RuntimeError, match="model error"):
        pipeline.process_chunk("test", "organ")
    assert closed == ["session"]


def test_tracker_process_volume_preserves_masks_and_confidence(tmp_path):
    pipeline = tracker_pipeline.CVPR3DImagePipeline.__new__(tracker_pipeline.CVPR3DImagePipeline)
    pipeline.model = SimpleNamespace()
    pipeline.temp_save_path = None
    def prepare(volume, normalize):
        pipeline.chunk1_path, pipeline.chunk2_path = "first", "second"
        return volume, volume
    pipeline.process_data = prepare
    def chunk(name, prompt):
        score = .9 if name == "first" else .6
        frames = {index: {"out_obj_ids": np.array([1]), "out_binary_masks": np.ones((1, 2, 3), bool),
                          "out_probs": np.array([score])} for index in range(2)}
        return frames
    pipeline.process_chunk = chunk
    output = pipeline.process_3d(np.zeros((3, 2, 3)), "organ")
    assert output["masks"].all()
    np.testing.assert_allclose(output["scores"][:, 0, 0], [.9, .9, .6])


@pytest.mark.parametrize("mode,expected_dsc", [("confidence", 1), ("overwrite", 0)])
def test_evaluator_uses_confidence_for_saved_volume(tmp_path, monkeypatch, mode, expected_dsc):
    class FakePipeline:
        def __init__(self, **kwargs):
            pass
        def process_3d(self, volume, text, **kwargs):
            return {"masks": np.ones(volume.shape, np.uint8),
                    "scores": np.full(volume.shape, .9 if text == "liver" else .6)}
    class FakeLoader:
        def __len__(self):
            return 1
        def get_item(self, index):
            shape = (2, 2, 2)
            return {"volume": np.zeros(shape), "modality": "MR", "annotations": {
                "liver": np.ones(shape), "kidney": np.zeros(shape)}, "annotation_labels": {"liver": 1, "kidney": 2},
                "class_ids": [1, 2], "instance_label": 0, "raw_masks": np.ones(shape, np.uint8),
                "spacing": np.ones(3)}, "case"
    monkeypatch.setattr(cvpr_eval, "CVPR3DImagePipeline", FakePipeline)
    cvpr_eval.evaluate(FakeLoader(), str(tmp_path), qual_per_modality=0, save_predictions=True, assembly_mode=mode)
    rows = list(csv.DictReader((tmp_path / "volume_3d_results.csv").open()))
    assert float(rows[0]["vol_dsc"]) == expected_dsc
    prediction = np.load(tmp_path / "assembled_predictions/case.npz", allow_pickle=False)["segs"]
    np.testing.assert_array_equal(reassemble(tmp_path / "predictions/MR/case/manifest.json", mode), prediction)


def test_instance_metrics_preserve_ids_above_uint8():
    labels = np.array([[[0, 300, 0, 500, 0]]], np.int32)
    _, _, f1, dsc_tp = cvpr_eval.compute_volume_metrics(labels, labels, 1, [1], (1, 1, 1))
    assert f1 == 1 and dsc_tp == 1


def test_tracker_merge_covers_more_than_255_objects():
    pipeline = tracker_pipeline.CVPR3DImagePipeline.__new__(tracker_pipeline.CVPR3DImagePipeline)
    pipeline.model, pipeline.temp_save_path = SimpleNamespace(), None
    def prepare(volume, normalize):
        pipeline.chunk1_path, pipeline.chunk2_path = "first", "second"
        return volume, volume
    pipeline.process_data = prepare
    masks = np.eye(256, dtype=bool).reshape(256, 16, 16)
    output = {0: {"out_obj_ids": np.arange(1, 257), "out_binary_masks": masks, "out_probs": np.full(256, .9)}}
    pipeline.process_chunk = lambda *args: output
    result = pipeline.process_3d(np.zeros((1, 16, 16)), "nuclei")
    assert result["masks"].dtype == np.uint8 and np.all(result["masks"] == 1)


def test_loader_queries_all_requested_classes_independent_of_gt(tmp_path):
    inputs, labels = tmp_path / "inputs/MR", tmp_path / "labels"
    inputs.mkdir(parents=True)
    labels.mkdir()
    shape = (2, 2, 2)
    np.savez(inputs / "case.npz", imgs=np.zeros(shape), spacing=np.ones(3),
             text_prompts_json=np.asarray(json.dumps({"1": "liver", "2": "kidney"})))
    loader = CVPR3DDataLoader(str(inputs), str(labels))
    for gt_id in (1, 2):
        np.savez(labels / "case.npz", gts=np.full(shape, gt_id, np.uint8))
        item, _ = loader.get_item(0)
        assert set(item["annotations"]) == {"MR liver", "MR kidney"}
    present_only = CVPR3DDataLoader(str(inputs), str(labels), gt_present_only=True)
    item, _ = present_only.get_item(0)
    assert list(item["annotations"]) == ["MR kidney"]


def test_annotation_oom_cannot_publish_completed_case(tmp_path, monkeypatch):
    """An OOM marks only that case incomplete: it is never published, and later cases still run."""
    class FakePipeline:
        def __init__(self, **kwargs):
            pass
        def process_3d(self, *args, **kwargs):
            raise torch.cuda.OutOfMemoryError("test")
    class FakeLoader:
        def __len__(self):
            return 2
        def get_item(self, index):
            return {"volume": np.ones((1, 1, 1)), "modality": "MR", "annotations": {"liver": np.ones((1, 1, 1))},
                "annotation_labels": {"liver": 1}, "class_ids": [1], "raw_masks": np.ones((1, 1, 1))}, f"case{index}"
    monkeypatch.setattr(cvpr_eval, "CVPR3DImagePipeline", FakePipeline)
    failed = cvpr_eval.evaluate(FakeLoader(), str(tmp_path), qual_per_modality=0, save_predictions=True)
    assert [row["sample_id"] for row in failed] == ["case0", "case1"]
    assert (tmp_path / "failed_cases.csv").read_text().count("CUDA OOM") == 2
    assert not list(tmp_path.glob("assembled_predictions/*.npz"))
    assert not list(tmp_path.rglob("manifest.json"))
