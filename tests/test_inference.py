import json

import numpy as np
import pytest

from drsam3 import inference
from drsam3.assembly import SemanticAssembler, save_scored_mask, tracker_chunk_scores
from drsam3.io import load_prediction_input, prediction_dtype, reassemble


def write_input(path, prompts=None):
    prompts = prompts or {"1": "liver", "2": "kidney", "instance_label": 0}
    np.savez(path, imgs=np.zeros((2, 2, 3), np.uint8), spacing=np.ones(3),
             text_prompts_json=np.asarray(json.dumps(prompts)))


def test_numeric_input_and_large_labels(tmp_path):
    path = tmp_path / "case.npz"
    write_input(path)
    volume, prompts, spacing = load_prediction_input(path)
    assert volume.shape == (2, 2, 3) and prompts["2"] == "kidney"
    np.testing.assert_array_equal(spacing, 1)
    assert prediction_dtype(np.array([300])) == np.uint16
    assert prediction_dtype(np.array([70000])) == np.int32


def test_pickled_prompts_require_explicit_trust(tmp_path):
    path = tmp_path / "pickled.npz"
    np.savez(path, imgs=np.zeros((1, 1, 1)), text_prompts={"1": "organ"})
    with pytest.raises(ValueError, match="--allow_pickle"):
        load_prediction_input(path)
    assert load_prediction_input(path, allow_pickle=True)[1]["1"] == "organ"


@pytest.mark.parametrize("prompts", [{}, {"0": "background"}, {"1": ""}, {"1": "organ", "01": "duplicate"}])
def test_invalid_prompt_protocol_rejected(tmp_path, prompts):
    path = tmp_path / "case.npz"
    np.savez(path, imgs=np.zeros((1, 1, 1)), text_prompts_json=np.asarray(json.dumps(prompts)))
    with pytest.raises(ValueError):
        load_prediction_input(path)


def test_tracker_text_only_prediction_and_score_reassembly(tmp_path):
    class FakeTracker:
        def __init__(self):
            self.calls = []

        def process_3d(self, volume, text):
            self.calls.append((volume.shape, text))
            mask = np.ones(volume.shape, np.uint8)
            return {"masks": mask, "scores": np.full(volume.shape, .9 if text == "liver" else .6)}

    tracker = FakeTracker()
    volume = np.zeros((2, 2, 3))
    prompts = {"1": "liver", "2": "kidney", "instance_label": 0}
    result = inference._tracker_prediction(tracker, volume, prompts, "confidence", tmp_path, "case")
    np.testing.assert_array_equal(result, 1)
    assert [text for _, text in tracker.calls] == ["liver", "kidney"]
    manifest = tmp_path / "case" / "manifest.json"
    np.testing.assert_array_equal(reassemble(manifest), result)
    np.testing.assert_array_equal(reassemble(manifest, "overwrite"), 2)
    original = manifest.read_bytes()
    with pytest.raises(FileExistsError):
        inference._tracker_prediction(tracker, volume, prompts, "confidence", tmp_path, "case")
    assert manifest.read_bytes() == original


def test_instance_labels_not_arbitrated_by_semantic_confidence():
    class FakeTracker:
        def process_3d(self, volume, text):
            return {"masks": np.array([[[1, 0, 70000]]]), "scores": None}
    result = inference._tracker_prediction(FakeTracker(), np.zeros((1, 1, 3)), {"1": "nucleus", "instance_label": 1}, "confidence")
    np.testing.assert_array_equal(result, [[[1, 0, 2]]])


def test_directory_adapter_has_no_reference_argument_and_resets_each_case(tmp_path, monkeypatch):
    inputs, output = tmp_path / "inputs", tmp_path / "predictions"
    inputs.mkdir()
    write_input(inputs / "case1.npz", {"1": "liver"})
    write_input(inputs / "case2.npz", {"1": "liver"})
    checkpoints = [tmp_path / name for name in ("detector.pt", "tracker.pt")]
    for path in checkpoints:
        path.write_bytes(b"fake test weights")
    calls = []
    class FakeTracker:
        def process_3d(self, volume, prompt):
            calls.append(prompt)
            return {"masks": np.ones_like(volume), "scores": np.full(volume.shape, .8)}
    base = tmp_path / "sam3.pt"
    base.write_bytes(b"fake base weights")
    monkeypatch.setattr(inference, "_build_backend", lambda *args: FakeTracker())
    with pytest.raises(ValueError, match="base SAM3 checkpoint"):
        monkeypatch.delenv("SAM3_CHECKPOINT_PATH", raising=False)
        inference.predict_directory("tracker", inputs, output, *checkpoints)
    assert inference.predict_directory("tracker", inputs, output, *checkpoints, base_checkpoint=base) == 2
    assert calls == ["liver", "liver"]
    with pytest.raises(ValueError, match="empty"):
        inference.predict_directory("tracker", inputs, output, *checkpoints, base_checkpoint=base)


def test_streaming_slabs_equal_full_volume():
    masks = np.ones((3, 2, 2), bool)
    scores = np.arange(12, dtype=np.float32).reshape(3, 2, 2) / 12
    full, slabs = SemanticAssembler(masks.shape), SemanticAssembler(masks.shape)
    full.add(1, masks, scores)
    for z in range(3):
        slabs.add(1, masks[z:z+1], scores[z:z+1], z_start=z)
    np.testing.assert_array_equal(slabs.segmentation, full.segmentation)
    np.testing.assert_array_equal(slabs.scores, full.scores)


def test_midpoint_merges_foreground_and_uses_stronger_support():
    first = {0: {"out_binary_masks": np.array([[[1, 0, 1]]], bool), "out_probs": [.9]}}
    second = {0: {"out_binary_masks": np.array([[[0, 1, 1]]], bool), "out_probs": [.6]}}
    mask, scores = tracker_chunk_scores(first, second, (1, 1, 3))
    assert mask.all()
    np.testing.assert_allclose(scores, [[[.9, .6, .9]]])


def test_reassembly_rejects_path_escape(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "score_policy": "object-confidence-v1", "shape": [1, 1, 1], "labels": [1],
        "records": [{"label_id": 1, "z_start": 0, "path": "../private.npz"}]}))
    with pytest.raises(ValueError, match="inside"):
        reassemble(manifest)


@pytest.mark.parametrize("failure", ["overlap", "tampered"])
def test_reassembly_rejects_overlapping_or_modified_bundles(tmp_path, failure):
    first = tmp_path / "first.npz"
    last = tmp_path / "last.npz"
    digest1 = save_scored_mask(first, np.ones((1, 1, 1), bool), np.ones((1, 1, 1)), 1)
    digest2 = save_scored_mask(last, np.ones((1, 1, 1), bool), np.ones((1, 1, 1)), 1)
    payload = {"schema_version": 1, "score_policy": "object-confidence-v1", "shape": [2, 1, 1], "labels": [1],
               "records": [{"label_id": 1, "z_start": 0, "path": first.name, "sha256": digest1},
                           {"label_id": 1, "z_start": 1, "path": last.name, "sha256": digest2}]}
    if failure == "overlap":
        payload["records"][1]["z_start"] = 0
    else:
        with first.open("ab") as handle:
            handle.write(b"changed")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        reassemble(manifest)


def test_model_prompts_are_prefixed_once_for_both_backends(tmp_path):
    directory = tmp_path / "inputs/MR"
    directory.mkdir(parents=True)
    path = directory / "case.npz"
    write_input(path, {"1": "liver", "2": "MR kidney"})
    _, prompts, _ = load_prediction_input(path)
    assert prompts == {"1": "MR liver", "2": "MR kidney"}
