from itertools import permutations

import numpy as np
import pytest

from drsam3.assembly import SemanticAssembler, load_scored_mask, object_score_map, save_scored_mask, tracker_chunk_scores


def test_winner_uses_confidence_and_ties_are_order_independent():
    mask = np.ones((1, 1, 3), dtype=bool)
    candidates = [(9, mask, np.array([[[.9, .1, .5]]])), (2, mask, np.array([[[.2, .8, .5]]]))]
    for order in permutations(candidates):
        assembly = SemanticAssembler(mask.shape)
        for candidate in order:
            assembly.add(*candidate)
        np.testing.assert_array_equal(assembly.segmentation, [[[9, 2, 2]]])


def test_background_and_zero_confidence_foreground():
    assembly = SemanticAssembler((1, 1, 2))
    assembly.add(3, np.array([[[True, False]]]), 0)
    np.testing.assert_array_equal(assembly.segmentation, [[[3, 0]]])
    np.testing.assert_array_equal(assembly.scores, 0)


def test_overwrite_policy_keeps_highest_label():
    assembly = SemanticAssembler((1, 1, 1), mode="overwrite")
    for label in [12, 1, 3]:
        assembly.add(label, np.ones((1, 1, 1), dtype=bool))
    assert assembly.segmentation.item() == 12
    with pytest.raises(ValueError, match="requires scores"):
        SemanticAssembler((1, 1, 1)).add(1, np.ones((1, 1, 1), bool))


@pytest.mark.parametrize("score", [np.nan, np.inf, -.1, 1.1])
def test_invalid_scores_rejected(score):
    with pytest.raises(ValueError, match="finite probabilities"):
        SemanticAssembler((1, 1, 1)).add(1, np.ones((1, 1, 1), bool), score)


def test_object_confidence_reduction_keeps_mask_support():
    masks = np.array([[[1, 1, 0]], [[0, 1, 1]]], bool)
    union, scores = object_score_map(masks, [.9, .6], (1, 3))
    np.testing.assert_array_equal(union, [[True, True, True]])
    np.testing.assert_allclose(scores, [[.9, .9, .6]])
    empty_mask, empty_score = object_score_map(np.empty((0, 1, 3), bool), [], (1, 3))
    assert not empty_mask.any() and not empty_score.any()


def test_real_frame_ids_and_second_chunk_midpoint_win():
    def frame(score):
        return {"out_binary_masks": np.ones((1, 1, 1), bool), "out_probs": np.array([score])}
    mask, score = tracker_chunk_scores({0: frame(.1), 2: frame(.2)}, {0: frame(.8), 2: frame(.9)}, (5, 1, 1))
    np.testing.assert_array_equal(mask[:, 0, 0], [True, False, True, False, True])
    np.testing.assert_allclose(score[:, 0, 0], [.2, 0, .8, 0, .9])


def test_score_artifact_roundtrip_and_no_pickle(tmp_path):
    path = tmp_path / "class.npz"
    mask = np.array([[[True, False, True]]])
    scores = np.array([[[.7, 0, .4]]], np.float32)
    save_scored_mask(path, mask, scores, 300)
    with np.load(path, allow_pickle=False) as data:
        assert all(data[key].dtype != object for key in data.files)
    label, loaded_mask, loaded_scores = load_scored_mask(path)
    assert label == 300
    np.testing.assert_array_equal(loaded_mask, mask)
    np.testing.assert_array_equal(loaded_scores, scores)
