import numpy as np
import pytest
from scipy.ndimage import zoom

from drsam3 import inference
from drsam3.assembly import SemanticAssembler
from drsam3.voting import AxialClaims, ViewGrid, back_index, iso_shape, segment_views, vote, voting_applies


def reference_vote(prompts, a, c, s):
    """Dense statement of the rule: among the axial claimants of a multi-claimed voxel, most off-axis votes
    win, then the higher axial confidence, then the smaller label ID."""
    labels = sorted(prompts)
    claims = sum(prompts[k][0].astype(int) for k in labels)
    out = a.copy()
    for voxel in zip(*np.nonzero(claims >= 2)):
        keys = [(int(c[voxel] == k) + int(s[voxel] == k), float(prompts[k][1][voxel]), -k)
                for k in labels if prompts[k][0][voxel]]
        out[voxel] = -max(keys)[2]
    return out


def random_case(rng, shape=(6, 7, 8), n=4):
    prompts = {}
    for k in rng.choice(np.arange(1, 20), size=n, replace=False):
        mask = rng.random(shape) < 0.45
        scores = np.where(mask, rng.choice([0.3, 0.5, 0.7, 0.9], size=shape), 0).astype(np.float32)
        prompts[int(k)] = (mask, scores)
    labels = np.array([0] + sorted(prompts))
    c = rng.choice(labels, size=shape).astype(np.int32)
    s = rng.choice(labels, size=shape).astype(np.int32)
    return prompts, c, s


@pytest.mark.parametrize("seed", range(5))
def test_vote_matches_the_rule(seed):
    rng = np.random.default_rng(seed)
    prompts, c, s = random_case(rng)
    claims = AxialClaims(c.shape)
    for k, (mask, scores) in prompts.items():
        claims.add(k, mask, scores)
    asm = SemanticAssembler(c.shape, "confidence")
    for k, (mask, scores) in prompts.items():
        asm.add(k, mask, scores)
    np.testing.assert_array_equal(claims.segmentation, asm.segmentation)
    voted, changed = vote(claims, c, s)
    expected = reference_vote(prompts, asm.segmentation, c, s)
    np.testing.assert_array_equal(voted, expected)
    assert changed == int((expected != asm.segmentation).sum())
    single = sum(m.astype(int) for m, _ in prompts.values()) <= 1
    np.testing.assert_array_equal(voted[single], asm.segmentation[single])


def test_vote_without_overlap_keeps_axial():
    claims = AxialClaims((2, 2, 2))
    mask = np.zeros((2, 2, 2), bool)
    mask[0] = True
    claims.add(3, mask, np.full(mask.shape, 0.4, np.float32))
    voted, changed = vote(claims, np.zeros((2, 2, 2), np.int32), np.zeros((2, 2, 2), np.int32))
    assert changed == 0 and (voted[0] == 3).all() and (voted[1] == 0).all()


def test_duplicate_label_is_one_claimant():
    a = np.zeros((1, 2, 2), bool)
    b = np.zeros((1, 2, 2), bool)
    a[0, 0] = True
    b[0, :, 0] = True
    claims = AxialClaims(a.shape)
    claims.add(2, a, np.full(a.shape, 0.2, np.float32))
    claims.add(2, b, np.full(a.shape, 0.6, np.float32))
    assert claims.claims.max() == 1 and claims.multi_claimed() == 0
    flat, values = claims._prompts[2]
    np.testing.assert_array_equal(flat, np.flatnonzero(a | b))
    np.testing.assert_allclose(values, [0.6, 0.2, 0.6])


def test_iso_grid():
    step, shape = iso_shape((40, 512, 512), (5.0, 0.8, 0.8))
    assert step == pytest.approx(409.6 / 320) and shape == (156, 320, 320)
    assert iso_shape((10, 20, 30), (1, 1, 1)) == (1.0, (10, 20, 30))
    np.testing.assert_array_equal(back_index(5, 3), [0, 0, 1, 2, 2])
    assert voting_applies("CT") and voting_applies("mr") and voting_applies("PET")
    assert not voting_applies("ultrasound") and not voting_applies("Microscopy") and not voting_applies(None)


class ThresholdPipeline:
    """Stand-in for the tracker: prompt k segments frames above a k-dependent level, score depends on k."""

    def process_3d(self, frames, text):
        k = int(text.split()[-1])
        mask = frames > 20.0 * k
        return {"masks": mask.astype(np.uint8), "scores": np.where(mask, 0.1 * k, 0).astype(np.float32)}


def research_view(pipeline, volume, spacing_zyx, prompts, axis, cap=320):
    """The procedure used for the paper's numbers: every prompt mapped back to the original grid, then assembled."""
    perm = {"coronal": (1, 0, 2), "sagittal": (2, 0, 1)}[axis]
    inv = tuple(int(i) for i in np.argsort(perm))
    step, new_shape = iso_shape(volume.shape, spacing_zyx, cap)
    iso = zoom(volume.astype(np.float32), np.asarray(new_shape) / np.asarray(volume.shape), order=1, grid_mode=False)
    idx = [back_index(n, m) for n, m in zip(volume.shape, new_shape)]
    permuted = np.ascontiguousarray(iso.transpose(perm))
    _, h, w = permuted.shape
    side = max(h, w)
    y0, x0 = (side - h) // 2, (side - w) // 2
    padded = np.zeros((permuted.shape[0], side, side), np.float32)
    padded[:, y0:y0 + h, x0:x0 + w] = permuted
    asm = SemanticAssembler(volume.shape, "confidence")
    for label, text in prompts:
        out = pipeline.process_3d(padded, text)
        mask = np.asarray(out["masks"])[:, y0:y0 + h, x0:x0 + w].transpose(inv) > 0
        scores = np.asarray(out["scores"], np.float32)[:, y0:y0 + h, x0:x0 + w].transpose(inv)
        asm.add(label, mask[np.ix_(*idx)], np.where(mask, scores, 0)[np.ix_(*idx)])
    return asm.segmentation


@pytest.mark.parametrize("shape,spacing,cap", [((9, 13, 11), (2.5, 0.7, 0.9), 320), ((7, 30, 24), (3.0, 1.0, 1.0), 16)])
def test_off_axis_passes_match_the_paper_procedure(shape, spacing, cap):
    rng = np.random.default_rng(1)
    volume = (rng.random(shape) * 255).astype(np.uint8)
    prompts = [(1, "organ 1"), (2, "organ 2"), (4, "organ 4")]
    views = segment_views(ThresholdPipeline(), volume, spacing, prompts, cap=cap)
    for axis in ("coronal", "sagittal"):
        np.testing.assert_array_equal(views[axis], research_view(ThresholdPipeline(), volume, spacing, prompts, axis, cap))
        assert views[axis].shape == shape
    grid = ViewGrid(shape, spacing, "sagittal", cap)
    assert grid.frames(volume).shape[1] == grid.frames(volume).shape[2]


def test_tracker_prediction_votes_only_when_enabled():
    shape = (6, 8, 8)
    volume = np.tile(np.arange(64, dtype=np.float32).reshape(1, 8, 8), (6, 1, 1)) * 2
    prompts = {"1": "CT organ 1", "2": "CT organ 2", "instance_label": 0}
    pipe = ThresholdPipeline()
    axial = inference._tracker_prediction(pipe, volume, prompts, "confidence")
    voted = inference._tracker_prediction(pipe, volume, prompts, "confidence", spacing_zyx=(2.0, 1.0, 1.0), voting=True)
    assert axial.shape == voted.shape == shape
    claims = AxialClaims(shape)
    for k in (1, 2):
        out = pipe.process_3d(volume, f"organ {k}")
        claims.add(k, out["masks"] > 0, out["scores"])
    views = segment_views(pipe, volume, (2.0, 1.0, 1.0), [(1, "organ 1"), (2, "organ 2")])
    np.testing.assert_array_equal(voted, vote(claims, views["coronal"], views["sagittal"])[0])
    np.testing.assert_array_equal(axial, claims.segmentation)


def test_voting_is_a_tracker_option(tmp_path):
    with pytest.raises(ValueError, match="tracker option"):
        inference.predict_directory("detector", tmp_path, tmp_path / "out", voting=True)
    with pytest.raises(ValueError, match="confidence assembly"):
        inference.predict_directory("tracker", tmp_path, tmp_path / "out", voting=True, assembly_mode="overwrite")
