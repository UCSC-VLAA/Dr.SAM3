"""Cross-view label voting for Dr.SAM3-T.

Dr.SAM3-T propagates one mask per prompt along the axial axis, so the masks of several semantic
prompts can claim the same voxel. Cross-view label voting re-decides only those voxels. The volume
is also segmented along the coronal and the sagittal axis with the same weights; each of these two
passes casts one vote at a voxel (its own confidence-assembled label there), the claimant with the
most votes wins, and ties follow the axial confidence. Voxels claimed by at most one axial prompt
keep the axial prediction. No reference labels and no tuned threshold are involved.

The off-axis passes run on an isotropic grid whose step is the finest voxel spacing, coarsened if
needed so that the longest side has at most ``cap`` (320) voxels (linear interpolation). Frames are
zero-padded to a square, and the predicted masks and scores are mapped back to the original grid
by nearest neighbour.

This module imports no model framework; ``segment_views`` takes any object whose
``process_3d(frames, text)`` returns ``{"masks": (N, H, W), "scores": (N, H, W)}``, as
``scripts.cvpr_3d_eval.pipeline.CVPR3DImagePipeline`` does.
"""

import numpy as np

from .assembly import SemanticAssembler, as_numpy

VOTING_MODALITIES = ("CT", "MR", "PET")
DEFAULT_CAP = 320
# (slice axis, frame rows, frame columns) of a (Z, Y, X) volume
AXES = {"axial": (0, 1, 2), "coronal": (1, 0, 2), "sagittal": (2, 0, 1)}
OFF_AXES = ("coronal", "sagittal")


def voting_applies(modality):
    """Voting is used on CT, MR and PET volumes (not on ultrasound, mostly 2D+t, or microscopy)."""
    names = {"ct": "CT", "mr": "MR", "mri": "MR", "pet": "PET"}
    return names.get(str(modality or "").lower()) in VOTING_MODALITIES


def iso_shape(shape, spacing_zyx, cap=DEFAULT_CAP):
    """Isotropic step (mm) and grid shape for the off-axis passes."""
    spacing = np.asarray(spacing_zyx, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Spacing must contain three finite positive values (z, y, x)")
    extent = np.asarray(shape, dtype=float) * spacing
    step = max(float(spacing.min()), float(extent.max()) / cap)
    return step, tuple(int(n) for n in np.maximum(1, np.round(extent / step)))


def back_index(n_orig, n_new):
    """Nearest resampled index for each original index (corner-aligned grid of scipy's zoom)."""
    if n_orig == 1 or n_new == 1:
        return np.zeros(n_orig, dtype=int)
    return np.clip(np.round(np.arange(n_orig) * (n_new - 1) / (n_orig - 1)).astype(int), 0, n_new - 1)


class ViewGrid:
    """Resampling, axis permutation and square padding of one off-axis pass, and the way back."""

    def __init__(self, shape, spacing_zyx, axis, cap=DEFAULT_CAP):
        if axis not in OFF_AXES:
            raise ValueError(f"Off-axis pass must be one of {OFF_AXES}")
        self.shape = tuple(int(n) for n in shape)
        self.step, self.iso = iso_shape(self.shape, spacing_zyx, cap)
        self.perm = AXES[axis]
        self.inv = tuple(int(i) for i in np.argsort(self.perm))
        self.index = [back_index(n, m) for n, m in zip(self.shape, self.iso)]
        _, self.h, self.w = (self.iso[i] for i in self.perm)
        side = max(self.h, self.w)
        self.side = side
        self.y0, self.x0 = (side - self.h) // 2, (side - self.w) // 2

    def frames(self, volume):
        """(N, side, side) float32 frames of the resampled volume along this axis."""
        from scipy.ndimage import zoom

        volume = np.asarray(volume, dtype=np.float32)
        if volume.shape != self.shape:
            raise ValueError("Volume shape differs from the view grid")
        iso = zoom(volume, np.asarray(self.iso) / np.asarray(self.shape), order=1, grid_mode=False)
        if iso.shape != self.iso:
            raise RuntimeError(f"Resampled shape {iso.shape} differs from {self.iso}")
        permuted = iso.transpose(self.perm)
        frames = np.zeros((permuted.shape[0], self.side, self.side), dtype=np.float32)
        frames[:, self.y0:self.y0 + self.h, self.x0:self.x0 + self.w] = permuted
        return frames

    def to_original(self, array):
        """Map a per-frame array (N, side, side) back to the original (Z, Y, X) grid."""
        array = as_numpy(array)
        if array.shape != (self.iso[self.perm[0]], self.side, self.side):
            raise ValueError("Array shape differs from the view frames")
        cropped = array[:, self.y0:self.y0 + self.h, self.x0:self.x0 + self.w].transpose(self.inv)
        return cropped[np.ix_(*self.index)]


def segment_views(pipeline, volume, spacing_zyx, prompts, axes=OFF_AXES, cap=DEFAULT_CAP):
    """Off-axis passes: {axis: confidence-assembled label map on the original grid}.

    prompts: (label ID, text) pairs of the semantic prompts, the same texts as in the axial pass.
    """
    volume = np.asarray(volume)
    out = {}
    for axis in axes:
        grid = ViewGrid(volume.shape, spacing_zyx, axis, cap)
        frames = grid.frames(volume)
        assembly = SemanticAssembler(frames.shape, "confidence")
        for label_id, text in prompts:
            output = pipeline.process_3d(frames, text)
            masks = as_numpy(output["masks"])
            if masks.shape != frames.shape:
                raise ValueError("Tracker mask shape differs from the view frames")
            assembly.add(int(label_id), masks > 0, as_numpy(output["scores"]))
        # Assembly and nearest-neighbour mapping are both per voxel, so assembling on the view grid and
        # mapping the label map back equals mapping every prompt back first.
        out[axis] = grid.to_original(assembly.segmentation)
    return out


class AxialClaims:
    """Axial per-prompt masks and confidences, kept sparsely for voting, plus their confidence assembly."""

    def __init__(self, shape):
        self.shape = tuple(int(n) for n in shape)
        self.assembly = SemanticAssembler(self.shape, "confidence")
        self.claims = np.zeros(self.shape, dtype=np.int16)
        self._prompts = {}

    def add(self, label_id, mask, scores):
        mask = as_numpy(mask)
        scores = as_numpy(scores)
        self.assembly.add(label_id, mask, scores)  # validates label, mask and scores
        label_id = int(label_id)
        flat = np.flatnonzero(mask)
        values = np.broadcast_to(np.asarray(scores, dtype=np.float32), mask.shape).reshape(-1)[flat]
        if label_id in self._prompts:  # two prompts for one label ID: one claimant, union mask, max confidence
            old_flat, old_values = self._prompts[label_id]
            merged = np.union1d(old_flat, flat)
            merged_values = np.zeros(merged.shape, dtype=np.float32)
            merged_values[np.searchsorted(merged, old_flat)] = old_values
            pos = np.searchsorted(merged, flat)
            merged_values[pos] = np.maximum(merged_values[pos], values)
            new = np.setdiff1d(flat, old_flat, assume_unique=True)
            self.claims.reshape(-1)[new] += 1
            self._prompts[label_id] = (merged, merged_values)
            return
        self.claims += mask
        self._prompts[label_id] = (flat, values)

    @property
    def labels(self):
        return sorted(self._prompts)

    @property
    def segmentation(self):
        return self.assembly.segmentation

    def multi_claimed(self):
        return int((self.claims >= 2).sum())


def vote(axial, coronal, sagittal):
    """Re-decide the voxels claimed by two or more axial prompts.

    axial: AxialClaims; coronal, sagittal: label maps of the off-axis passes on the same grid.
    Returns the voted label map and the number of voxels whose label changed.
    """
    base = axial.segmentation
    if coronal.shape != base.shape or sagittal.shape != base.shape:
        raise ValueError("Off-axis label maps must have the axial volume shape")
    idx = np.flatnonzero(axial.claims >= 2)
    if idx.size == 0:
        return base.copy(), 0
    cv, sv = coronal.reshape(-1)[idx], sagittal.reshape(-1)[idx]
    best_key = np.full(idx.shape, -np.inf)
    best_label = base.reshape(-1)[idx].copy()
    for label_id in axial.labels:  # ascending: an exact tie keeps the smaller label ID
        flat, values = axial._prompts[label_id]
        pos = np.minimum(np.searchsorted(flat, idx), max(len(flat) - 1, 0))
        hit = flat[pos] == idx if len(flat) else np.zeros(idx.shape, dtype=bool)
        votes = (cv == label_id).astype(float) + (sv == label_id)
        # votes first; the axial confidence (< 1) only breaks ties between equal vote counts
        key = np.where(hit, 10.0 * votes + (values[pos] if len(flat) else 0.0), -np.inf)
        better = key > best_key
        best_key[better] = key[better]
        best_label[better] = label_id
    out = base.copy()
    out.reshape(-1)[idx] = best_label
    return out, int((out != base).sum())
