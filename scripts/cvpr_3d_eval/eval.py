"""Dr.SAM3-T (detector + tracker) 3D evaluation on CVPR-BiomedSegFM.

Each prompt is segmented by scripts/cvpr_3d_eval/pipeline.py. Semantic classes
are assembled into one label map with confidence-based assembly (see
drsam3.assembly) or, with --assembly_mode overwrite, by label order. Instance
volumes are scored on 3D 6-connected components. Volume-level metrics follow the
official CVPR-BiomedSegFM evaluator and are written to volume_3d_results.csv;
per-prompt diagnostics go to detailed_3d_results.csv.
"""

import argparse
import csv
import gc
import math
import os
import re
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import trange

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drsam3.assembly import SCORE_POLICY, SemanticAssembler, publish_score_manifest, save_scored_mask
from drsam3.voting import DEFAULT_CAP, AxialClaims, segment_views, vote, voting_applies
from drsam3.io import prediction_dtype
from scripts.cvpr_3d_eval.dataloader import CVPR3DDataLoader
from scripts.cvpr_3d_eval.pipeline import CVPR3DImagePipeline
from scipy.ndimage import (
    distance_transform_edt,
    generate_binary_structure,
    label as ndlabel,
)

# Volume-level metrics follow the official evaluator,
# https://github.com/JunMa11/CVPR-MedSegFMCompetition/blob/main/CVPR25_text_eval.py
# Instances use cc3d.connected_components(connectivity=6), or the equivalent
# scipy.ndimage.label with 6-connectivity when cc3d is not installed.
try:
    import cc3d as _cc3d
    _CC3D_AVAILABLE = True
except Exception as _cc3d_import_err:
    print(
        f"[eval] cc3d import failed ({_cc3d_import_err!r}); "
        "falling back to scipy.ndimage.label with 6-connectivity."
    )
    _cc3d = None
    _CC3D_AVAILABLE = False
from skimage import segmentation as _sk_segmentation
from scipy.optimize import linear_sum_assignment as _linear_sum_assignment

from drsam3.surface_dice import (  # noqa: E402
    compute_dice_coefficient as _compute_dice_coefficient,
    compute_surface_dice_at_tolerance as _compute_surface_dice_at_tolerance,
    compute_surface_distances as _compute_surface_distances,
)


def _connected_components_6(mask):
    """Return connected components with official 3D 6-connectivity semantics."""
    if _CC3D_AVAILABLE:
        return _cc3d.connected_components(mask, connectivity=6, return_N=True)
    structure = generate_binary_structure(mask.ndim, 1)
    labels, n = ndlabel(mask, structure=structure)
    return labels, int(n)


def _compute_multi_class_dsc(gt, seg, label_ids):
    present = set(np.unique(gt[gt > 0]).tolist()) & set(int(l) for l in label_ids)
    if not present:
        return float("nan")
    vals = []
    for i in present:
        vals.append(_compute_dice_coefficient(gt == i, seg == i))
    return float(np.nanmean(vals))


def _compute_multi_class_nsd(gt, seg, spacing, label_ids, tolerance=2.0):
    present = set(np.unique(gt[gt > 0]).tolist()) & set(int(l) for l in label_ids)
    if not present:
        return float("nan")
    vals = []
    for i in present:
        sd = _compute_surface_distances(gt == i, seg == i, spacing_mm=spacing)
        vals.append(_compute_surface_dice_at_tolerance(sd, tolerance))
    return float(np.nanmean(vals))


def _label_overlap(x, y):
    """Joint label histogram; vectorized equivalent of the official per-voxel loop."""
    x = x.ravel().astype(np.int64, copy=False)
    y = y.ravel().astype(np.int64, copy=False)
    nx, ny = int(x.max()) + 1, int(y.max()) + 1
    return np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny).astype(np.uint64)


def _intersection_over_union(masks_true, masks_pred):
    overlap = _label_overlap(masks_true, masks_pred)
    n_pred = np.sum(overlap, axis=0, keepdims=True)
    n_true = np.sum(overlap, axis=1, keepdims=True)
    iou = overlap / (n_pred + n_true - overlap)
    iou[np.isnan(iou)] = 0.0
    return iou


def _true_positive(iou, th):
    n_min = min(iou.shape[0], iou.shape[1])
    costs = -(iou >= th).astype(float) - iou / (2 * n_min)
    true_ind, pred_ind = _linear_sum_assignment(costs)
    match_ok = iou[true_ind, pred_ind] >= th
    tp = int(match_ok.sum())
    matched = [(t, p) for t, p, ok in zip(true_ind, pred_ind, match_ok) if ok]
    return tp, matched


def _eval_tp_fp_fn(masks_true, masks_pred, threshold=0.5):
    n_gt = int(np.max(masks_true))
    n_pred = int(np.max(masks_pred))
    if n_pred > 0:
        iou = _intersection_over_union(masks_true, masks_pred)[1:, 1:]
        tp, matched = _true_positive(iou, threshold)
        fp = n_pred - tp
        fn = n_gt - tp
    else:
        tp = fp = fn = 0
        matched = None
    return tp, fp, fn, matched


def compute_volume_metrics(gt, seg, instance_label, class_ids, spacing):
    """Official CVPR-BiomedSegFM volume metrics for an assembled label map.

    Semantic (instance_label==0): DSC + NSD via compute_multi_class_dsc/nsd.
    Instance (instance_label==1): cc3d connectivity=6 + Hungarian-matched F1@IoU>=0.5 + DSC-TP.

    Returns (dsc, nsd, f1, dsc_tp). Unused metrics returned as NaN.
    """
    class_ids_arr = sorted(set(int(c) for c in class_ids))
    gt8 = gt.astype(np.int32, copy=False)  # int32: instance IDs can exceed 255
    seg8 = seg.astype(np.int32, copy=False)
    if int(instance_label) == 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dsc = _compute_multi_class_dsc(gt8, seg8, class_ids_arr)
            try:
                nsd = _compute_multi_class_nsd(gt8, seg8,
                                              tuple(float(s) for s in spacing),
                                              class_ids_arr)
            except Exception as e:
                print(f"  [eval] compute_multi_class_nsd failed: {e!r}")
                nsd = float("nan")
        return float(dsc), float(nsd), float("nan"), float("nan")
    seg_inst = seg8.copy()
    if len(np.unique(seg_inst)) == 2:
        tumor_inst, _ = _connected_components_6(seg_inst)
        seg_inst[tumor_inst > 0] = (tumor_inst[tumor_inst > 0] + int(np.max(seg_inst))).astype(seg_inst.dtype)
    gt_rl = _sk_segmentation.relabel_sequential(gt8)[0]
    seg_rl = _sk_segmentation.relabel_sequential(seg_inst)[0]
    tp, fp, fn, matched = _eval_tp_fp_fn(gt_rl, seg_rl)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    if matched:
        dsc_list = [
            _compute_dice_coefficient(gt_rl == (gi + 1), seg_rl == (pi + 1))
            for gi, pi in matched
        ]
        dsc_tp = float(np.mean(dsc_list))
    else:
        dsc_tp = 0.0
    return float("nan"), float("nan"), float(f1), float(dsc_tp)


def compute_3d_dice(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-8) -> float:
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Shape mismatch: pred={pred_mask.shape}, gt={gt_mask.shape}")

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    pred_vol = pred_mask.sum()
    gt_vol = gt_mask.sum()
    if pred_vol == 0 and gt_vol == 0:
        return 1.0
    return (2.0 * intersection) / (pred_vol + gt_vol + eps)


def compute_nsd(pred_mask: np.ndarray, gt_mask: np.ndarray, spacing=(1.0, 1.0, 1.0), tau: float = 2.0) -> float:
    """Per-prompt diagnostic surface Dice at tolerance tau (voxel units)."""
    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)
    if not pred_b.any() and not gt_b.any():
        return 1.0
    if not pred_b.any() or not gt_b.any():
        return 0.0
    # Surface voxels: voxels in mask that border background
    from scipy.ndimage import binary_erosion
    pred_surface = pred_b ^ binary_erosion(pred_b)
    gt_surface = gt_b ^ binary_erosion(gt_b)
    if not pred_surface.any() or not gt_surface.any():
        return 0.0
    dt_gt = distance_transform_edt(~gt_surface, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_surface, sampling=spacing)
    pred_to_gt = dt_gt[pred_surface]
    gt_to_pred = dt_pred[gt_surface]
    n_pred = pred_to_gt.size
    n_gt = gt_to_pred.size
    nsd = ((pred_to_gt <= tau).sum() + (gt_to_pred <= tau).sum()) / (n_pred + n_gt)
    return float(nsd)


def compute_instance_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, iou_thresh: float = 0.5) -> float:
    """Per-prompt diagnostic instance F1 (greedy connected-component matching)."""
    gt_labels, n_gt = ndlabel(gt_mask > 0)
    pred_labels, n_pred = ndlabel(pred_mask > 0)
    if n_gt == 0 and n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0
    matched_gt = set()
    matched_pred = set()
    for gi in range(1, n_gt + 1):
        gt_cc = gt_labels == gi
        overlapping = np.unique(pred_labels[gt_cc])
        for pi in overlapping:
            if pi == 0 or pi in matched_pred:
                continue
            pred_cc = pred_labels == pi
            inter = np.logical_and(gt_cc, pred_cc).sum()
            union = np.logical_or(gt_cc, pred_cc).sum()
            if union > 0 and inter / union >= iou_thresh:
                matched_gt.add(gi)
                matched_pred.add(pi)
                break
    tp = len(matched_gt)
    fp = n_pred - len(matched_pred)
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def save_packed_mask(mask, save_path):
    mask = np.asarray(mask).astype(bool, copy=False)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(
        save_path,
        shape=np.asarray(mask.shape, dtype=np.int32),
        mask_bits=np.packbits(mask.reshape(-1).astype(np.uint8)),
    )


def _sanitize_filename(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text)[:120]


def _normalize_slice_for_display(slice_data: np.ndarray) -> np.ndarray:
    vmin = np.percentile(slice_data, 1.0)
    vmax = np.percentile(slice_data, 99.0)
    if vmax <= vmin:
        return np.zeros_like(slice_data, dtype=np.float32)
    return np.clip((slice_data - vmin) / (vmax - vmin), 0, 1)


def _pad_to_square(arr: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Pad 2D array to a square canvas for easier side-by-side viewing."""
    h, w = arr.shape
    if h == w:
        return arr
    side = max(h, w)
    out = np.full((side, side), fill, dtype=arr.dtype)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = arr
    return out


def _extract_plane(arr3d: np.ndarray, axis: int, idx: int) -> np.ndarray:
    if axis == 0:
        return arr3d[idx, :, :]
    if axis == 1:
        return arr3d[:, idx, :]
    return arr3d[:, :, idx]


def _slice_indices_for_axis(mask3d: np.ndarray, axis: int, k: int = 5) -> List[int]:
    """Pick informative slices (around object extents), fallback to uniform."""
    depth = mask3d.shape[axis]
    reduced = np.any(mask3d, axis=tuple(i for i in range(3) if i != axis))
    nz = np.where(reduced)[0]
    if len(nz) == 0:
        return np.linspace(0, depth - 1, k, dtype=int).tolist()
    lo, hi = int(nz.min()), int(nz.max())
    if lo == hi:
        return [lo] * k
    return np.linspace(lo, hi, k, dtype=int).tolist()


def _overlay_single_mask(base: np.ndarray, mask: np.ndarray, color: str) -> np.ndarray:
    """Create RGB overlay for a single mask channel on grayscale base."""
    base = _normalize_slice_for_display(base).astype(np.float32)
    mask = mask.astype(bool)
    rgb = np.stack([base, base, base], axis=-1)
    alpha = 0.45
    if color == "red":
        rgb[mask, 0] = np.clip((1 - alpha) * rgb[mask, 0] + alpha * 1.0, 0, 1)
        rgb[mask, 1] = np.clip((1 - alpha) * rgb[mask, 1], 0, 1)
        rgb[mask, 2] = np.clip((1 - alpha) * rgb[mask, 2], 0, 1)
    else:  # green
        rgb[mask, 1] = np.clip((1 - alpha) * rgb[mask, 1] + alpha * 1.0, 0, 1)
        rgb[mask, 0] = np.clip((1 - alpha) * rgb[mask, 0], 0, 1)
        rgb[mask, 2] = np.clip((1 - alpha) * rgb[mask, 2], 0, 1)
    return rgb


def _build_slice_montage(
    volume: np.ndarray,
    mask3d: np.ndarray,
    axis: int,
    k: int = 5,
    color: str = "red",
    indices: List[int] = None,
) -> np.ndarray:
    if indices is None:
        indices = _slice_indices_for_axis(mask3d, axis=axis, k=k)
    tiles = []
    for idx in indices:
        base = _extract_plane(volume, axis, idx)
        mask = _extract_plane(mask3d, axis, idx)
        base = _pad_to_square(base, fill=float(np.min(base)))
        mask = _pad_to_square(mask.astype(np.uint8), fill=0).astype(bool)
        tiles.append(_overlay_single_mask(base, mask, color=color))
    return np.concatenate(tiles, axis=1)


def save_qualitative_comparison(
    volume: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    save_path: str,
    subject_id: str,
    modality: str,
    text_prompt: str,
    dice: float,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(21, 10))
    fig.suptitle(
        (
            f"{subject_id} | {modality} | prompt='{text_prompt}' | Dice={dice:.4f}\n"
            "Top row: Prediction (red) | Bottom row: GT (green)"
        ),
        fontsize=12,
    )

    view_defs = [("Axial", 0), ("Coronal", 1), ("Sagittal", 2)]
    for col, (view_name, axis) in enumerate(view_defs):
        # Use the same slice indices for Pred/GT to make visual comparison fair.
        shared_indices = _slice_indices_for_axis(gt_mask, axis=axis, k=5)
        pred_montage = _build_slice_montage(
            volume, pred_mask, axis=axis, k=5, color="red", indices=shared_indices
        )
        axes[0, col].imshow(pred_montage, interpolation="nearest", aspect="auto")
        axes[0, col].set_title(f"Prediction {view_name} (5 cuts)", fontsize=10)
        axes[0, col].axis("off")

        gt_montage = _build_slice_montage(
            volume, gt_mask, axis=axis, k=5, color="green", indices=shared_indices
        )
        axes[1, col].imshow(gt_montage, interpolation="nearest", aspect="auto")
        axes[1, col].set_title(f"GT {view_name} (5 cuts)", fontsize=10)
        axes[1, col].axis("off")

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate(
    loader: CVPR3DDataLoader,
    exp_name: str,
    checkpoint_path: str = None,
    detector_checkpoint_path: str = None,
    tracker_checkpoint_path: str = None,
    load_from_hf: bool = True,
    max_annotations: int = None,
    qual_per_modality: int = 0,
    img_size: int = None,
    save_predictions: bool = False,
    prediction_dir: str = None,
    shard_id: int = 0,
    num_shards: int = 1,
    assembly_mode: str = "confidence",
    voting: bool = True,
    voting_cap: int = DEFAULT_CAP,
    spacing_order: str = "xyz",
):
    """voting: cross-view label voting on semantic CT/MR/PET volumes (drsam3.voting); the per-volume
    metrics are then those of the voted label map, and the axial-only values are kept in *_axial columns.
    Voting needs confidence assembly and is skipped with assembly_mode="overwrite".
    spacing_order: order of the stored spacing values; MedSegFM NPZs store (x, y, z) for (Z, Y, X) arrays."""
    if voting and assembly_mode != "confidence":
        print("[eval] cross-view label voting builds on confidence assembly; disabled for label-order assembly")
        voting = False
    if spacing_order not in ("xyz", "zyx"):
        raise ValueError("spacing_order must be xyz or zyx")
    save_dir = exp_name if exp_name else "."
    if Path(save_dir).exists() and any(Path(save_dir).iterdir()):
        raise FileExistsError("Evaluation output directory must be empty")
    prediction_root = prediction_dir if prediction_dir else os.path.join(save_dir, "predictions")
    if save_predictions and Path(prediction_root).exists() and any(Path(prediction_root).iterdir()):
        raise FileExistsError("Prediction directory is not empty; choose a new evaluation output")
    os.makedirs(save_dir, exist_ok=True)
    Path(save_dir, "assembly_protocol.json").write_text(json.dumps({
        "assembly_mode": assembly_mode, "score_policy": SCORE_POLICY,
        "tie_break": "lowest_positive_class_id",
        "gt_present_only": getattr(loader, "gt_present_only", False),
        "cross_view_label_voting": {"enabled": bool(voting), "modalities": "CT, MR, PET (semantic volumes)",
                                    "cap": voting_cap, "spacing_order": spacing_order} if voting else {"enabled": False},
    }, indent=2) + "\n")
    qualitative_root = os.path.join(save_dir, "qualitative")
    os.makedirs(qualitative_root, exist_ok=True)
    detailed_rows = []
    saved_predictions = 0

    if img_size is None:
        img_size = 1008 if detector_checkpoint_path is None else 504
    pipeline = CVPR3DImagePipeline(
        checkpoint_path=checkpoint_path,
        detector_checkpoint_path=detector_checkpoint_path,
        tracker_checkpoint_path=tracker_checkpoint_path,
        load_from_hf=load_from_hf,
        img_size=img_size,
    )

    print(f"Starting evaluation of {len(loader)} samples...\n")

    all_dice = defaultdict(list)
    modality_dice = defaultdict(list)
    modality_dice_tp = defaultdict(list)
    modality_nsd = defaultdict(list)
    modality_instance_f1 = defaultdict(list)
    # Volume-level metrics on the assembled label map.
    modality_vol_dsc = defaultdict(list)
    modality_vol_nsd = defaultdict(list)
    modality_vol_f1 = defaultdict(list)
    modality_vol_dsc_tp = defaultdict(list)
    volume_rows = []
    saved_qual_count = defaultdict(int)
    valid_samples = 0
    skipped_samples = 0
    failed_cases = []

    for i in trange(len(loader), desc="Evaluating"):
        item_dict, subject_id = loader.get_item(i)
        if item_dict is None or item_dict["volume"] is None:
            skipped_samples += 1
            continue

        valid_samples += 1
        volume = item_dict["volume"]
        modality = item_dict.get("modality", "Unknown")
        annotations = item_dict["annotations"]
        annotation_labels = item_dict.get("annotation_labels", {})
        official_class_ids = item_dict.get("class_ids", [])
        instance_label = item_dict.get("instance_label", 0)
        raw_masks = item_dict.get("raw_masks", None)
        spacing = item_dict.get("spacing", np.array([1.0, 1.0, 1.0]))

        pending_paint = []
        semantic_assembly = None
        # Cross-view label voting: axial per-prompt masks kept sparsely, off-axis passes after the axial pass.
        claims = AxialClaims(volume.shape) if voting and int(instance_label) == 0 and voting_applies(modality) else None
        view_prompts = []
        score_records = []
        assembled_class_ids = []
        volume_shape = volume.shape

        case_failed = False
        # Snapshot per-annotation aggregates so an incomplete case can be rolled back entirely.
        per_ann_lists = (all_dice, modality_dice, modality_dice_tp, modality_nsd, modality_instance_f1)
        snapshot = (len(detailed_rows), [{k: len(v) for k, v in d.items()} for d in per_ann_lists])
        for ann_idx, (text_prompt, mask) in enumerate(annotations.items()):
            if max_annotations is not None and ann_idx >= max_annotations:
                break

            assert volume.shape == mask.shape, f"Shape mismatch: volume={volume.shape}, mask={mask.shape}"

            try:
                output = pipeline.process_3d(volume, text_prompt)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                # Record the incomplete case and keep the shard running; the case is
                # excluded from volume metrics and listed in failed_cases.csv.
                failed_cases.append({"sample_id": subject_id, "modality": modality, "ann_idx": ann_idx,
                                     "text_prompt": text_prompt, "error": "CUDA OOM"})
                case_failed = True
                break
            pred_labels = output["masks"]
            if isinstance(pred_labels, torch.Tensor):
                pred_labels = pred_labels.cpu().numpy()
            pred_labels = np.asarray(pred_labels)
            pred_mask = pred_labels > 0

            if isinstance(mask, torch.Tensor):
                mask = mask.cpu().numpy()
            gt_mask = mask > 0

            assert pred_mask.shape == gt_mask.shape, f"Shape mismatch: pred={pred_mask.shape}, gt={gt_mask.shape}"
            # A prompted class absent from this reference volume is not scored per prompt;
            # its prediction still enters the assembled label map and the volume metrics.
            dice = nsd = inst_f1 = float("nan")
            if gt_mask.any():
                dice = float(compute_3d_dice(pred_mask, gt_mask))
                all_dice[text_prompt].append(dice)
                modality_dice[modality].append(dice)
                if pred_mask.any():
                    modality_dice_tp[modality].append(dice)

                nsd = float(compute_nsd(pred_mask, gt_mask))
                modality_nsd[modality].append(nsd)

                if instance_label == 1 and raw_masks is not None:
                    inst_f1 = float(compute_instance_f1(pred_mask, raw_masks > 0))
                    modality_instance_f1[modality].append(inst_f1)

            label_id = annotation_labels.get(text_prompt, "")
            lid_int = int(label_id) if label_id not in ("", None) else None
            if int(instance_label) == 0 and lid_int is not None:
                if semantic_assembly is None:
                    semantic_assembly = SemanticAssembler(pred_mask.shape, assembly_mode)
                semantic_assembly.add(lid_int, pred_mask, output.get("scores"))
                if claims is not None:
                    claims.add(lid_int, pred_mask, output["scores"])
                    view_prompts.append((lid_int, text_prompt))

            if lid_int is not None:
                pending_paint.append((lid_int, pred_labels.copy() if int(instance_label) == 1 else None))
                if lid_int not in assembled_class_ids:
                    assembled_class_ids.append(lid_int)
            prediction_path = ""
            if save_predictions:
                prediction_path = os.path.abspath(
                    os.path.join(
                        prediction_root,
                        modality,
                        _sanitize_filename(subject_id),
                        f"ann_{ann_idx:03d}__label_{label_id if label_id != '' else 'na'}__{_sanitize_filename(text_prompt)}.npz",
                    )
                )
                if int(instance_label) == 0 and lid_int is not None and output.get("scores") is not None:
                    digest = save_scored_mask(prediction_path, pred_mask, output["scores"], lid_int)
                    score_records.append({"label_id": lid_int, "z_start": 0, "path": Path(prediction_path).name, "sha256": digest})
                else:
                    save_packed_mask(pred_mask, prediction_path)
                saved_predictions += 1

            detailed_rows.append(
                {
                    "sample_id": subject_id,
                    "modality": modality,
                    "ann_idx": ann_idx,
                    "label_id": label_id,
                    "text_prompt": text_prompt,
                    "dice": f"{dice:.8f}" if not np.isnan(dice) else "",
                    "nsd": f"{nsd:.8f}" if not np.isnan(nsd) else "",
                    "gt_present": int(bool(gt_mask.any())),
                    "instance_f1": f"{inst_f1:.8f}" if not np.isnan(inst_f1) else "",
                    "pred_voxels": int(pred_mask.sum()),
                    "gt_voxels": int(gt_mask.sum()),
                    "prediction_path": prediction_path,
                    "shard_id": shard_id,
                    "num_shards": num_shards,
                }
            )

            if qual_per_modality != 0 and (
                qual_per_modality < 0 or saved_qual_count[modality] < qual_per_modality
            ):
                qual_name = (
                    f"{_sanitize_filename(subject_id)}__"
                    f"ann_{ann_idx:03d}__"
                    f"{_sanitize_filename(text_prompt)}__dice_{dice:.4f}.png"
                )
                qual_path = os.path.join(qualitative_root, modality, qual_name)
                save_qualitative_comparison(
                    volume,
                    pred_mask,
                    gt_mask,
                    qual_path,
                    subject_id=subject_id,
                    modality=modality,
                    text_prompt=text_prompt,
                    dice=dice,
                )
                saved_qual_count[modality] += 1

        if case_failed:
            del detailed_rows[snapshot[0]:]
            for d, lengths in zip(per_ann_lists, snapshot[1]):
                for key in list(d):
                    del d[key][lengths.get(key, 0):]
            print(f"  [eval] {subject_id} incomplete (CUDA OOM); excluded from all metrics", flush=True)
            del pending_paint, item_dict, volume, annotations
            gc.collect()
            torch.cuda.empty_cache()
            continue

        assembled_seg = None
        volume_metric_class_ids = official_class_ids if max_annotations is None else assembled_class_ids
        if volume_shape is not None and (pending_paint or volume_metric_class_ids):
            assembled_seg = np.zeros(volume_shape, dtype=np.int32)
            if int(instance_label) == 1:
                # Instances: 6-connected components of each prompt's foreground.
                next_offset = 0
                for _lid_int, pred_arr in sorted(pending_paint, key=lambda t: t[0]):
                    labels, _ = _connected_components_6(np.asarray(pred_arr) > 0)
                    labels = labels.astype(np.int32, copy=False)
                    if int(labels.max()) <= 0:
                        continue
                    positive = labels > 0
                    labels = labels.astype(np.int32, copy=False)
                    labels[positive] += next_offset
                    assembled_seg[positive] = labels[positive]
                    next_offset = int(assembled_seg.max())
            else:
                if semantic_assembly is not None:
                    assembled_seg = semantic_assembly.segmentation

        axial_seg, views, vote_info = None, None, {"voting": "off", "multi_claimed_voxels": "", "voting_changed_voxels": ""}
        if claims is not None and assembled_seg is not None and semantic_assembly is not None:
            vote_info = {"voting": "on", "multi_claimed_voxels": claims.multi_claimed(), "voting_changed_voxels": 0}
            if vote_info["multi_claimed_voxels"]:  # otherwise voting cannot change the label map
                sp = np.asarray(spacing, dtype=float).reshape(-1)
                try:
                    views = segment_views(pipeline, volume, sp[::-1] if spacing_order == "xyz" else sp,
                                          view_prompts, cap=voting_cap)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    failed_cases.append({"sample_id": subject_id, "modality": modality, "ann_idx": "",
                                         "text_prompt": "cross-view label voting", "error": "CUDA OOM"})
                    del detailed_rows[snapshot[0]:]
                    for d, lengths in zip(per_ann_lists, snapshot[1]):
                        for key in list(d):
                            del d[key][lengths.get(key, 0):]
                    print(f"  [eval] {subject_id} incomplete (CUDA OOM in voting); excluded from all metrics", flush=True)
                    del pending_paint, item_dict, volume, annotations, claims
                    gc.collect()
                    continue
                axial_seg = assembled_seg
                assembled_seg, vote_info["voting_changed_voxels"] = vote(claims, views["coronal"], views["sagittal"])
        del claims

        if save_predictions and assembled_seg is not None:
            assembled_dir = Path(save_dir, "assembled_predictions")
            assembled_dir.mkdir(exist_ok=True)
            np.savez_compressed(assembled_dir / f"{_sanitize_filename(subject_id)}.npz",
                                segs=assembled_seg.astype(prediction_dtype(assembled_seg)))
            if views is not None:  # off-axis label maps, so that voting can be redone from the saved predictions
                view_dir = Path(save_dir, "view_predictions")
                view_dir.mkdir(exist_ok=True)
                np.savez_compressed(view_dir / f"{_sanitize_filename(subject_id)}.npz",
                                    **{axis: seg.astype(prediction_dtype(seg)) for axis, seg in views.items()})
            if score_records:
                manifest_path = Path(prediction_path).parent / "manifest.json"
                publish_score_manifest(manifest_path.parent, {"schema_version": 1, "case_id": subject_id,
                    "shape": list(assembled_seg.shape), "score_policy": SCORE_POLICY,
                    "assembly_mode": assembly_mode, "records": score_records,
                    "labels": sorted(set(record["label_id"] for record in score_records))})

        # Official volume-level metrics on the assembled label map.
        if assembled_seg is not None and raw_masks is not None and volume_metric_class_ids:
            try:
                v_dsc, v_nsd, v_f1, v_dsc_tp = compute_volume_metrics(
                    raw_masks, assembled_seg, instance_label, volume_metric_class_ids, spacing,
                )
            except Exception as e:
                print(f"  [eval] volume metric failed for {subject_id}: {e!r}")
                v_dsc = v_nsd = v_f1 = v_dsc_tp = float("nan")
            if int(instance_label) == 0:
                if not math.isnan(v_dsc):
                    modality_vol_dsc[modality].append(v_dsc)
                if not math.isnan(v_nsd):
                    modality_vol_nsd[modality].append(v_nsd)
            else:
                if not math.isnan(v_f1):
                    modality_vol_f1[modality].append(v_f1)
                if not math.isnan(v_dsc_tp):
                    modality_vol_dsc_tp[modality].append(v_dsc_tp)
            a_dsc, a_nsd = v_dsc, v_nsd
            if axial_seg is not None and vote_info["voting_changed_voxels"]:
                try:
                    a_dsc, a_nsd, _, _ = compute_volume_metrics(
                        raw_masks, axial_seg, instance_label, volume_metric_class_ids, spacing,
                    )
                except Exception as e:
                    print(f"  [eval] axial volume metric failed for {subject_id}: {e!r}")
                    a_dsc = a_nsd = float("nan")
            volume_rows.append({
                "sample_id": subject_id,
                "modality": modality,
                "instance_label": int(instance_label),
                "n_class_ids": len(volume_metric_class_ids),
                "vol_dsc": "" if math.isnan(v_dsc) else f"{v_dsc:.6f}",
                "vol_nsd": "" if math.isnan(v_nsd) else f"{v_nsd:.6f}",
                "vol_f1": "" if math.isnan(v_f1) else f"{v_f1:.6f}",
                "vol_dsc_tp": "" if math.isnan(v_dsc_tp) else f"{v_dsc_tp:.6f}",
                **({"vol_dsc_axial": "" if math.isnan(a_dsc) else f"{a_dsc:.6f}",
                    "vol_nsd_axial": "" if math.isnan(a_nsd) else f"{a_nsd:.6f}"}
                   if vote_info["voting"] == "on" else {"vol_dsc_axial": "", "vol_nsd_axial": ""}),
                **vote_info,
                "shard_id": shard_id,
                "num_shards": num_shards,
            })
        del assembled_seg, axial_seg, views
        del pending_paint
        del item_dict
        del volume
        del annotations
        gc.collect()

    print("\n" + "=" * 50)
    print("Per Modality Results:")
    print("=" * 50)
    for modality in sorted(modality_dice.keys()):
        dice_scores = modality_dice[modality]
        dice_tp_scores = modality_dice_tp.get(modality, [])
        nsd_scores = modality_nsd.get(modality, [])
        f1_scores = modality_instance_f1.get(modality, [])
        line = f"{modality}: DSC={np.mean(dice_scores):.4f}+/-{np.std(dice_scores):.4f}"
        line += f" NSD={np.mean(nsd_scores):.4f}+/-{np.std(nsd_scores):.4f}"
        if f1_scores:
            line += f" F1={np.mean(f1_scores):.4f}+/-{np.std(f1_scores):.4f}({len(f1_scores)})"
        if dice_tp_scores:
            line += f" DSC_TP={np.mean(dice_tp_scores):.4f}+/-{np.std(dice_tp_scores):.4f}({len(dice_tp_scores)})"
        line += f" (n={len(dice_scores)})"
        print(line)
    print("=" * 50 + "\n")
    print(f"Valid samples: {valid_samples}, skipped samples: {skipped_samples}, failed cases: {len(failed_cases)}")
    if failed_cases:
        with open(os.path.join(save_dir, "failed_cases.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(failed_cases[0].keys()))
            writer.writeheader()
            writer.writerows(failed_cases)

    text_prompts = sorted(all_dice.keys())
    all_scores_flat = [score for scores in all_dice.values() for score in scores]

    header = [""] + text_prompts + ["all_dice"]
    mean_row = ["mean_dice"] + [
        float(np.mean(all_dice[k])) if len(all_dice[k]) > 0 else 0.0 for k in text_prompts
    ] + ([float(np.mean(all_scores_flat))] if len(all_scores_flat) > 0 else [0.0])
    std_row = ["std_dice"] + [
        float(np.std(all_dice[k])) if len(all_dice[k]) > 0 else 0.0 for k in text_prompts
    ] + ([float(np.std(all_scores_flat))] if len(all_scores_flat) > 0 else [0.0])

    text_csv_path = os.path.join(save_dir, "text_prompt_3d_dice_scores.csv")
    with open(text_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(mean_row)
        writer.writerow(std_row)
    print(f"Saved per-text Dice CSV to: {text_csv_path}")

    detail_csv_path = os.path.join(save_dir, "detailed_3d_results.csv")
    with open(detail_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "modality",
                "ann_idx",
                "label_id",
                "text_prompt",
                "dice",
                "nsd",
                "gt_present",
                "instance_f1",
                "pred_voxels",
                "gt_voxels",
                "prediction_path",
                "shard_id",
                "num_shards",
            ],
        )
        writer.writeheader()
        writer.writerows(detailed_rows)
    print(f"Saved detailed results CSV to: {detail_csv_path}")

    modality_csv_path = os.path.join(save_dir, "modality_3d_scores.csv")
    with open(modality_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["modality", "mean_dice", "std_dice", "mean_nsd", "std_nsd", "mean_instance_f1", "std_instance_f1", "mean_dice_tp", "std_dice_tp", "count", "count_tp", "instance_count"])
        for modality in sorted(modality_dice.keys()):
            dice_scores = modality_dice[modality]
            dice_tp_scores = modality_dice_tp.get(modality, [])
            nsd_scores = modality_nsd.get(modality, [])
            f1_scores = modality_instance_f1.get(modality, [])
            writer.writerow([
                modality,
                float(np.mean(dice_scores)) if dice_scores else 0.0,
                float(np.std(dice_scores)) if dice_scores else 0.0,
                float(np.mean(nsd_scores)) if nsd_scores else 0.0,
                float(np.std(nsd_scores)) if nsd_scores else 0.0,
                float(np.mean(f1_scores)) if f1_scores else "",
                float(np.std(f1_scores)) if f1_scores else "",
                float(np.mean(dice_tp_scores)) if dice_tp_scores else 0.0,
                float(np.std(dice_tp_scores)) if dice_tp_scores else 0.0,
                len(dice_scores),
                len(dice_tp_scores),
                len(f1_scores),
            ])
    print(f"Saved per-modality scores CSV to: {modality_csv_path}")

    # Volume-level outputs (the reported metrics).
    if volume_rows:
        vol_detail_path = os.path.join(save_dir, "volume_3d_results.csv")
        with open(vol_detail_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "sample_id", "modality", "instance_label", "n_class_ids",
                    "vol_dsc", "vol_nsd", "vol_f1", "vol_dsc_tp",
                    "vol_dsc_axial", "vol_nsd_axial", "voting", "multi_claimed_voxels", "voting_changed_voxels",
                    "shard_id", "num_shards",
                ],
            )
            writer.writeheader()
            writer.writerows(volume_rows)
        print(f"Saved per-volume results to: {vol_detail_path}")

        vol_summary_path = os.path.join(save_dir, "modality_3d_volume_scores.csv")
        with open(vol_summary_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "modality", "n_sem", "vol_mean_dsc", "vol_std_dsc",
                "vol_mean_nsd", "n_ins", "vol_mean_f1", "vol_std_f1", "vol_mean_dsc_tp",
            ])
            mods = sorted(set(list(modality_vol_dsc.keys()) + list(modality_vol_f1.keys())))
            for m in mods:
                sem_dsc = modality_vol_dsc.get(m, [])
                sem_nsd = modality_vol_nsd.get(m, [])
                ins_f1 = modality_vol_f1.get(m, [])
                ins_dsc_tp = modality_vol_dsc_tp.get(m, [])
                writer.writerow([
                    m, len(sem_dsc),
                    f"{float(np.mean(sem_dsc)):.4f}" if sem_dsc else "",
                    f"{float(np.std(sem_dsc)):.4f}" if sem_dsc else "",
                    f"{float(np.mean(sem_nsd)):.4f}" if sem_nsd else "",
                    len(ins_f1),
                    f"{float(np.mean(ins_f1)):.4f}" if ins_f1 else "",
                    f"{float(np.std(ins_f1)):.4f}" if ins_f1 else "",
                    f"{float(np.mean(ins_dsc_tp)):.4f}" if ins_dsc_tp else "",
                ])
        print(f"Saved per-modality volume scores to: {vol_summary_path}")

    all_dice_tp_flat = [s for scores in modality_dice_tp.values() for s in scores]
    all_nsd_flat = [s for scores in modality_nsd.values() for s in scores]
    all_f1_flat = [s for scores in modality_instance_f1.values() for s in scores]
    summary_csv_path = os.path.join(save_dir, "overall_3d_dice_summary.csv")
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["num_text_prompts", len(text_prompts)])
        writer.writerow(["num_eval_pairs", len(all_scores_flat)])
        writer.writerow(["mean_dice", float(np.mean(all_scores_flat)) if all_scores_flat else 0.0])
        writer.writerow(["std_dice", float(np.std(all_scores_flat)) if all_scores_flat else 0.0])
        writer.writerow(["mean_dice_tp", float(np.mean(all_dice_tp_flat)) if all_dice_tp_flat else 0.0])
        writer.writerow(["std_dice_tp", float(np.std(all_dice_tp_flat)) if all_dice_tp_flat else 0.0])
        writer.writerow(["num_tp_pairs", len(all_dice_tp_flat)])
        writer.writerow(["mean_nsd", float(np.mean(all_nsd_flat)) if all_nsd_flat else 0.0])
        writer.writerow(["std_nsd", float(np.std(all_nsd_flat)) if all_nsd_flat else 0.0])
        writer.writerow(["mean_instance_f1", float(np.mean(all_f1_flat)) if all_f1_flat else ""])
        writer.writerow(["num_instance_pairs", len(all_f1_flat)])
        writer.writerow(["valid_samples", valid_samples])
        writer.writerow(["skipped_samples", skipped_samples])
        writer.writerow(["saved_predictions", saved_predictions])
    print(f"Saved overall summary CSV to: {summary_csv_path}")
    if save_predictions:
        print(f"Saved packed predictions to: {prediction_root}")
    print(f"Saved qualitative visualizations to: {qualitative_root}")
    return failed_cases


if __name__ == "__main__":
    this_file = Path(__file__).resolve()
    project_root = this_file.parents[2]
    data_root = Path(os.environ.get("SAM3_CVPR_DATA_ROOT", project_root / "data" / "CVPR-BiomedSegFM_data"))

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True, help="Empty or new output directory")
    parser.add_argument("--modality", type=str, default="CT")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--detector_checkpoint_path", type=str, default=None)
    parser.add_argument("--tracker_checkpoint_path", type=str, default=None)
    parser.add_argument("--disable_hf_download", action="store_true")
    parser.add_argument("--max_annotations", type=int, default=None)
    parser.add_argument("--dataloader_length", type=int, default=None)
    parser.add_argument("--qual_per_modality", type=int, default=0,
                        help="Qualitative figures saved per modality (-1: all, 0: none)")
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--prediction_dir", type=str, default=None)
    parser.add_argument("--first_prompt_only", action="store_true")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--force_json_prompts", action=argparse.BooleanOptionalAction, default=True,
                        help="Prompt with the canonical class names of the class JSON (default)")
    parser.add_argument("--gt_present_only", action="store_true",
                        help="Only prompt classes present in the reference volume (uses the GT; for analysis only)")
    parser.add_argument("--assembly_mode", choices=("confidence", "overwrite"), default="confidence")
    parser.add_argument("--case_type", choices=("all", "semantic", "instance"), default="all",
                        help="Evaluate every volume, only semantic volumes, or only instance volumes")
    parser.add_argument(
        "--val_npz_path",
        type=str,
        default=str(data_root / "3D_val_npz"),
    )
    parser.add_argument(
        "--val_gt_path",
        type=str,
        default=str(data_root / "3D_val_gt" / "3D_val_gt_text"),
    )
    parser.add_argument(
        "--json_path",
        type=str,
        default=str(data_root / "CVPR25_TextSegFMData_with_class.json"),
    )
    parser.add_argument("--cuda_visible_devices", type=str, default=None)
    parser.add_argument("--voting", action=argparse.BooleanOptionalAction, default=True,
                        help="Cross-view label voting on semantic CT/MR/PET volumes (default on; --no-voting: axial only)")
    parser.add_argument("--voting_cap", type=int, default=DEFAULT_CAP,
                        help="Longest side of the isotropic grid of the coronal and sagittal passes")
    parser.add_argument("--spacing_order", choices=("xyz", "zyx"), default="xyz",
                        help="Order of the NPZ spacing values (MedSegFM: xyz)")
    parser.add_argument(
        "--disable_quadrant_split",
        action="store_true",
        help="Disable vessel quadrant split at inference (sets DISABLE_QUADRANT_SPLIT=1).",
    )
    args = parser.parse_args()

    if args.disable_quadrant_split:
        os.environ["DISABLE_QUADRANT_SPLIT"] = "1"

    # Respect launcher-level CUDA_VISIBLE_DEVICES if already set.
    if args.cuda_visible_devices is not None and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    loader = CVPR3DDataLoader(
        val_npz_path=args.val_npz_path,
        gt_npz_path=args.val_gt_path,
        json_path=args.json_path,
        modality=args.modality,
        length=args.dataloader_length,
        first_prompt_only=args.first_prompt_only,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        force_json_prompts=args.force_json_prompts,
        gt_present_only=args.gt_present_only,
        no_tumor={"all": None, "semantic": True, "instance": False}[args.case_type],
    )
    if len(loader) == 0:
        sys.exit(f"No volumes found for modality={args.modality!r} in {args.val_npz_path} "
                 "(use CT, MR, Ultrasound, PET or Microscopy)")
    failed = evaluate(
        loader,
        exp_name=args.exp_name,
        checkpoint_path=args.checkpoint_path,
        detector_checkpoint_path=args.detector_checkpoint_path,
        tracker_checkpoint_path=args.tracker_checkpoint_path,
        load_from_hf=(not args.disable_hf_download),
        max_annotations=args.max_annotations,
        qual_per_modality=args.qual_per_modality,
        img_size=args.img_size,
        save_predictions=args.save_predictions,
        prediction_dir=args.prediction_dir,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        assembly_mode=args.assembly_mode,
        voting=args.voting,
        voting_cap=args.voting_cap,
        spacing_order=args.spacing_order,
    )
    if failed:
        sys.exit(3)  # outputs are written; nonzero marks the shard as incomplete
