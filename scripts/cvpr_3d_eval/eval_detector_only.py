"""Detector-only (Dr.SAM3-D) 3D evaluation on CVPR-BiomedSegFM.

Each axial slice is segmented independently by the fine-tuned SAM3 detector. Slices
are batched and the image backbone runs once per batch for every prompt. Semantic
classes are assembled with confidence-based assembly (object score x pixel
probability, see drsam3.assembly) or, with --assembly_mode overwrite, by label
order. Instance volumes use 3D 6-connected components of each prompt's prediction
(microscopy vessels use the quadrant path of predict_submission and keep its
per-quadrant components).

Prompts: every official per-case prompt is run; the reference is used only for
scoring. --gt_present_only restricts prompts to classes present in the reference
volume (uses the GT; for analysis only).

Writes volume_3d_results.csv (one row per volume) and modality_3d_volume_scores.csv
(volume means per modality) under --exp_name.
"""

import argparse
import csv
import gc
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.segmentation import relabel_sequential

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drsam3.assembly import SemanticAssembler, object_prob_score_map  # noqa: E402
from scripts.cvpr_3d_eval.dataloader import CVPR3DDataLoader  # noqa: E402
from scripts.cvpr_3d_eval.eval import _connected_components_6, compute_volume_metrics  # noqa: E402
from scripts.cvpr_3d_eval.predict_submission import (  # noqa: E402
    DetectorOnly3DPipeline, force_fp32_prompt, is_oom_error, normalize_slice, should_quadrant_split)


def _batch_predictions(pipeline, state, prompt, n, h, w, amp):
    """Per-slice (union mask, confidence map) for one prompt over a batch of slices."""
    from sam3.model.data_misc import FindStage, interpolate

    device = pipeline.processor.device
    state["backbone_out"].update(pipeline.text_outputs(prompt, amp))
    find_stage = FindStage(img_ids=torch.arange(n, device=device, dtype=torch.long),
                           text_ids=torch.zeros(n, device=device, dtype=torch.long), input_boxes=None,
                           input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
    outputs = pipeline.processor.model.forward_grounding(
        backbone_out=state["backbone_out"], find_input=find_stage,
        geometric_prompt=pipeline.processor.model._get_dummy_prompt(num_prompts=n), find_target=None)
    probs = (outputs["pred_logits"].sigmoid() * outputs["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
    results = []
    for i in range(n):
        keep = probs[i] > pipeline.processor.confidence_threshold
        if not bool(keep.any()):
            results.append(None)
            continue
        pixel = interpolate(outputs["pred_masks"][i, keep].unsqueeze(1), (h, w), mode="bilinear",
                            align_corners=False).sigmoid()
        results.append(object_prob_score_map(pixel, probs[i, keep].float(), (h, w)))
    return results


def predict_slices(pipeline, volume, entries, amp, on_slice):
    """Run all (label_id, prompt) entries over the volume, sharing image batches."""
    z, batch_size = 0, pipeline.batch_size
    while z < volume.shape[0]:
        slices = [normalize_slice(volume[i]) for i in range(z, min(z + batch_size, volume.shape[0]))]
        h, w = slices[0].shape[:2]
        try:
            with torch.inference_mode(), torch.autocast("cuda", enabled=amp):
                state = pipeline.processor.set_image_batch([Image.fromarray(s).convert("RGB") for s in slices])
                chunk = [(lid, _batch_predictions(pipeline, state, prompt, len(slices), h, w, amp))
                         for lid, prompt in entries]
        except Exception as error:
            if not is_oom_error(error) or batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            print(f"  reducing batch_size to {batch_size} after CUDA OOM", flush=True)
            continue
        for lid, outs in chunk:  # commit only after every prompt of the batch succeeded
            for i, out in enumerate(outs):
                if out is not None:
                    on_slice(z + i, lid, *out)
        z += len(slices)


def evaluate_case(pipeline, item, assembly_mode):
    volume, gt = item["volume"], item["raw_masks"]
    instance = int(item.get("instance_label", 0)) == 1
    spacing = item.get("spacing", np.ones(3))
    entries = sorted((int(lid), text) for text, lid in item["annotation_labels"].items())
    if not instance:
        assembly = SemanticAssembler(volume.shape, assembly_mode)

        def paint(z, lid, mask, confidence):
            if assembly_mode == "overwrite":
                assembly.add(lid, mask[None], z_start=z)
            else:
                assembly.add(lid, mask[None], confidence[None], z_start=z)
        predict_slices(pipeline, volume, entries, pipeline.amp, paint)
        dsc, nsd, _, _ = compute_volume_metrics(gt, assembly.segmentation, 0, item["class_ids"], spacing)
        return {"vol_dsc": dsc, "vol_nsd": nsd, "vol_f1": float("nan"), "vol_dsc_tp": float("nan")}, len(entries)
    predictions = {}
    plain = [(lid, p) for lid, p in entries if not should_quadrant_split(p)]
    if plain:
        predictions = {lid: np.zeros(volume.shape, bool) for lid, _ in plain}

        def accumulate(z, lid, mask, _confidence):
            predictions[lid][z] |= mask
        predict_slices(pipeline, volume, plain, pipeline.amp, accumulate)
    for lid, prompt in entries:
        if should_quadrant_split(prompt):  # vessels: quadrant split, FP32
            predictions[lid] = np.asarray(pipeline.process_volume(volume, prompt,
                                                                  amp=pipeline.amp and not force_fp32_prompt(prompt)))
    instances = np.zeros(volume.shape, np.int32)
    offset = 0
    for lid in sorted(predictions):
        prediction = predictions[lid]
        if prediction.dtype == bool or int(prediction.max()) <= 1:
            labels, _ = _connected_components_6(prediction > 0)
        else:  # quadrant-stitched vessel labels are already per-quadrant 3D components
            labels = relabel_sequential(prediction.astype(np.int32, copy=False))[0]
        labels = labels.astype(np.int32, copy=False)
        if int(labels.max()) <= 0:
            continue
        positive = labels > 0
        instances[positive] = labels[positive] + offset
        offset = int(instances.max())
    _, _, f1, dsc_tp = compute_volume_metrics(gt, instances, 1, item["class_ids"], spacing)
    return {"vol_dsc": float("nan"), "vol_nsd": float("nan"), "vol_f1": f1, "vol_dsc_tp": dsc_tp}, len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp_name", required=True, help="Empty or new output directory")
    parser.add_argument("--modality", default=None, help="CT, MR, PET, Ultrasound or Microscopy (default: all)")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--val_npz_path", required=True)
    parser.add_argument("--val_gt_path", required=True)
    parser.add_argument("--json_path", required=True)
    parser.add_argument("--detector_checkpoint_path", required=True)
    parser.add_argument("--img_size", type=int, default=504)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--no_amp", action="store_true", help="Run in FP32 (default: bf16 autocast)")
    parser.add_argument("--assembly_mode", choices=("confidence", "overwrite"), default="confidence")
    parser.add_argument("--gt_present_only", action="store_true",
                        help="Only prompt classes present in the reference volume (uses the GT; for analysis only)")
    parser.add_argument("--case_type", choices=("all", "semantic", "instance"), default="all")
    parser.add_argument("--dataloader_length", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.exp_name)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    loader = CVPR3DDataLoader(val_npz_path=args.val_npz_path, gt_npz_path=args.val_gt_path, json_path=args.json_path,
                              modality=args.modality, length=args.dataloader_length, shard_id=args.shard_id,
                              num_shards=args.num_shards, force_json_prompts=True,
                              gt_present_only=args.gt_present_only,
                              no_tumor={"all": None, "semantic": True, "instance": False}[args.case_type])
    if len(loader) == 0:
        sys.exit(f"No volumes found for modality={args.modality!r} in {args.val_npz_path} "
                 "(use CT, MR, Ultrasound, PET or Microscopy)")
    pipeline = DetectorOnly3DPipeline(args.detector_checkpoint_path, args.img_size, 0.5, args.batch_size,
                                      not args.no_amp)
    rows, failed = [], []
    for index in range(len(loader)):
        start = time.perf_counter()
        item, case_id = loader.get_item(index)
        if item is None or item["volume"] is None:
            continue
        try:
            metrics, prompts = evaluate_case(pipeline, item, args.assembly_mode)
        except Exception as error:
            if not is_oom_error(error):
                raise
            torch.cuda.empty_cache()
            failed.append({"sample_id": case_id, "modality": item["modality"], "error": "CUDA OOM"})
            print(f"[{index + 1}/{len(loader)}] {case_id} CUDA OOM; excluded", flush=True)
            continue
        row = {"sample_id": case_id, "modality": item["modality"], "instance_label": int(item.get("instance_label", 0)),
               "n_class_ids": len(item["class_ids"]), "n_prompts": prompts,
               **{k: "" if np.isnan(v) else f"{v:.6f}" for k, v in metrics.items()},
               "seconds": f"{time.perf_counter() - start:.1f}"}
        rows.append(row)
        print(f"[{index + 1}/{len(loader)}] {case_id} prompts={prompts} {row['seconds']}s", flush=True)
        del item
        gc.collect()

    if rows:
        with (out / "volume_3d_results.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        by_modality = defaultdict(list)
        for row in rows:
            by_modality[row["modality"]].append(row)
        with (out / "modality_3d_volume_scores.csv").open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["modality", "n_semantic", "dsc", "nsd", "n_instance", "f1", "dsc_tp"])
            for modality, group in sorted(by_modality.items()):
                def mean(key):
                    values = [float(r[key]) for r in group if r[key] != ""]
                    return (f"{np.mean(values):.6f}" if values else ""), len(values)
                (dsc, n_sem), (nsd, _), (f1, n_inst), (dsc_tp, _) = mean("vol_dsc"), mean("vol_nsd"), mean("vol_f1"), mean("vol_dsc_tp")
                writer.writerow([modality, n_sem, dsc, nsd, n_inst, f1, dsc_tp])
    if failed:
        with (out / "failed_cases.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["sample_id", "modality", "error"])
            writer.writeheader()
            writer.writerows(failed)
        sys.exit(3)


if __name__ == "__main__":
    main()
