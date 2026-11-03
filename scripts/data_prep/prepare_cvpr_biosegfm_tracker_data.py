#!/usr/bin/env python3
"""Build the tracker training data (COCO-video format) from MedSegFM 3D volumes.

Each volume is split at its middle axial slice into two clips that start there
(lower half reversed), matching inference. Microscopy vessel volumes are also
split into four in-plane quadrants. Every class label (semantic) or instance ID
becomes one masklet: JPEG frames under train_video/ and val_video/, annotations in
annotations/{train,val}.coco.json.

    python scripts/data_prep/prepare_cvpr_biosegfm_tracker_data.py \
        --cvpr-root data/CVPR-BiomedSegFM_data --output-dir tracker_data
"""
import argparse
import json
import os
import re
from collections import OrderedDict
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm


IGNORE_DATASETS = {"MR_EMIDEC", "CT_CURVAS", "MR_HeadHaN"}


SPECIAL_RULE_DATASETS = {
    # Same dataset-specific label rules as the detector data generation.
    "CT_MedSegLiver",
    "MR_Spine2014",
    "CT_MedSegIVC",
    "MR_LiverTumor_LLD",
    "CT_DeepLesion",
    "CT_Aortic-Dissection",
    "CT_KidneyTumor",
    "CT_LungLesion",
    "CT_PancreasTumor",
    "CT_ColonTumor",
    "CT_AdrenalTumor",
    "CT_Spleen",
    "CT_LiverTumor",
    "CT_LymphNode",
    "CT_SegRap_HeadNeckTumor",
    "CT_TotalSeg-Ribs",
    "MR_CervicalCancer",
    "MR_ISLES",
    "MR_QIN-PROSTATE-Lesion",
    "MR_WMH",
    "Microscopy_nnucmm",
    "CT_COVID19-Infection",
    "CT_WholeBodyTumor",
    "CT_MedSeg",
}


SPECIAL_PROMPT_DATASETS = {
    # Val stems not covered by CVPR25_TextSegFMData_with_class.json.
    "CT_GTVpEnhance",
    "CT_GTVpNCCT",
    "MR_QIN-PROSTATE-Prostate",
}


def _should_quadrant_split(dataset_name):
    """Microscopy vessel volumes are split into in-plane quadrants, as at inference."""
    if os.environ.get("DISABLE_QUADRANT_SPLIT", "0") == "1":
        return False
    return dataset_name == "Microscopy_SELMA3D_vessel"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cvpr-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-subdir", default="3D_train_npz_all",
                        help="Training volumes (default: the full training set, as for the released tracker)")
    parser.add_argument("--val-subdir", default="3D_val_npz")
    parser.add_argument("--val-gt-subdir", default="3D_val_gt/3D_val_gt_text")
    parser.add_argument("--workers", type=int, default=min(16, cpu_count()))
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-val", type=int, default=0)
    parser.add_argument("--skip-volume-copy", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--only-dataset",
        action="append",
        default=[],
        help=(
            "Only prepare the named dataset. Can be passed multiple times. "
            "Useful with --merge-existing to patch-regenerate one dataset."
        ),
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help=(
            "Merge the newly prepared subset into existing annotation JSONs in "
            "--output-dir, replacing only --only-dataset videos/annotations."
        ),
    )
    return parser.parse_args()


def normalize_key(name):
    return name.lower().replace("-", "").replace("_", "")


def squeeze_volume(arr):
    while arr.ndim > 3:
        if arr.shape[-1] == 1:
            arr = arr.squeeze(-1)
        else:
            arr = arr[..., 0]
    return arr


def json_key_for_stem(stem):
    """Resolve file stems whose names differ from the metadata JSON keys."""
    s = stem.lower()
    if stem.startswith("CT_AbdTumor"):
        if "_adrenal_" in s:
            return "CT_AdrenalTumor"
        if "_colon_" in s:
            return "CT_ColonTumor"
        if "_case_" in s:
            return "CT_KidneyTumor"
        if "_hcc_" in s or "_hepaticvessel_" in s or "_liver_" in s:
            return "CT_LiverTumor"
        if "_pancreas_" in s:
            return "CT_PancreasTumor"
        if "_petct_" in s:
            return "CT_WholeBodyTumor"
        return None
    if stem.startswith("MR_Spider"):
        if s.endswith("_vet"):
            return "MR_Spider_Vertebrae"
        if s.endswith("_spi"):
            return "MR_Spider_Spine"
        if s.endswith("_ivd"):
            return "MR_Spider_IVD"
        return None
    if stem.startswith("Microscopy_SELMA3D"):
        if "_adplaques_" in s:
            return "Microscopy_SELMA3D_ADplaques"
        if "_cfos_" in s:
            return "Microscopy_SELMA3D_neural_activity_marker"
        if "_nuclei_" in s:
            return "Microscopy_SELMA3D_nuceus"
        if "_vessel_" in s:
            return "Microscopy_SELMA3D_vessel"
        return None
    if stem.startswith("MR_ISLES2022"):
        if "_adc_" in s:
            return "MR_ISLES_ADC"
        if "_dwi_" in s:
            return "MR_ISLES_DWI"
        return None
    for pref, key in (
        ("PET_autoPET", "autoPET"),
        ("MR_Head", "MR_HNTS-MRG_HeadTumor"),
        ("CT_LNQ", "CT_LymphNode"),
        ("MR_crossmoda", "MR_T1c_crossMoDA_Tumor_Cochlea"),
        ("CT_COVID-19-20-CT-SegChallenge", "CT_COVID19-Infection"),
        ("CT_COVID19-CT-Seg-Bench", "CT_COVID19-Infection"),
        ("CT_TCIA-LCTSC", "CT_ThoracicOrgans-TCIA-LCTSC"),
        ("MR_Heart", "MR_LeftAtrium"),
        ("CT_LungMasks", "CT_Lungs"),
    ):
        if stem.startswith(pref):
            return key
    return None


def infer_dataset_name(img_path, split_name, dataset_names):
    dataset_name_from_dir = img_path.parts[-2] if split_name == "train" and len(img_path.parts) >= 3 else None
    if dataset_name_from_dir in IGNORE_DATASETS:
        return dataset_name_from_dir
    if dataset_name_from_dir in dataset_names:
        return dataset_name_from_dir

    if split_name == "val":
        explicit = json_key_for_stem(img_path.stem)
        if explicit in dataset_names:
            return explicit
        for name in SPECIAL_PROMPT_DATASETS:
            if img_path.stem.startswith(name):
                return name

    if split_name == "train" and len(img_path.parts) >= 3:
        dataset_name = img_path.parts[-2]
        if dataset_name in dataset_names:
            return dataset_name
    stem_norm = normalize_key(img_path.stem)
    best = None
    best_len = -1
    for name in dataset_names:
        name_norm = normalize_key(name)
        if stem_norm.startswith(name_norm) and len(name_norm) > best_len:
            best = name
            best_len = len(name_norm)
    return best


def infer_modality(dataset_name, file_stem):
    if dataset_name:
        if dataset_name.startswith("US_"):
            return "Ultrasound"
        prefix = dataset_name.split("_", 1)[0]
        if prefix in {"CT", "MR", "PET", "Microscopy", "Ultrasound"}:
            return prefix
    prefix = file_stem.split("_", 1)[0]
    if prefix == "US":
        return "Ultrasound"
    if prefix in {"CT", "MR", "PET", "Microscopy", "Ultrasound"}:
        return prefix
    return "Unknown"


def normalize_volume(imgs):
    """Per-slice percentile normalization (matches inference pipeline)."""
    out = np.zeros_like(imgs, dtype=np.uint8)
    for i in range(imgs.shape[0]):
        s = imgs[i].astype(np.float64)
        low = np.percentile(s, 0.5)
        high = np.percentile(s, 99.5)
        if high > low:
            out[i] = np.clip((s - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    return out


def _expand_vessel_quadrants(imgs_norm, imgs_raw, gts):
    """Split (Z,H,W) into 4 spatial quadrants (q0=TL, q1=TR, q2=BL, q3=BR).

    Returns list of (imgs_norm_q, imgs_raw_q, gts_q, suffix, (y_off, x_off)).
    Floor-split: top/left get H//2, W//2 ; bottom/right get the remainder.
    """
    Z, H, W = imgs_norm.shape
    h_half, w_half = H // 2, W // 2
    spans = [
        ("_q0", 0, h_half, 0, w_half),
        ("_q1", 0, h_half, w_half, W),
        ("_q2", h_half, H, 0, w_half),
        ("_q3", h_half, H, w_half, W),
    ]
    out = []
    for suffix, y0, y1, x0, x1 in spans:
        out.append((
            imgs_norm[:, y0:y1, x0:x1],
            imgs_raw[:, y0:y1, x0:x1],
            gts[:, y0:y1, x0:x1],
            suffix,
            (y0, x0),
        ))
    return out


def special_category_name(dataset_name, file_stem):
    if dataset_name == "CT_MedSegLiver":
        return "Liver"
    if dataset_name == "MR_Spine2014":
        return "Spine"
    if dataset_name == "CT_MedSegIVC":
        return "Inferior Vena Cava"
    if dataset_name == "MR_LiverTumor_LLD":
        return "Liver Tumor"
    if dataset_name == "CT_DeepLesion":
        return "Lesion"
    if dataset_name == "CT_Aortic-Dissection":
        return "Aortic Dissection"
    if dataset_name == "CT_KidneyTumor":
        return "Kidney Tumor"
    if dataset_name == "CT_LungLesion":
        return "Lung Lesion"
    if dataset_name == "CT_PancreasTumor":
        return "Pancreas Tumor"
    if dataset_name == "CT_ColonTumor":
        return "Colon Tumor"
    if dataset_name == "CT_AdrenalTumor":
        return "Adrenal Tumor"
    if dataset_name == "CT_Spleen":
        return "Spleen"
    if dataset_name == "CT_LiverTumor":
        return "Liver Tumor"
    if dataset_name == "CT_LymphNode":
        return "Lymph Node"
    if dataset_name == "CT_SegRap_HeadNeckTumor":
        return "Head and Neck Tumor"
    if dataset_name == "CT_TotalSeg-Ribs":
        return "Ribs"
    if dataset_name == "MR_CervicalCancer":
        return "Cervical Cancer"
    if dataset_name and "MR_ISLES" in dataset_name:
        return "Stroke Lesion"
    if dataset_name == "MR_QIN-PROSTATE-Lesion":
        return "Prostate Lesion"
    if dataset_name and "MR_WMH" in dataset_name:
        return "White Matter Hyperintensity"
    if dataset_name == "Microscopy_nnucmm":
        return "Nuclei"
    if dataset_name == "CT_COVID19-Infection":
        return "COVID19 Infection"
    if dataset_name == "CT_WholeBodyTumor":
        return "Whole Body Tumor"
    if dataset_name == "CT_GTVpEnhance":
        return "Head-neck cancer"
    if dataset_name == "CT_GTVpNCCT":
        return "Head-neck cancer"
    if dataset_name == "MR_QIN-PROSTATE-Prostate":
        return "Prostate"
    if dataset_name and "autoPET" in dataset_name:
        return "PET Lesion"
    if dataset_name and "Microscopy" in dataset_name:
        return "Cell"
    if dataset_name == "CT_MedSeg":
        parts = file_stem.split("_")
        if len(parts) > 2 and parts[1] == "MedSeg":
            raw_cat_parts = parts[2:]
            if raw_cat_parts and (raw_cat_parts[-1].isdigit() or re.match(r"^case\d+$", raw_cat_parts[-1])):
                raw_cat_parts = raw_cat_parts[:-1]
            if raw_cat_parts:
                return " ".join(raw_cat_parts)
        match = re.search(r"CT_MedSeg([A-Za-z]+)", file_stem)
        if match:
            return match.group(1)
    return None


def is_instance_dataset(dataset_name, class_mapping):
    if dataset_name and "autoPET" in dataset_name:
        return True
    if dataset_name and "Microscopy" in dataset_name:
        return True
    if dataset_name in {
        "CT_KidneyTumor",
        "CT_LungLesion",
        "CT_PancreasTumor",
        "CT_ColonTumor",
        "CT_AdrenalTumor",
        "CT_Spleen",
        "CT_LiverTumor",
        "CT_LymphNode",
        "CT_COVID19-Infection",
        "CT_TotalSeg-Ribs",
        "CT_SegRap_HeadNeckTumor",
        "CT_WholeBodyTumor",
        "MR_CervicalCancer",
        "MR_QIN-PROSTATE-Lesion",
    }:
        return True
    if dataset_name and ("MR_ISLES" in dataset_name or "MR_WMH" in dataset_name):
        return True
    dataset_map = class_mapping.get(dataset_name)
    if not dataset_map:
        return False
    non_instance_keys = [k for k in dataset_map.keys() if k != "instance_label"]
    return len(non_instance_keys) == 1


def resolve_noun_phrase(dataset_name, label_val, file_stem, class_mapping):
    # Prefer the metadata JSON prompt text; use name-based fallback only for
    # datasets without metadata entries.
    if dataset_name in IGNORE_DATASETS:
        return None
    dataset_map = class_mapping.get(dataset_name, {})
    non_instance_keys = [k for k in dataset_map.keys() if k != "instance_label"]

    if is_instance_dataset(dataset_name, class_mapping):
        # Instance datasets keep each nonzero label_val as a separate volume
        # masklet/annotation. They usually share a single prompt/category.
        if len(non_instance_keys) == 1:
            value = dataset_map[non_instance_keys[0]]
            return value[0] if isinstance(value, list) and value else str(value)
        return special_category_name(dataset_name, file_stem)

    # Semantic (non-instance) datasets: resolve per label_val from JSON.
    label_key = str(int(label_val))
    if label_key in dataset_map:
        value = dataset_map[label_key]
        return value[0] if isinstance(value, list) and value else str(value)
    return special_category_name(dataset_name, file_stem)


def empty_rle(height, width):
    return {"size": [int(height), int(width)], "counts": ""}


def process_single(task):
    (
        split_name,
        img_path_str,
        gt_path_str,
        output_dir_str,
        dataset_names,
        class_mapping,
        skip_volume_copy,
        overwrite,
    ) = task
    img_path = Path(img_path_str)
    gt_path = Path(gt_path_str) if gt_path_str else img_path
    output_dir = Path(output_dir_str)
    results = []
    try:
        with np.load(img_path, allow_pickle=True) as data:
            imgs = squeeze_volume(data["imgs"])
            gts = squeeze_volume(data["gts"]) if gt_path == img_path else None
        if gt_path != img_path:
            with np.load(gt_path, allow_pickle=True) as data:
                gts = squeeze_volume(data["gts"])

        dataset_name = infer_dataset_name(img_path, split_name, dataset_names)
        if dataset_name in IGNORE_DATASETS:
            return results
        modality = infer_modality(dataset_name, img_path.stem)
        if dataset_name is None:
            dataset_name = f"{modality}_Unknown"

        # Axial slices only (axis 0), as for the detector data.
        imgs_norm = normalize_volume(imgs)
        split_idx = imgs_norm.shape[0] // 2
        base_parts = [
            (
                imgs_norm[: split_idx + 1][::-1],
                imgs[: split_idx + 1][::-1],
                gts[: split_idx + 1][::-1],
                "_part1",
            ),
            (imgs_norm[split_idx:], imgs[split_idx:], gts[split_idx:], "_part2"),
        ]

        if _should_quadrant_split(dataset_name):
            parts = []
            for imgs_uint8, imgs_raw, gts_part, base_suffix in base_parts:
                for q_imgs_norm, q_imgs_raw, q_gts, q_suffix, _offset in _expand_vessel_quadrants(
                    imgs_uint8, imgs_raw, gts_part
                ):
                    parts.append((q_imgs_norm, q_imgs_raw, q_gts, f"{base_suffix}{q_suffix}"))
        else:
            parts = base_parts

        for imgs_uint8, imgs_raw, gts_part, suffix in parts:
            if imgs_uint8.shape[0] == 0:
                continue
            video_name = f"{img_path.stem}{suffix}"
            height, width = imgs_uint8.shape[1], imgs_uint8.shape[2]
            is_instance = is_instance_dataset(dataset_name, class_mapping)
            unique_labels = np.unique(gts_part)
            unique_labels = unique_labels[unique_labels != 0]
            annotations = []

            for label_val in unique_labels:
                noun_phrase = resolve_noun_phrase(
                    dataset_name, label_val, img_path.stem, class_mapping
                )
                if noun_phrase is None:
                    continue
                # Volume-instance annotation: one label_val becomes one masklet
                # spanning all frames in this part/quadrant. Frames where this
                # instance is absent are represented by empty masks below.
                mask_vol = gts_part == label_val

                segmentations = []
                bboxes = []
                areas = []
                if is_instance and dataset_name not in class_mapping:
                    mask_vol = mask_vol.astype(bool)
                for frame_mask in mask_vol:
                    frame_mask = frame_mask.astype(np.uint8)
                    if frame_mask.sum() == 0:
                        segmentations.append(empty_rle(height, width))
                        bboxes.append([0, 0, 0, 0])
                        areas.append(0)
                        continue
                    rle_bytes = mask_utils.encode(np.asfortranarray(frame_mask))
                    bbox = mask_utils.toBbox(rle_bytes).tolist()
                    area = int(mask_utils.area(rle_bytes))
                    if isinstance(rle_bytes["counts"], bytes):
                        rle_bytes["counts"] = rle_bytes["counts"].decode("utf-8")
                    segmentations.append(rle_bytes)
                    bboxes.append(bbox)
                    areas.append(area)
                annotations.append(
                    {
                        "noun_phrase": noun_phrase,
                        "segmentations": segmentations,
                        "bboxes": bboxes,
                        "areas": areas,
                        "height": int(height),
                        "width": int(width),
                    }
                )

            if not annotations:
                continue

            video_dir = output_dir / f"{split_name}_video" / modality / dataset_name / video_name
            volume_dir = output_dir / f"{split_name}_volumes_3d" / modality / dataset_name
            volume_path = volume_dir / f"{video_name}.npz"
            if overwrite and video_dir.exists():
                for old_file in video_dir.glob("*.jpg"):
                    old_file.unlink()
            video_dir.mkdir(parents=True, exist_ok=True)
            if not skip_volume_copy:
                volume_dir.mkdir(parents=True, exist_ok=True)

            file_names = []
            for idx, frame in enumerate(imgs_uint8):
                file_name = f"{video_name}_{idx:04d}.jpg"
                frame_path = video_dir / file_name
                if overwrite or not frame_path.exists():
                    cv2.imwrite(str(frame_path), frame)
                file_names.append(
                    str(Path(f"{split_name}_video") / modality / dataset_name / video_name / file_name)
                )

            if not skip_volume_copy and (overwrite or not volume_path.exists()):
                np.savez_compressed(volume_path, imgs=imgs_raw, gts=gts_part)

            results.append(
                {
                    "video_meta": {
                        "video_name": video_name,
                        "file_names": file_names,
                        "height": int(height),
                        "width": int(width),
                        "length": int(imgs_uint8.shape[0]),
                    },
                    "annotations": annotations,
                }
            )
    except Exception as exc:
        results.append({"error": f"{img_path}: {exc}"})
    return results


def process_subset(split_name, file_pairs, output_dir, dataset_names, class_mapping, args, start_vid_id, start_ann_id, global_categories):
    output = {
        "info": {"description": f"CVPR-BioSegFM tracker data ({split_name})"},
        "videos": [],
        "annotations": [],
        "categories": [],
        "video_np_pairs": [],
    }
    tasks = [
        (
            split_name,
            str(img_path),
            str(gt_path) if gt_path else None,
            str(output_dir),
            dataset_names,
            class_mapping,
            args.skip_volume_copy,
            args.overwrite,
        )
        for img_path, gt_path in file_pairs
    ]
    if args.workers == 1:
        nested = [process_single(task) for task in tqdm(tasks, desc=f"prepare {split_name}")]
    else:
        with Pool(processes=args.workers) as pool:
            nested = list(
                tqdm(pool.imap(process_single, tasks), total=len(tasks), desc=f"prepare {split_name}")
            )

    next_vid_id = start_vid_id
    next_ann_id = start_ann_id
    video_np_pairs = {}
    for file_results in nested:
        for item in file_results:
            if "error" in item:
                print(item["error"])
                continue
            video_meta = item["video_meta"]
            video_meta["id"] = next_vid_id
            output["videos"].append(video_meta)
            for ann in item["annotations"]:
                noun_phrase = ann["noun_phrase"]
                if noun_phrase not in global_categories:
                    global_categories[noun_phrase] = len(global_categories) + 1
                category_id = global_categories[noun_phrase]
                output["annotations"].append(
                    {
                        "id": next_ann_id,
                        "segmentations": ann["segmentations"],
                        "bboxes": ann["bboxes"],
                        "areas": ann["areas"],
                        "iscrowd": 0,
                        "video_id": next_vid_id,
                        "height": ann["height"],
                        "width": ann["width"],
                        "category_id": category_id,
                        "noun_phrase": noun_phrase,
                    }
                )
                pair_key = (next_vid_id, category_id)
                if pair_key not in video_np_pairs:
                    video_np_pairs[pair_key] = {
                        "id": len(video_np_pairs) + 1,
                        "video_id": next_vid_id,
                        "category_id": category_id,
                        "noun_phrase": noun_phrase,
                        "num_masklets": 0,
                    }
                video_np_pairs[pair_key]["num_masklets"] += 1
                next_ann_id += 1
            next_vid_id += 1
    output["video_np_pairs"] = list(video_np_pairs.values())
    return output, next_vid_id, next_ann_id


def filter_pairs_by_dataset(split_name, file_pairs, dataset_names, only_datasets):
    if not only_datasets:
        return file_pairs
    out = []
    only_datasets = set(only_datasets)
    for item in file_pairs:
        img_path = item[0] if isinstance(item, tuple) else item
        dataset_name = infer_dataset_name(Path(img_path), split_name, dataset_names)
        if dataset_name in only_datasets:
            out.append(item)
    return out


def dataset_from_video(video_meta):
    file_names = video_meta.get("file_names") or []
    if not file_names:
        return None
    parts = Path(file_names[0]).parts
    # Tracker prep writes paths like:
    #   train_video/Microscopy/Microscopy_SELMA3D_vessel/<video>/<frame>.jpg
    if len(parts) >= 3 and parts[0].endswith("_video"):
        return parts[2]
    return None


def load_existing_categories(existing_data):
    categories = existing_data.get("categories", [])
    cat_by_name = {cat["name"]: int(cat["id"]) for cat in categories}
    next_cat_id = max(cat_by_name.values(), default=0) + 1
    return categories, cat_by_name, next_cat_id


def merge_existing_subset(existing_path, generated_data, only_datasets):
    """Replace only_datasets entries in an existing tracker COCO video JSON.

    Existing non-target videos/annotations keep their ids. Generated target
    videos/annotations are appended with fresh ids to avoid collisions.
    """
    only_datasets = set(only_datasets)
    print(f"[merge] loading existing {existing_path}")
    with open(existing_path, "r") as f:
        existing = json.load(f)

    categories, cat_by_name, next_cat_id = load_existing_categories(existing)
    generated_cat_by_id = {
        int(cat["id"]): cat["name"] for cat in generated_data.get("categories", [])
    }

    removed_video_ids = {
        int(video["id"])
        for video in existing.get("videos", [])
        if dataset_from_video(video) in only_datasets
    }
    kept_videos = [
        video for video in existing.get("videos", []) if int(video["id"]) not in removed_video_ids
    ]
    kept_annotations = [
        ann for ann in existing.get("annotations", []) if int(ann["video_id"]) not in removed_video_ids
    ]
    kept_pairs = [
        pair
        for pair in existing.get("video_np_pairs", [])
        if int(pair["video_id"]) not in removed_video_ids
    ]

    next_video_id = max((int(video["id"]) for video in existing.get("videos", [])), default=0) + 1
    next_ann_id = max((int(ann["id"]) for ann in existing.get("annotations", [])), default=0) + 1
    next_pair_id = max((int(pair["id"]) for pair in existing.get("video_np_pairs", [])), default=0) + 1

    old_to_new_video_id = {}
    new_videos = []
    for video in generated_data.get("videos", []):
        old_id = int(video["id"])
        new_video = dict(video)
        new_video["id"] = next_video_id
        old_to_new_video_id[old_id] = next_video_id
        new_videos.append(new_video)
        next_video_id += 1

    new_annotations = []
    new_pair_counts = OrderedDict()
    for ann in generated_data.get("annotations", []):
        old_video_id = int(ann["video_id"])
        if old_video_id not in old_to_new_video_id:
            continue
        noun_phrase = ann.get("noun_phrase") or generated_cat_by_id.get(int(ann["category_id"]))
        if noun_phrase not in cat_by_name:
            cat_by_name[noun_phrase] = next_cat_id
            categories.append({"id": next_cat_id, "name": noun_phrase})
            next_cat_id += 1
        category_id = cat_by_name[noun_phrase]

        new_ann = dict(ann)
        new_ann["id"] = next_ann_id
        new_ann["video_id"] = old_to_new_video_id[old_video_id]
        new_ann["category_id"] = category_id
        new_ann["noun_phrase"] = noun_phrase
        new_annotations.append(new_ann)
        next_ann_id += 1

        pair_key = (new_ann["video_id"], category_id, noun_phrase)
        new_pair_counts[pair_key] = new_pair_counts.get(pair_key, 0) + 1

    new_pairs = []
    for (video_id, category_id, noun_phrase), num_masklets in new_pair_counts.items():
        new_pairs.append(
            {
                "id": next_pair_id,
                "video_id": video_id,
                "category_id": category_id,
                "noun_phrase": noun_phrase,
                "num_masklets": num_masklets,
            }
        )
        next_pair_id += 1

    merged = dict(existing)
    merged["videos"] = kept_videos + new_videos
    merged["annotations"] = kept_annotations + new_annotations
    merged["video_np_pairs"] = kept_pairs + new_pairs
    merged["categories"] = categories

    tmp_path = existing_path.with_suffix(existing_path.suffix + ".tmp")
    print(
        "[merge] "
        f"removed videos={len(removed_video_ids)}, "
        f"removed annotations={len(existing.get('annotations', [])) - len(kept_annotations)}, "
        f"added videos={len(new_videos)}, added annotations={len(new_annotations)}"
    )
    print(f"[merge] writing {tmp_path}")
    with open(tmp_path, "w") as f:
        json.dump(merged, f, separators=(",", ":"))
    os.replace(tmp_path, existing_path)
    return {
        "videos": len(merged["videos"]),
        "annotations": len(merged["annotations"]),
        "categories": len(merged["categories"]),
    }


def main():
    args = parse_args()
    if args.merge_existing and not args.only_dataset:
        raise ValueError("--merge-existing requires at least one --only-dataset")
    cvpr_root = Path(args.cvpr_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = output_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    class_json_path = cvpr_root / "CVPR25_TextSegFMData_with_class.json"
    with open(class_json_path, "r") as f:
        class_mapping = json.load(f)
    dataset_names = list(
        dict.fromkeys(
            list(class_mapping.keys())
            + sorted(SPECIAL_RULE_DATASETS)
            + sorted(SPECIAL_PROMPT_DATASETS)
            + sorted(IGNORE_DATASETS)
        )
    )

    train_root = cvpr_root / args.train_subdir
    val_root = cvpr_root / args.val_subdir
    val_gt_root = cvpr_root / args.val_gt_subdir

    train_files = sorted(train_root.glob("*/*/*.npz"))
    if not train_files and not args.merge_existing:
        raise SystemExit(f"No training volumes found under {train_root} (expected <Modality>/<Dataset>/*.npz); "
                         "download them or set --train-subdir")
    val_gt_map = {path.stem: path for path in val_gt_root.glob("*.npz")}
    val_files = []
    for img_path in sorted(val_root.glob("*.npz")):
        gt_path = val_gt_map.get(img_path.stem)
        if gt_path is not None:
            val_files.append((img_path, gt_path))
    train_files = [(path, path) for path in train_files]

    if args.only_dataset:
        train_files = filter_pairs_by_dataset(
            "train", train_files, dataset_names, args.only_dataset
        )
        val_files = filter_pairs_by_dataset(
            "val", val_files, dataset_names, args.only_dataset
        )
        print(
            f"Preparing only datasets={args.only_dataset}: "
            f"train_files={len(train_files)}, val_files={len(val_files)}"
        )
    if args.max_train > 0:
        train_files = train_files[: args.max_train]
    if args.max_val > 0:
        val_files = val_files[: args.max_val]
    if args.max_train > 0 or args.max_val > 0:
        print(f"After max limits: train_files={len(train_files)}, val_files={len(val_files)}")

    global_categories = {}
    train_data, next_vid_id, next_ann_id = process_subset(
        "train",
        train_files,
        output_dir,
        dataset_names,
        class_mapping,
        args,
        1,
        1,
        global_categories,
    )
    val_data, _, _ = process_subset(
        "val",
        val_files,
        output_dir,
        dataset_names,
        class_mapping,
        args,
        next_vid_id,
        next_ann_id,
        global_categories,
    )

    categories = [{"id": cat_id, "name": name} for name, cat_id in global_categories.items()]
    train_data["categories"] = categories
    val_data["categories"] = categories

    if args.merge_existing:
        train_counts = merge_existing_subset(
            ann_dir / "train.coco.json", train_data, args.only_dataset
        )
        val_counts = merge_existing_subset(
            ann_dir / "val.coco.json", val_data, args.only_dataset
        )
    else:
        with open(ann_dir / "train.coco.json", "w") as f:
            json.dump(train_data, f)
        with open(ann_dir / "val.coco.json", "w") as f:
            json.dump(val_data, f)
        train_counts = {
            "videos": len(train_data["videos"]),
            "annotations": len(train_data["annotations"]),
            "categories": len(categories),
        }
        val_counts = {
            "videos": len(val_data["videos"]),
            "annotations": len(val_data["annotations"]),
            "categories": len(categories),
        }
    with open(ann_dir / "summary.json", "w") as f:
        json.dump(
            {
                "train_videos": train_counts["videos"],
                "train_annotations": train_counts["annotations"],
                "val_videos": val_counts["videos"],
                "val_annotations": val_counts["annotations"],
                "categories": max(train_counts["categories"], val_counts["categories"]),
                "cvpr_root": str(cvpr_root),
                "output_dir": str(output_dir),
                "only_dataset": args.only_dataset,
                "merge_existing": args.merge_existing,
            },
            f,
            indent=2,
        )
    print(output_dir)


if __name__ == "__main__":
    main()
