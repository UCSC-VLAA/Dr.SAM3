"""Helpers for building the 2D detector dataset (COCO format) from 3D volumes.

Used by prepare_cvpr_biosegfm_detector_data.py: category registry from the class
JSON, dataset-specific label rules, axial slicing with RLE masks, and the
quadrant patch split for dense images.
"""
import json
import os
import re
from collections import Counter

import cv2
import numpy as np
from pycocotools import mask as mask_utils

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
RANDOM_SEED = 42

MAX_PATCH_DEPTH = 4
MIN_PATCH_SIDE = 64

MODALITY_ALIASES = {
    "ct": "CT",
    "mr": "MR",
    "mri": "MR",
    "pet": "PET",
    "ultrasound": "Ultrasound",
    "us3d": "Ultrasound",
    "us": "Ultrasound",
    "microscopy": "Microscopy",
}

# Special categories that special_rules creates - register up front so
# IDs are deterministic across train/eval runs.
SPECIAL_CATEGORY_NAMES = [
    "Liver", "Spine", "Inferior Vena Cava", "Liver Tumor", "Lesion", "Aortic Dissection",
    "Kidney Tumor", "Lung Lesion", "Pancreas Tumor", "Colon Tumor", "Adrenal Tumor",
    "Spleen", "Lymph Node", "Ribs", "Cervical Cancer", "Stroke Lesion", "Prostate Lesion",
    "White Matter Hyperintensity", "Nuclei", "COVID19 Infection",
]


def canonicalize_modality(modality):
    return MODALITY_ALIASES.get(modality.lower(), modality)


# --------------------------------------------------------------------------
# CategoryManager
# --------------------------------------------------------------------------
class CategoryManager:
    def __init__(self, json_path):
        self.dataset_json_map = {}
        self.id_to_name_map = {}
        self.dataname_to_instance_label = {}
        self.cat_id_counter = 1
        self._load_initial_json(json_path)

    def _load_initial_json(self, json_path):
        with open(json_path, "r") as f:
            class_data = json.load(f)
        for dataset_name, info in class_data.items():
            self.dataset_json_map[dataset_name] = {}
            for key, val in info.items():
                if key == "instance_label":
                    self.dataname_to_instance_label[dataset_name] = int(val)
                    continue
                if isinstance(val, list) and len(val) > 0:
                    primary_name = val[0]
                else:
                    primary_name = str(val)
                global_id = self.get_or_create_id(primary_name)
                self.dataset_json_map[dataset_name][int(key)] = global_id

    def get_or_create_id(self, name):
        for existing_id, existing_name in self.id_to_name_map.items():
            if existing_name == name:
                return existing_id
        current_id = self.cat_id_counter
        self.id_to_name_map[current_id] = name
        self.cat_id_counter += 1
        return current_id

    def get_dataset_map(self, dataset_name):
        return self.dataset_json_map.get(dataset_name, None)

    def get_id_to_name_map(self):
        return self.id_to_name_map


def register_special_categories(cat_manager):
    for cat_name in SPECIAL_CATEGORY_NAMES:
        cat_manager.get_or_create_id(cat_name)


def init_cat_manager(class_json_path):
    """Deterministic init - call from both train and eval to get matching cat IDs."""
    cm = CategoryManager(class_json_path)
    register_special_categories(cm)
    return cm


# --------------------------------------------------------------------------
# Mask / image utilities
# --------------------------------------------------------------------------
def encode_rle(binary_mask):
    fortran_binary = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_utils.encode(fortran_binary)
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def normalize_image(img_slice):
    lower = np.percentile(img_slice, 0.5)
    upper = np.percentile(img_slice, 99.5)
    img_slice = np.clip(img_slice, lower, upper)
    denom = upper - lower
    if denom == 0:
        denom = 1e-8
    img_slice = (img_slice - lower) / denom * 255.0
    return img_slice.astype(np.uint8)


def split_connected_components(binary_mask, min_area=1):
    if binary_mask.sum() == 0:
        return []
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    masks = []
    for label_idx in range(1, num_labels):
        if stats[label_idx, cv2.CC_STAT_AREA] < min_area:
            continue
        mask = (labels == label_idx).astype(np.uint8)
        if np.any(mask):
            masks.append(mask)
    return masks or [binary_mask]


def separate_islands(binary_mask, max_interval=50):
    """Separate disconnected islands; merge groups closer than max_interval px."""
    if binary_mask.sum() == 0:
        return []
    num_labels, labels, _, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if num_labels <= 1:
        return []
    island_indices = list(range(1, num_labels))
    if len(island_indices) == 1:
        return [binary_mask]

    island_groups = []
    used = set()
    for i in island_indices:
        if i in used:
            continue
        current_group = [i]
        used.add(i)
        changed = True
        while changed:
            changed = False
            for j in island_indices:
                if j in used:
                    continue
                for group_island in current_group:
                    dist = np.linalg.norm(centroids[j] - centroids[group_island])
                    if dist <= max_interval:
                        current_group.append(j)
                        used.add(j)
                        changed = True
                        break
        island_groups.append(current_group)

    separated_masks = []
    for group in island_groups:
        group_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        for island_idx in group:
            group_mask[labels == island_idx] = 1
        separated_masks.append(group_mask)
    return separated_masks


def split_binary_mask_instances(dataset_name, binary_mask):
    if dataset_name == "Microscopy_SELMA3D_vessel":
        separated_masks = separate_islands(binary_mask, max_interval=3)
        return separated_masks or [binary_mask]
    return split_connected_components(binary_mask)


# --------------------------------------------------------------------------
# Special rules for datasets without JSON entries
# --------------------------------------------------------------------------
def get_special_rule_datasets():
    return {
        "CT_MedSegLiver", "MR_Spine2014", "CT_MedSegIVC", "MR_LiverTumor_LLD",
        "CT_DeepLesion", "CT_Aortic-Dissection",
        "CT_KidneyTumor", "CT_LungLesion", "CT_PancreasTumor", "CT_ColonTumor",
        "CT_AdrenalTumor", "CT_Spleen", "CT_LiverTumor", "CT_LymphNode",
        "CT_SegRap_HeadNeckTumor",
        "CT_TotalSeg-Ribs", "MR_CervicalCancer", "MR_ISLES", "MR_QIN-PROSTATE-Lesion",
        "MR_WMH", "Microscopy_nnucmm", "CT_COVID19-Infection",
        "CT_WholeBodyTumor",
    }


def handle_special_rules(dataset_name, file_stem, cat_manager):
    ignore_list = {"MR_EMIDEC", "CT_CURVAS", "MR_HeadHaN"}
    if dataset_name in ignore_list:
        return None

    category_name = None
    if dataset_name == "CT_MedSegLiver":
        category_name = "Liver"
    elif dataset_name == "MR_Spine2014":
        category_name = "Spine"
    elif dataset_name == "CT_MedSegIVC":
        category_name = "Inferior Vena Cava"
    elif dataset_name == "MR_LiverTumor_LLD":
        category_name = "Liver Tumor"
    elif dataset_name == "CT_DeepLesion":
        category_name = "Lesion"
    elif dataset_name == "CT_Aortic-Dissection":
        category_name = "Aortic Dissection"
    elif dataset_name == "CT_KidneyTumor":
        category_name = "Kidney Tumor"
    elif dataset_name == "CT_LungLesion":
        category_name = "Lung Lesion"
    elif dataset_name == "CT_PancreasTumor":
        category_name = "Pancreas Tumor"
    elif dataset_name == "CT_ColonTumor":
        category_name = "Colon Tumor"
    elif dataset_name == "CT_AdrenalTumor":
        category_name = "Adrenal Tumor"
    elif dataset_name == "CT_Spleen":
        category_name = "Spleen"
    elif dataset_name == "CT_LiverTumor":
        category_name = "Liver Tumor"
    elif dataset_name == "CT_LymphNode":
        category_name = "Lymph Node"
    elif dataset_name == "CT_SegRap_HeadNeckTumor":
        category_name = "Head and Neck Tumor"
    elif dataset_name == "CT_TotalSeg-Ribs":
        category_name = "Ribs"
    elif dataset_name == "MR_CervicalCancer":
        category_name = "Cervical Cancer"
    elif "MR_ISLES" in dataset_name:
        category_name = "Stroke Lesion"
    elif dataset_name == "MR_QIN-PROSTATE-Lesion":
        category_name = "Prostate Lesion"
    elif "MR_WMH" in dataset_name:
        category_name = "White Matter Hyperintensity"
    elif dataset_name == "Microscopy_nnucmm":
        category_name = "Nuclei"
    elif dataset_name == "CT_COVID19-Infection":
        category_name = "COVID19 Infection"
    elif dataset_name == "CT_MedSeg":
        parts = file_stem.split("_")
        if len(parts) > 2 and parts[1] == "MedSeg":
            raw_cat_parts = parts[2:]
            if raw_cat_parts and (raw_cat_parts[-1].isdigit() or re.match(r"^case\d+$", raw_cat_parts[-1])):
                raw_cat_parts = raw_cat_parts[:-1]
            category_name = " ".join(raw_cat_parts)
        if not category_name:
            match = re.search(r"CT_MedSeg([A-Za-z]+)", file_stem)
            if match:
                category_name = match.group(1)

    if category_name:
        cat_id = cat_manager.get_or_create_id(category_name)
        return {1: cat_id, 255: cat_id}
    return None


def get_file_json_map(cat_manager, dataset_name, file_stem):
    json_map = cat_manager.get_dataset_map(dataset_name)
    if json_map:
        return json_map
    return handle_special_rules(dataset_name, file_stem, cat_manager)


# --------------------------------------------------------------------------
# Instance-segmentation helpers
# --------------------------------------------------------------------------
def is_instance_dataset(dataset_name, local_label_map, special_rule_datasets):
    if dataset_name == "autoPET" or "Microscopy" in dataset_name:
        return True
    if dataset_name in special_rule_datasets or any(
        ds in dataset_name for ds in special_rule_datasets
    ):
        return True
    return len(local_label_map) == 1


def get_present_category_ids(gts, dataset_name, local_label_map, special_rule_datasets):
    if local_label_map is None:
        return set()
    if is_instance_dataset(dataset_name, local_label_map, special_rule_datasets):
        unique_vals = np.unique(gts)
        if np.any(unique_vals > 0):
            return {list(local_label_map.values())[0]}
        return set()
    cat_ids = set()
    for label_val in np.unique(gts):
        if label_val != 0 and int(label_val) in local_label_map:
            cat_ids.add(local_label_map[int(label_val)])
    return cat_ids


# --------------------------------------------------------------------------
# Volume → axial 2D slices
# --------------------------------------------------------------------------
def slice_volume_axial(
    imgs,
    gts,
    dataset_name,
    canonical_modality,
    base_name,
    local_label_map,
    instance_label,
    special_rule_datasets,
    relative_path_prefix,
    *,
    skip_empty_slices=True,
    save_image_callback=None,
):
    """Slice a 3D volume along axial axis and produce (image_info, anns) pairs.

    save_image_callback(file_name, img_uint8): if provided, writes the image to disk.
    Returns list of (image_info, annotations).
    """
    is_instance_seg = is_instance_dataset(dataset_name, local_label_map, special_rule_datasets)
    num_slices = imgs.shape[0]
    samples = []

    for i in range(num_slices):
        img_slice = imgs[i, :, :]
        gt_slice = gts[i, :, :]

        if skip_empty_slices and img_slice.max() == 0:
            continue

        img_uint8 = normalize_image(img_slice)
        file_name = f"{base_name}_ax_{i:04d}.jpg"
        relative_path = f"{relative_path_prefix}/{file_name}"

        if is_instance_seg:
            default_cat_id = list(local_label_map.values())[0]
            labels_present = [v for v in np.unique(gt_slice) if v != 0]
        else:
            default_cat_id = None
            labels_present = [
                v for v in np.unique(gt_slice)
                if v != 0 and int(v) in local_label_map
            ]

        if len(labels_present) == 0:
            # slice without targets: kept as a negative example
            if save_image_callback is not None:
                save_image_callback(file_name, img_uint8)
            samples.append((
                {
                    "file_name": relative_path,
                    "width": int(img_uint8.shape[1]),
                    "height": int(img_uint8.shape[0]),
                    "dataset": dataset_name,
                    "modality": canonical_modality,
                    "volume_name": base_name,
                },
                [],
            ))
            continue

        slice_anns = []
        for label_val in labels_present:
            binary_mask = (gt_slice == label_val).astype(np.uint8)
            global_id = default_cat_id if is_instance_seg else local_label_map[int(label_val)]
            for mask in split_binary_mask_instances(dataset_name, binary_mask):
                rle = encode_rle(mask)
                slice_anns.append({
                    "category_id": global_id,
                    "segmentation": rle,
                    "bbox": mask_utils.toBbox(rle).tolist(),
                    "area": float(mask_utils.area(rle)),
                    "iscrowd": 0,
                    "instance_label": int(instance_label),
                })

        if len(slice_anns) == 0:
            continue

        if save_image_callback is not None:
            save_image_callback(file_name, img_uint8)
        samples.append((
            {
                "file_name": relative_path,
                "width": int(img_uint8.shape[1]),
                "height": int(img_uint8.shape[0]),
                "dataset": dataset_name,
                "modality": canonical_modality,
                "volume_name": base_name,
            },
            slice_anns,
        ))

    return samples


# --------------------------------------------------------------------------
# COCO output writer
# --------------------------------------------------------------------------
def merge_and_assign_ids(per_volume_results):
    """per_volume_results: list of [(image_info, anns), ...] per volume.
    Returns (merged_images, merged_anns) with global ids assigned.
    """
    merged_images = []
    merged_anns = []
    next_image_id = 1
    next_ann_id = 1
    for results in per_volume_results:
        for img_info, anns in results:
            img_info["id"] = next_image_id
            merged_images.append(img_info)
            for ann in anns:
                ann["id"] = next_ann_id
                ann["image_id"] = next_image_id
                merged_anns.append(ann)
                next_ann_id += 1
            next_image_id += 1
    return merged_images, merged_anns


def write_coco_json(json_save_path, images, annotations, cat_manager, description):
    json_save_path.parent.mkdir(parents=True, exist_ok=True)
    categories = [
        {"supercategory": "medical_object", "id": cat_id, "name": cat_name}
        for cat_id, cat_name in sorted(cat_manager.get_id_to_name_map().items())
    ]
    coco_output = {
        "info": {"description": description, "year": 2026},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    print(f"[{description}] writing JSON to {json_save_path}")
    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(coco_output, f, ensure_ascii=False)
    return coco_output


# --------------------------------------------------------------------------
# Patch split post-pass
#
# For each image with >PATCH_SPLIT_THRESHOLD annotations of a single category
# (and every Microscopy_SELMA3D_vessel image), add 4 quadrant patches as extra
# COCO entries. The dense originals are kept, as for the released detector.
# --------------------------------------------------------------------------
PATCH_SPLIT_THRESHOLD = 200  # detector query budget per image


def _rle_crop_to_patch(rle, y0, y1, x0, x1):
    m = mask_utils.decode(rle)
    patch = m[y0:y1, x0:x1].copy()
    if not np.any(patch):
        return None
    patch = np.asfortranarray(patch)
    return mask_utils.encode(patch)


def _bbox_from_binary_mask(patch_mask):
    ys, xs = np.where(patch_mask > 0)
    if len(xs) == 0:
        return None
    x, y = int(xs.min()), int(ys.min())
    w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
    return [float(x), float(y), float(w), float(h)]


FORCE_SPLIT_DATASETS = {"Microscopy_SELMA3D_vessel"}


def _split_patch_anns(anns, y0, y1, x0, x1):
    """Crop each annotation to the patch region, dropping anns that vanish."""
    patch_h, patch_w = y1 - y0, x1 - x0
    out = []
    for ann in anns:
        seg = ann.get("segmentation")
        if seg is None:
            continue
        cropped = _rle_crop_to_patch(seg, y0, y1, x0, x1)
        if cropped is None:
            continue
        patch_mask = mask_utils.decode(cropped)
        bbox = _bbox_from_binary_mask(patch_mask)
        if bbox is None:
            continue
        counts = cropped["counts"]
        out.append({
            "category_id": ann["category_id"],
            "segmentation": {
                "counts": counts.decode("utf-8") if isinstance(counts, bytes) else counts,
                "size": [patch_h, patch_w],
            },
            "bbox": bbox,
            "area": float(patch_mask.sum()),
            "iscrowd": ann.get("iscrowd", 0),
            "instance_label": ann.get("instance_label", 0),
        })
    return out


def _max_cat_count(anns):
    return max(Counter(a["category_id"] for a in anns).values(), default=0)


def _split_image_recursive(
    img_meta, anns, pil_img, output_img_root,
    threshold, max_depth, force_split, depth,
):
    """Recursive split. force_split only applies at depth==0.

    Returns list of (final_img_meta, final_anns) for the produced patches.
    Saves the cropped image to disk for every produced patch.
    """
    H, W = img_meta["height"], img_meta["width"]
    needs_split = force_split or _max_cat_count(anns) > threshold
    can_split = depth < max_depth and min(H, W) >= MIN_PATCH_SIDE * 2

    if not (needs_split and can_split):
        if depth == 0:
            return []  # too small to split: keep only the original image
        patch_path = os.path.join(str(output_img_root), img_meta["file_name"])
        os.makedirs(os.path.dirname(patch_path), exist_ok=True)
        pil_img.save(patch_path, quality=95)
        return [(img_meta, anns)]

    h_half, w_half = H // 2, W // 2
    quadrants = [
        (0, h_half, 0, w_half, "p0"),
        (0, h_half, w_half, W, "p1"),
        (h_half, H, 0, w_half, "p2"),
        (h_half, H, w_half, W, "p3"),
    ]

    base_name = os.path.splitext(img_meta["file_name"])[0]
    parent_suffix = img_meta.get("patch_suffix", "")

    results = []
    for y0, y1, x0, x1, suffix in quadrants:
        patch_anns = _split_patch_anns(anns, y0, y1, x0, x1)
        if not patch_anns:
            continue
        patch_h, patch_w = y1 - y0, x1 - x0
        patch_fname = f"{base_name}_{suffix}.jpg"
        patch_pil = pil_img.crop((x0, y0, x1, y1))
        patch_meta = {
            "file_name": patch_fname,
            "width": patch_w,
            "height": patch_h,
            "dataset": img_meta.get("dataset", ""),
            "modality": img_meta.get("modality", ""),
            "volume_name": img_meta.get("volume_name", ""),
            "patch_suffix": f"{parent_suffix}_{suffix}".strip("_"),
        }
        # Beyond depth 0, only count-based threshold drives further splits.
        results.extend(_split_image_recursive(
            patch_meta, patch_anns, patch_pil, output_img_root,
            threshold, max_depth, force_split=False, depth=depth + 1,
        ))
    return results


def apply_patch_split_to_coco(
    coco_data, img_root, output_img_root,
    threshold=PATCH_SPLIT_THRESHOLD,
    force_split_datasets=None,
    max_depth=MAX_PATCH_DEPTH,
):
    """Append 4-quadrant patches for densely-annotated images.

    Mutates coco_data in place (extends images/annotations).
    Saves cropped image files under output_img_root using the original
    relative paths + `_p{0..3}` suffix; suffixes stack on recursion
    (e.g. `_p0_p3` after 2 splits).

    Behavior:
      - Images with `dataset` in `force_split_datasets` always split at least
        once at depth 0 (regardless of count). After the forced split, each
        resulting quadrant is re-checked with the count threshold and split
        again if still over (recursive, capped by `max_depth`).
      - All other images split only when at least one category exceeds
        `threshold`; recursion stops as soon as a quadrant is under threshold.
      - Recursion is bounded by `max_depth` and a minimum side of
        `MIN_PATCH_SIDE * 2` pixels.

    Returns (n_added_images, n_added_anns).
    """
    from collections import defaultdict
    from PIL import Image

    if force_split_datasets is None:
        force_split_datasets = FORCE_SPLIT_DATASETS

    img_anns = defaultdict(list)
    for ann in coco_data["annotations"]:
        img_anns[ann["image_id"]].append(ann)

    cat_count_per_img = defaultdict(lambda: defaultdict(int))
    for ann in coco_data["annotations"]:
        cat_count_per_img[ann["image_id"]][ann["category_id"]] += 1

    img_map = {img["id"]: img for img in coco_data["images"]}
    candidate_ids = set()
    for img_id, img in img_map.items():
        if img_id not in img_anns:
            continue
        if img.get("dataset", "") in force_split_datasets:
            candidate_ids.add(img_id)
            continue
        for n in cat_count_per_img.get(img_id, {}).values():
            if n > threshold:
                candidate_ids.add(img_id)
                break

    if not candidate_ids:
        print(f"[patch-split] No candidates (threshold={threshold}, "
              f"force={sorted(force_split_datasets)}). Nothing to add.")
        return 0, 0

    n_force = sum(
        1 for i in candidate_ids
        if img_map[i].get("dataset", "") in force_split_datasets
    )
    print(f"[patch-split] {len(candidate_ids)} candidates "
          f"({n_force} forced via dataset, {len(candidate_ids) - n_force} via "
          f"threshold={threshold}); max_depth={max_depth}")

    max_img_id = max(img["id"] for img in coco_data["images"])
    max_ann_id = max(ann["id"] for ann in coco_data["annotations"])
    next_img_id = max_img_id + 1
    next_ann_id = max_ann_id + 1

    new_images = []
    new_annotations = []

    for img_id in tqdm_safe(sorted(candidate_ids), desc="patch-split"):
        img_meta = img_map[img_id]
        src_path = os.path.join(str(img_root), img_meta["file_name"])
        try:
            pil_img = Image.open(src_path)
        except Exception as e:
            print(f"[patch-split] WARN cannot open {src_path}: {e}")
            continue

        force = img_meta.get("dataset", "") in force_split_datasets
        produced = _split_image_recursive(
            img_meta, img_anns[img_id], pil_img, output_img_root,
            threshold=threshold, max_depth=max_depth,
            force_split=force, depth=0,
        )

        for patch_meta, patch_anns in produced:
            patch_meta["id"] = next_img_id
            new_images.append(patch_meta)
            for a in patch_anns:
                a["id"] = next_ann_id
                a["image_id"] = next_img_id
                new_annotations.append(a)
                next_ann_id += 1
            next_img_id += 1

    coco_data["images"].extend(new_images)
    coco_data["annotations"].extend(new_annotations)
    print(f"[patch-split] added {len(new_images)} patch images, "
          f"{len(new_annotations)} annotations")
    return len(new_images), len(new_annotations)


def tqdm_safe(it, **kw):
    try:
        from tqdm import tqdm
        return tqdm(it, **kw)
    except ImportError:
        return it


def analyze_coco_stats(coco_data, split_name):
    subfolders = set()
    for img in coco_data["images"]:
        parts = img["file_name"].split("/")
        if len(parts) >= 2:
            subfolders.add(parts[1])
        else:
            subfolders.add(img.get("dataset", "?"))
    active_cat_ids = set()
    image_ids_with_anns = set()
    for ann in coco_data["annotations"]:
        active_cat_ids.add(ann["category_id"])
        image_ids_with_anns.add(ann["image_id"])
    print(f"\n>> {split_name} STATISTICS <<")
    print(f"  - Total Images: {len(coco_data['images'])}")
    print(f"  - Total Annotations: {len(coco_data['annotations'])}")
    print(f"  - Subfolders: {len(subfolders)}")
    print(f"  - Unique Categories: {len(active_cat_ids)}")
    print(f"  - Zero-annotation Images: {sum(1 for img in coco_data['images'] if img['id'] not in image_ids_with_anns)}")
    return subfolders, active_cat_ids
