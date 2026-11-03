"""Build the 2D detector training set (COCO format) from MedSegFM 3D volumes.

Every non-blank axial slice becomes a JPEG image with COCO RLE instance annotations
(slices without targets are kept as negatives); categories are the canonical class
names of the class JSON.
A second annotation file, train_with_patches.coco.json (used for training), adds
four-quadrant patches of images with more than 200 annotations of one class and of
every microscopy vessel image.

The released detector was trained on the full training set:

    python scripts/data_prep/prepare_cvpr_biosegfm_detector_data.py \\
        --cvpr-root data/CVPR-BiomedSegFM_data --train-subdir 3D_train_npz_all \\
        --output-dir data/detector_2d_coco

Output: <output-dir>/<split>_images/<Modality>/<Dataset>/*.jpg and
<output-dir>/annotations/<split>.coco.json (+ train_with_patches.coco.json).
"""
import argparse
import copy
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector_data_common import (  # noqa: E402
    RANDOM_SEED,
    canonicalize_modality,
    init_cat_manager,
    get_special_rule_datasets,
    get_file_json_map,
    handle_special_rules,
    slice_volume_axial,
    merge_and_assign_ids,
    write_coco_json,
    analyze_coco_stats,
    get_present_category_ids,
    apply_patch_split_to_coco,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cvpr-root", default="data/CVPR-BiomedSegFM_data",
                   help="Contains the training volumes and CVPR25_TextSegFMData_with_class.json")
    p.add_argument("--train-subdir", default="3D_train_npz_all",
                   help="Volumes to slice: <Modality>/<Dataset>/*.npz with imgs and gts "
                        "(3D_train_npz_all or the 10%% coreset 3D_train_npz_random_10percent_16G)")
    p.add_argument("--output-dir", default="data/detector_2d_coco")
    p.add_argument("--split", default="train", help="Output split name; patches are added for 'train' only")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--no-save-images", dest="save_images", action="store_false",
                   help="Write the annotation files only")
    return p.parse_args()


def process_single_volume(task):
    file_path, json_map, save_root, instancelabel_map, special_rule_datasets, save_images, skip_empty_slices = task

    dataset_name = file_path.parent.name
    modality_raw = file_path.parent.parent.name
    canonical_modality = canonicalize_modality(modality_raw)
    base_name = file_path.stem

    if json_map is None:
        return []

    instance_label = instancelabel_map.get(dataset_name, 0)
    if canonical_modality == "Microscopy":
        instance_label = 1

    save_dir = save_root / modality_raw / dataset_name
    if save_images:
        save_dir.mkdir(parents=True, exist_ok=True)

    try:
        with np.load(file_path) as data:
            keys = list(data.keys())
            img_key = "imgs" if "imgs" in keys else "image"
            gt_key = "gts" if "gts" in keys else "label"
            if img_key not in keys or gt_key not in keys:
                return []
            imgs = np.array(data[img_key])
            gts = np.array(data[gt_key])
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []

    def save_cb(file_name, img_uint8):
        if save_images:
            cv2.imwrite(str(save_dir / file_name), img_uint8)

    relative_path_prefix = f"{modality_raw}/{dataset_name}"
    return slice_volume_axial(
        imgs=imgs,
        gts=gts,
        dataset_name=dataset_name,
        canonical_modality=canonical_modality,
        base_name=base_name,
        local_label_map=json_map,
        instance_label=instance_label,
        special_rule_datasets=special_rule_datasets,
        relative_path_prefix=relative_path_prefix,
        skip_empty_slices=skip_empty_slices,
        save_image_callback=save_cb,
    )


def check_missing_labels(all_files, cat_manager):
    print("\n[Pre-check] Scanning datasets for missing labels...")
    special_rule_datasets = get_special_rule_datasets()
    dataset_files = {}
    for f in all_files:
        ds_name = f.parent.name
        dataset_files.setdefault(ds_name, []).append(f)

    missing = []
    for ds_name, files in tqdm(dataset_files.items(), desc="Checking"):
        json_map = cat_manager.get_dataset_map(ds_name)
        if not json_map and len(files) > 0:
            json_map = get_file_json_map(cat_manager, ds_name, files[0].stem)
        if not json_map:
            missing.append(f"{ds_name} (No Map)")
            continue
        sample_files = random.sample(files, min(len(files), 5))
        ok = False
        for fpath in sample_files:
            try:
                file_json_map = get_file_json_map(cat_manager, ds_name, fpath.stem)
                with np.load(fpath) as data:
                    keys = list(data.keys())
                    gt_key = "gts" if "gts" in keys else "label"
                    if gt_key not in keys:
                        continue
                    gts = data[gt_key]
                if len(get_present_category_ids(gts, ds_name, file_json_map, special_rule_datasets)) > 0:
                    ok = True
                    break
            except Exception:
                continue
        if not ok:
            missing.append(f"{ds_name} (No matching labels in samples)")
    if missing:
        print("\n[WARN] Datasets without valid labels:")
        for n in sorted(missing):
            print(f"  - {n}")
    else:
        print("\n[OK] All datasets have valid labels.")


def main():
    args = parse_args()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    data_root = Path(args.cvpr_root) / args.train_subdir
    class_json_path = Path(args.cvpr_root) / "CVPR25_TextSegFMData_with_class.json"
    output_dir = Path(args.output_dir)
    train_img_dir = output_dir / f"{args.split}_images"
    train_json = output_dir / "annotations" / f"{args.split}.coco.json"

    if args.num_workers is not None:
        num_workers = args.num_workers
    else:
        num_workers = os.cpu_count() or 1
    num_workers = max(1, num_workers)

    print(f"[detector data] data_root={data_root}")
    print(f"[detector data] output_dir={output_dir}")
    print(f"[detector data] num_workers={num_workers}")

    cat_manager = init_cat_manager(class_json_path)
    print(f"[detector data] initialized {len(cat_manager.id_to_name_map)} categories")

    all_files = sorted(data_root.glob("**/*.npz"))
    print(f"[detector data] found {len(all_files)} 3D volumes")

    check_missing_labels(all_files, cat_manager)

    special_rule_datasets = get_special_rule_datasets()
    instancelabel_map = cat_manager.dataname_to_instance_label

    grouped = {}
    for f in all_files:
        grouped.setdefault(f.parent.name, []).append(f)

    tasks = []
    for ds_name, files in sorted(grouped.items()):
        json_map = cat_manager.get_dataset_map(ds_name)
        if not json_map and len(files) > 0:
            json_map = get_file_json_map(cat_manager, ds_name, files[0].stem)
        if not json_map:
            print(f"  [SKIP] {ds_name}: no JSON map and no special rule")
            continue
        for f in files:
            jmap = None if ds_name == "CT_MedSeg" else json_map
            if jmap is None:
                jmap = handle_special_rules(ds_name, f.stem, cat_manager)
            if jmap is None:
                continue
            tasks.append((
                f, jmap, train_img_dir, instancelabel_map, special_rule_datasets,
                args.save_images, True,
            ))

    print(f"[detector data] processing {len(tasks)} volumes (axial slices)")
    if args.save_images:
        train_img_dir.mkdir(parents=True, exist_ok=True)

    per_volume_results = []
    if num_workers == 1:
        for t in tqdm(tasks, desc="TRAIN"):
            per_volume_results.append(process_single_volume(t))
    else:
        try:
            with ProcessPoolExecutor(max_workers=num_workers) as ex:
                for r in tqdm(ex.map(process_single_volume, tasks), total=len(tasks), desc="TRAIN"):
                    per_volume_results.append(r)
        except PermissionError as e:
            print(f"[detector data] multiprocessing failed ({e}); falling back to threads")
            with ThreadPoolExecutor(max_workers=num_workers) as ex:
                for r in tqdm(ex.map(process_single_volume, tasks), total=len(tasks), desc="TRAIN"):
                    per_volume_results.append(r)

    images, annotations = merge_and_assign_ids(per_volume_results)
    coco = write_coco_json(train_json, images, annotations, cat_manager, args.split)
    analyze_coco_stats(coco, args.split)
    print(f"[detector data] done. JSON: {train_json}")
    if args.split != "train":
        return

    # Images with >200 annotations of one class (and all vessel images) also get
    # quadrant patches, so dense targets fit the detector's 200-query budget.
    if not args.save_images:
        print("[detector data] --no-save-images: skipping the patch split (it crops the saved images)")
        return
    patches_json = output_dir / "annotations" / "train_with_patches.coco.json"
    coco_with_patches = copy.deepcopy(coco)
    n_imgs, n_anns = apply_patch_split_to_coco(
        coco_with_patches,
        img_root=train_img_dir,
        output_img_root=train_img_dir,
    )
    write_coco_json(
        patches_json,
        coco_with_patches["images"],
        coco_with_patches["annotations"],
        cat_manager,
        "train + patches",
    )
    analyze_coco_stats(coco_with_patches, "train + patches")
    print(f"[detector data] patch-split done: +{n_imgs} images, +{n_anns} annotations")
    print(f"[detector data] patches JSON: {patches_json}")


if __name__ == "__main__":
    main()
