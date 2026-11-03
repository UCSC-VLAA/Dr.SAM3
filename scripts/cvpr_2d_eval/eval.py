import os
from pipeline import CVPRImagePipeline
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import csv
import cv2
import torch

def mask_to_bounding_box_cv2(mask):
    mask = np.array(mask, dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(mask)

    if w == 0 or h == 0:
        return None

    return [x, y, w, h]

def compute_dice(pred, gt):
    """Compute Dice Similarity Coefficient"""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    intersection = np.sum(pred & gt)
    return (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-6)

def visualize_result(save_name, image, pred_mask, gt_mask, subject_id, text_prompt, dice_score):
    """Visualize segmentation results"""
    subject_id = subject_id.replace("/", "_")
    text_prompt = text_prompt.replace("/", "_")

    save_root = os.path.join(save_name, subject_id)
    os.makedirs(save_root, exist_ok=True)

    import numpy as np

    # ---------- Fix mask shapes ----------
    # Convert to numpy
    pred_mask = np.array(pred_mask)
    gt_mask = np.array(gt_mask)

    # pred_mask: (1, H, W) -> (H, W)
    if pred_mask.ndim == 3:
        pred_mask = pred_mask.squeeze(0)
    elif pred_mask.ndim == 4:
        pred_mask = pred_mask.squeeze()

    # gt_mask: (1, H, W) -> (H, W)
    if gt_mask.ndim == 3:
        gt_mask = gt_mask.squeeze(0)
    elif gt_mask.ndim == 4:
        gt_mask = gt_mask.squeeze()

    # Ensure final shape is 2D, otherwise raise error
    assert pred_mask.ndim == 2, f"pred_mask must be 2D after squeeze, got shape {pred_mask.shape}"
    assert gt_mask.ndim == 2, f"gt_mask must be 2D after squeeze, got shape {gt_mask.shape}"
    # ------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title(f'{subject_id}\n{text_prompt}\nOriginal')
    axes[0].axis('off')

    # Ground Truth
    axes[1].imshow(image, cmap='gray')
    axes[1].imshow(gt_mask, alpha=0.8, cmap='Greens')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')

    # Prediction
    axes[2].imshow(image, cmap='gray')
    axes[2].imshow(pred_mask, alpha=0.8, cmap='Reds')
    axes[2].set_title(f'Prediction\nDice={dice_score:.3f}')
    axes[2].axis('off')

    plt.tight_layout()
    save_name = f"{save_root}/{text_prompt}_result.png"
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Visualization saved: {save_name}")

MIN_PATCH_SIZE = 64  # stop recursion if patch is too small
_patch_split_count = 0  # global counter: total split events (including recursive)
_patch_split_samples = 0  # counter: number of top-level samples that triggered split


def _should_patch_split(text_prompt):
    """Prompt-based patch-split trigger."""
    if os.environ.get("DISABLE_PATCH_SPLIT", "0") == "1":
        return False
    if not text_prompt:
        return False
    p = text_prompt.lower()
    return "microscopy" in p and "vessel" in p

def _infer_with_recursive_patch_split(
    pipeline, img_region, text_prompt, rgb_mode,
    use_bbox_geometric=False, bounding_boxes=None, label=None,
    depth=0, max_depth=3,
):
    """Run inference, recursively splitting into 4 patches if model is saturated."""
    global _patch_split_count, _patch_split_samples

    output, pil_image = pipeline.process_slice(
        slice_data=img_region,
        text_prompt=text_prompt,
        normalize=False,
        rgb_mode=rgb_mode,
        use_bbox_geometric=use_bbox_geometric if depth == 0 else False,
        box_input_xywh=bounding_boxes if depth == 0 else None,
        label=label if depth == 0 else None,
    )

    num_preds = len(output['masks'])
    H, W = img_region.shape[:2]

    if _should_patch_split(text_prompt) and depth < max_depth and min(H, W) >= MIN_PATCH_SIZE * 2:
        _patch_split_count += 1
        if depth == 0:
            _patch_split_samples += 1
        h_half, w_half = H // 2, W // 2
        pred_mask = np.zeros((H, W), dtype=bool)
        for y0, y1, x0, x1 in [(0, h_half, 0, w_half), (0, h_half, w_half, W),
                                 (h_half, H, 0, w_half), (h_half, H, w_half, W)]:
            patch_pred, _ = _infer_with_recursive_patch_split(
                pipeline, img_region[y0:y1, x0:x1], text_prompt, rgb_mode,
                depth=depth + 1, max_depth=max_depth,
            )
            pred_mask[y0:y1, x0:x1] |= patch_pred
        return pred_mask, pil_image
    elif num_preds > 0:
        pred = torch.any(output['masks'] > 0, dim=0).cpu().numpy()
        if pred.ndim == 3:
            pred = pred[0]
        return pred, pil_image
    else:
        return np.zeros((H, W), dtype=bool), pil_image


def evaluate(loader,
            exp_name: str,
            use_bbox_geometric: bool = False,
            model_checkpoint: str = None,
            visualize_save_dir: str = "",
            rgb_mode: str = "repeat",
            ):
    """Evaluation pipeline"""

    if model_checkpoint is None:
        img_size = 1008
    else:
        img_size = 504

    pipeline = CVPRImagePipeline(model_checkpoint=model_checkpoint, img_size=img_size)

    print(f"Starting evaluation of {len(loader)} samples...\n")

    global_iter = 0
    all_dice = defaultdict(list)
    from tqdm import trange
    for i in trange(len(loader), desc="Evaluating"):
        # Get data
        item_dict, has_mask, subject_id = loader.get_item(i, slice_idx=None)
        img_slice = np.array(item_dict['image_slice'])

        if len(img_slice.shape) == 3:
            img_slice = img_slice[:, :, 0]

        if not has_mask:
            print(f"{subject_id}: No label, skipping")
            continue

        annotations = item_dict['annotations']
        for text_prompt, masks in annotations.items():
            if isinstance(masks, list) == False:
                masks = [masks] # multi masks for instance segmentations.

            H, W = masks[0].shape

            if use_bbox_geometric:
                bounding_boxes = []
                for mask in masks:
                    bounding_boxes.append(torch.tensor(mask_to_bounding_box_cv2(mask)))
                label = True
                bounding_boxes = torch.stack(bounding_boxes, dim=0)
            else:
                bounding_boxes = None
                label = None

            pred_mask, pil_image = _infer_with_recursive_patch_split(
                pipeline, img_slice, text_prompt, rgb_mode,
                use_bbox_geometric, bounding_boxes, label,
            )

            ### mask gathering
            gt_mask = np.zeros_like(pred_mask)
            for mask in masks:
                gt_mask += mask > 0
            gt_mask = gt_mask > 0

            # Compute Dice
            dice = compute_dice(pred_mask, gt_mask)
            all_dice[text_prompt].append(dice)
            if global_iter < 5:
                visualize_result(os.path.join(exp_name, visualize_save_dir), pil_image, pred_mask, gt_mask, subject_id, text_prompt, dice)
            global_iter += 1


    global _patch_split_count, _patch_split_samples
    total_samples = global_iter
    pct = _patch_split_samples / total_samples * 100 if total_samples > 0 else 0
    print(f"\nPatch split: {_patch_split_samples}/{total_samples} samples ({pct:.1f}%), {_patch_split_count} total splits (trigger=microscopy+vessel prompt, max_depth=3)")
    _patch_split_count = 0
    _patch_split_samples = 0

    # Aggregate per-text stats
    text_prompts = sorted(all_dice.keys())
    all_scores_flat = [s for scores in all_dice.values() for s in scores]
    # Prepare rows
    header = [""] + text_prompts + ["all_dice"]
    mean_row = ["mean_dice"] + [
        float(np.mean(all_dice[k])) if len(all_dice[k]) > 0 else 0.0 for k in text_prompts
    ] + ([float(np.mean(all_scores_flat))] if len(all_scores_flat) > 0 else [0.0])
    std_row = ["std_dice"] + [
        float(np.std(all_dice[k])) if len(all_dice[k]) > 0 else 0.0 for k in text_prompts
    ] + ([float(np.std(all_scores_flat))] if len(all_scores_flat) > 0 else [0.0])
    # Save CSV
    save_dir = exp_name if exp_name else "."
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "text_prompt_dice_scores.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(mean_row)
        writer.writerow(std_row)
    print(f"Saved per-text Dice CSV to: {csv_path}")

    for text_prompt, dice_scores in all_dice.items():
        mean_dice = np.mean(dice_scores)
        std_dice = np.std(dice_scores)
        print(f"{text_prompt}: Mean Dice = {mean_dice:.4f}, Std Dice = {std_dice:.4f}")
