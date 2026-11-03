# COCOCustom is adapted from sam3/eval/cgf1_eval.py (Copyright (c) Meta Platforms, Inc. and affiliates).

"""Class-agnostic Dice / IoU evaluation for COCO-format segmentation predictions."""

import contextlib
import copy
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Union
from tqdm import tqdm
import numpy as np
import pycocotools.mask as maskUtils
from pycocotools.coco import COCO
@dataclass
class Metric:
    name: str
    image_level: bool = False

DICE_METRICS = [
    Metric(name="Dice"),          # Average Dice over all images
    Metric(name="Dice@0.5"),      # Dice with predictions thresholded at score 0.5
    Metric(name="IoU"),           # Average IoU
]

class COCOCustom(COCO):
    """COCO class from pycocotools with tiny modifications for speed"""

    def createIndex(self):
        # create index
        print("creating index...")
        anns, cats, imgs = {}, {}, {}
        imgToAnns, catToImgs = defaultdict(list), defaultdict(list)
        if "annotations" in self.dataset:
            for ann in self.dataset["annotations"]:
                imgToAnns[ann["image_id"]].append(ann)
                anns[ann["id"]] = ann

        if "images" in self.dataset:
            # MODIFICATION: do not reload imgs if they are already there
            if self.imgs:
                imgs = self.imgs
            else:
                for img in self.dataset["images"]:
                    imgs[img["id"]] = img
            # END MODIFICATION

        if "categories" in self.dataset:
            for cat in self.dataset["categories"]:
                cats[cat["id"]] = cat

        if "annotations" in self.dataset and "categories" in self.dataset:
            for ann in self.dataset["annotations"]:
                catToImgs[ann["category_id"]].append(ann["image_id"])

        print("index created!")

        # create class members
        self.anns = anns
        self.imgToAnns = imgToAnns
        self.catToImgs = catToImgs
        self.imgs = imgs
        self.cats = cats

    def loadRes(self, resFile):
        """
        Load result file and return a result api object.
        :param   resFile (str)     : file name of result file
        :return: res (obj)         : result api object
        """
        res = COCOCustom()
        res.dataset["info"] = copy.deepcopy(self.dataset.get("info", {}))
        # MODIFICATION: no copy
        # res.dataset['images'] = [img for img in self.dataset['images']]
        res.dataset["images"] = self.dataset["images"]
        # END MODIFICATION

        print("Loading and preparing results...")
        tic = time.time()
        if type(resFile) == str:
            with open(resFile) as f:
                anns = json.load(f)
        elif type(resFile) == np.ndarray:
            anns = self.loadNumpyAnnotations(resFile)
        else:
            anns = resFile

        assert type(anns) == list, "results in not an array of objects"
        annsImgIds = [ann["image_id"] for ann in anns]
        # MODIFICATION: faster and cached subset check
        if not hasattr(self, "img_id_set"):
            self.img_id_set = set(self.getImgIds())
        assert set(annsImgIds).issubset(
            self.img_id_set
        ), "Results do not correspond to current coco set"
        # END MODIFICATION
        if "caption" in anns[0]:
            imgIds = set([img["id"] for img in res.dataset["images"]]) & set(
                [ann["image_id"] for ann in anns]
            )
            res.dataset["images"] = [
                img for img in res.dataset["images"] if img["id"] in imgIds
            ]
            for id, ann in enumerate(anns):
                ann["id"] = id + 1
        elif "bbox" in anns[0] and not anns[0]["bbox"] == []:
            res.dataset["categories"] = copy.deepcopy(self.dataset["categories"])
            for id, ann in enumerate(anns):
                bb = ann["bbox"]
                x1, x2, y1, y2 = [bb[0], bb[0] + bb[2], bb[1], bb[1] + bb[3]]
                if not "segmentation" in ann:
                    ann["segmentation"] = [[x1, y1, x1, y2, x2, y2, x2, y1]]
                ann["area"] = bb[2] * bb[3]
                ann["id"] = id + 1
                ann["iscrowd"] = 0
        elif "segmentation" in anns[0]:
            res.dataset["categories"] = copy.deepcopy(self.dataset["categories"])
            for id, ann in enumerate(anns):
                # now only support compressed RLE format as segmentation results
                ann["area"] = maskUtils.area(ann["segmentation"])
                if not "bbox" in ann:
                    ann["bbox"] = maskUtils.toBbox(ann["segmentation"])
                ann["id"] = id + 1
                ann["iscrowd"] = 0
        elif "keypoints" in anns[0]:
            res.dataset["categories"] = copy.deepcopy(self.dataset["categories"])
            for id, ann in enumerate(anns):
                s = ann["keypoints"]
                x = s[0::3]
                y = s[1::3]
                x0, x1, y0, y1 = np.min(x), np.max(x), np.min(y), np.max(y)
                ann["area"] = (x1 - x0) * (y1 - y0)
                ann["id"] = id + 1
                ann["bbox"] = [x0, y0, x1 - x0, y1 - y0]
        print("DONE (t={:0.2f}s)".format(time.time() - tic))

        res.dataset["annotations"] = anns
        # MODIFICATION: inherit images
        res.imgs = self.imgs
        # END MODIFICATION
        res.createIndex()
        return res


class DiceEval(object):
    """
    Evaluator that computes standard Segmentation Dice Score.
    Follows the structure of CGF1Eval but simplified for Dice.
    """
    def __init__(self, coco_gt, coco_dt=None, iouType="segm"):
        self.coco_gt = coco_gt
        self.coco_dt = coco_dt
        self.iouType = iouType
        self.params = type('Params', (object,), {"imgIds": []})() # Empty object for params
        self.evalImgs = []
        self.stats = []

    def computeDice(self, dt_mask, gt_mask):
        """
        Compute Dice Coefficient between two binary masks (RLE or np.array)
        Dice = 2 * (A intersect B) / (|A| + |B|)
        """
        dt = maskUtils.decode(dt_mask).flatten()
        gt = maskUtils.decode(gt_mask).flatten()

        intersection = np.sum(dt * gt)
        sum_area = np.sum(dt) + np.sum(gt)

        if sum_area == 0:
            return 1.0 # Both empty

        return 2.0 * intersection / sum_area

    def computeIoU(self, dt_mask, gt_mask):
        """Standard IoU"""
        iscrowd = [0]
        iou = maskUtils.iou([dt_mask], [gt_mask], iscrowd)
        return iou[0][0]

    def evaluateImg(self, imgId):
        """
        Evaluate a single image.
        Assumes Instance Segmentation masks are flattened or merged based on use-case.

        * IMPORTANT: Dice is usually pixel-wise semantic segmentation metric.
          If we have multiple instances, we typically merge them into one binary mask
          (Foreground vs Background) for 'Class-Agnostic Dice'.
        """

        # 1. Get GTs
        gts = self.coco_gt.imgToAnns.get(imgId, [])

        # Merge all GT instances into one mask (Semantic Segmentation Style)
        if len(gts) == 0:
            gt_mask_rle = maskUtils.encode(np.zeros((100,100), order='F').astype(np.uint8))
            img_info = self.coco_gt.imgs[imgId]
            h, w = img_info['height'], img_info['width']
            gt_mask = np.zeros((h, w), dtype=np.uint8)
        else:
            img_info = self.coco_gt.imgs[imgId]
            h, w = img_info['height'], img_info['width']
            gt_mask = np.zeros((h, w), dtype=np.uint8)

            for g in gts:
                m = maskUtils.decode(g['segmentation'])
                gt_mask = np.maximum(gt_mask, m) # Union of all instances

        # 2. Get DTs
        dts = self.coco_dt.imgToAnns.get(imgId, []) if self.coco_dt else []
        dt_mask = np.zeros((h, w), dtype=np.uint8)

        # Union of all predictions with score >= 0.5
        for d in dts:
            if d.get('score', 1.0) < 0.5: continue
            m = maskUtils.decode(d['segmentation'])
            dt_mask = np.maximum(dt_mask, m)

        # 3. Compute metrics
        intersection = np.sum(np.logical_and(gt_mask, dt_mask))
        union = np.sum(np.logical_or(gt_mask, dt_mask))
        area_sum = np.sum(gt_mask) + np.sum(dt_mask)

        dice = (2.0 * intersection / area_sum) if area_sum > 0 else 1.0
        iou = (intersection / union) if union > 0 else 1.0

        # If both are empty, it's a perfect match (TN)
        if np.sum(gt_mask) == 0 and np.sum(dt_mask) == 0:
            dice = 1.0
            iou = 1.0

        return {
            "image_id": imgId,
            "Dice": dice,
            "IoU": iou
        }

    def accumulate(self):
        """Average over images"""
        dice_sum = 0
        iou_sum = 0
        count = len(self.evalImgs)

        if count == 0:
            self.eval = {"Dice": 0.0, "IoU": 0.0}
            return

        for res in self.evalImgs:
            dice_sum += res["Dice"]
            iou_sum += res["IoU"]

        self.eval = {
            "Dice": dice_sum / count,
            "IoU": iou_sum / count
        }

    def summarize(self):
        print(f"Average Dice: {self.eval['Dice']:.4f}")
        print(f"Average IoU : {self.eval['IoU']:.4f}")
        self.stats = [self.eval['Dice'], self.eval['IoU']]

class DiceEvaluator:
    """
    Wrapper class for Dice evaluation, matching CGF1Evaluator interface.
    """
    def __init__(self, gt_path: Union[str, List[str]], iou_type="segm", verbose=False):
        self.gt_paths = gt_path if isinstance(gt_path, list) else [gt_path]
        self.iou_type = iou_type
        self.verbose = verbose
        self.coco_gts = [COCOCustom(gt) for gt in self.gt_paths]

        # Setup Evaluators
        self.evaluators = []
        for coco_gt in self.coco_gts:
            self.evaluators.append(DiceEval(coco_gt, iouType=iou_type))

        # Image IDs (Assume first GT defines the evaluation set)
        self.eval_img_ids = sorted(self.coco_gts[0].getImgIds())

    def evaluate(self, pred_file: str):
        if self.verbose:
            print(f"Loading predictions from {pred_file}")

        # Load Predictions
        with open(pred_file, "r") as f:
            preds = json.load(f)

        all_eval_imgs = []

        for img_id in tqdm(self.eval_img_ids, disable=not self.verbose):
            best_score = -1.0
            best_result = None
            for i, coco_gt in enumerate(self.coco_gts):
                evaluator = self.evaluators[i]
                pass
            pass

        # 1. Load predictions once per GT file
        for i, coco_gt in enumerate(self.coco_gts):
            coco_dt = coco_gt.loadRes(preds)
            self.evaluators[i].coco_dt = coco_dt

        # 2. Evaluate per image; with several GT files, keep the best-matching one
        all_results_merged = []

        for img_id in tqdm(self.eval_img_ids, disable=not self.verbose):
            best_dice = -1.0
            best_res = None

            for evaluator in self.evaluators:
                res = evaluator.evaluateImg(img_id)
                if res['Dice'] > best_dice:
                    best_dice = res['Dice']
                    best_res = res

            all_results_merged.append(best_res)

        # 3. Accumulate
        # We use the first evaluator as the container for final results
        self.evaluators[0].evalImgs = all_results_merged
        self.evaluators[0].accumulate()
        self.evaluators[0].summarize()

        out = {
            f"Dice_eval_{self.iou_type}_Dice": self.evaluators[0].eval['Dice'],
            f"Dice_eval_{self.iou_type}_IoU": self.evaluators[0].eval['IoU']
        }
        return out