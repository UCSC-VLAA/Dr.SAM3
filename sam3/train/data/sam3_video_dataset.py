# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import copy

import io
import json
import logging
import math
import os
import pickle
import random
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torchvision

# from decord import cpu, VideoReader

from iopath.common.file_io import PathManager
from PIL import Image as PILImage

from .sam3_image_dataset import Datapoint, Sam3ImageDataset


SEED = 42


class VideoGroundingDataset(Sam3ImageDataset):
    def __init__(
        self,
        num_stages_sample: int = 4,
        stage_stride_min: int = 1,
        stage_stride_max: int = 5,
        random_reverse_time_axis: bool = False,
        is_tiling_single_image: bool = False,
        # By default, we remove find those queries with geometric inputs (input_box or input_points)
        # when creating synthetic videos from frames (since they are not *video-level* text prompts).
        # If we need them later, we can sample them on-the-fly via transforms or inside the model.
        tile_img_keep_find_queries_with_geo_inputs: bool = False,
        tile_img_keep_get_queries: bool = False,
        # the maximum number of find queries (for each frame) to keep in a video; if the datapoint
        # contains more queries per frame than this limit, we subsample them to avoid OOM errors
        max_query_num: int = -1,  # the default -1 means no limit
        # whether to override the "is_exhaustive" flag of the loaded find queries to True
        # (by default, our video datasets are ingested with is_exhaustive=False, since the YTVIS format
        # annotations doesn't involve an "is_exhaustive" flag; this means that those unmatched (negative)
        # detection queries or tracking queries do not receive a classification loss given that we have
        # weak_loss=True in IABCEMdetr -- this could lead to false positives for both image detection
        # and video association.)
        override_query_is_exhaustive_to_true: bool = False,
        # the maximum number of masklets in a video; if the datapoint contains more masklets
        # than this limit, we skip the datapoint to avoid OOM errors (this is useful for
        # training with large videos that contain many objects)
        max_masklet_num_in_video: int = 300,  # 300 masklets is usually OK to avoid OOM
        # Positive-aware stage resampling for sparse medical 3D tracker data.
        # Disabled by default when min_positive_stages <= 0. When enabled, we
        # resample both temporal stride and start offset up to
        # max_stage_resample_attempts times, preferring clips that contain at
        # least this many positive/visible target stages.
        min_positive_stages: int = 0,
        max_stage_resample_attempts: int = 1,
        # Tracker training needs an initial conditioning frame with a visible
        # target.  When enabled and a datapoint has any positive stages, stage
        # sampling constrains the first sampled stage to be positive.  Sparse
        # tail-only objects may produce a shorter real clip, which is then
        # padded by _pad_short_clip_with_existing_stages().
        require_first_stage_positive: bool = False,
        **kwargs,
    ):
        """
        Loading video grounding data

        Video frame sampling parameters (for training only):
        - num_stages_sample: number of frames to sample from the video during training
        - stage_stride_min: minimum stride between sampled frames during training
        - stage_stride_max: maximum stride between sampled frames during training (if it's
          greater than stage_stride_min, the actual stride is sampled uniformly between min
          and max; during inference, we always use all frames in the video with stride=1)
        - random_reverse_time_axis: whether to randomly invert the video's temporal axis
          (i.e. playing it backwards) during training
        """
        super().__init__(**kwargs)
        assert num_stages_sample >= 1
        assert stage_stride_min >= 1
        assert stage_stride_max >= stage_stride_min
        self.num_stages_sample = num_stages_sample
        self.stage_stride_min = stage_stride_min
        self.stage_stride_max = stage_stride_max
        self.random_reverse_time_axis = random_reverse_time_axis
        self.is_tiling_single_image = is_tiling_single_image
        self.tile_img_keep_find_queries_with_geo_inputs = (
            tile_img_keep_find_queries_with_geo_inputs
        )
        self.tile_img_keep_get_queries = tile_img_keep_get_queries
        self.max_query_num = max_query_num
        self.override_query_is_exhaustive_to_true = override_query_is_exhaustive_to_true
        self.max_masklet_num_in_video = max_masklet_num_in_video
        self.min_positive_stages = min_positive_stages
        self.max_stage_resample_attempts = max_stage_resample_attempts
        self.require_first_stage_positive = require_first_stage_positive
        self.rng = random.Random()
        self.set_curr_epoch(0)

    def set_curr_epoch(self, epoch: int):
        super().set_curr_epoch(epoch)
        self.rng.seed(SEED + epoch)

    def _load_datapoint(self, index: int) -> Datapoint:
        id = self.ids[index].item()
        queries, annotations = self.coco.loadQueriesAndAnnotationsFromDatapoint(id)

        # we subsample the video frames during training
        if self.training and not self.is_tiling_single_image:
            stage_ids_to_keep = self._sample_stage_ids_with_positive_retry(
                queries, annotations, self.num_stages_sample
            )
            # filter the queries and annotations to keep only the selected stages
            # (also remap the stage ids so that they are contiguous and start from 0)
            reverse_time_axis = (
                self.rng.random() < 0.5 if self.random_reverse_time_axis else False
            )
            queries, annotations, kept_img_ids = self._filter_query_and_anns(
                queries,
                annotations,
                stage_ids_to_keep,
                remap_stage_id=True,
                reverse_time_axis=reverse_time_axis,
            )
            pil_images, img_metadata = self._load_images(id, kept_img_ids)
            if reverse_time_axis:
                # reverse the temporal ordering of the images and their metadata
                # so that the image order matches the query order
                pil_images = pil_images[::-1]
                img_metadata = img_metadata[::-1]
            if len(pil_images) < self.num_stages_sample:
                # The tracker forward assumes every datapoint in a batch has the
                # same number of stages. Rather than skipping short clips, pad
                # them by reusing existing frames/targets; this keeps supervision
                # on the real slices and avoids ragged per-stage batch sizes.
                queries, annotations, pil_images, img_metadata = (
                    self._pad_short_clip_with_existing_stages(
                        queries,
                        annotations,
                        pil_images,
                        img_metadata,
                        self.num_stages_sample,
                        datapoint_id=id,
                    )
                )
        else:
            pil_images, img_metadata = self._load_images(id)

        # pil_images: list of (image_id, PIL.Image) tuples
        # check that all the images have the same image size (they are expected
        # to have the same image size since they are frames from the same video)
        assert all(p.size == pil_images[0][1].size for _, p in pil_images)

        queries.sort(key=lambda q: q["query_processing_order"])
        if self.override_query_is_exhaustive_to_true:
            for query in queries:
                query["is_exhaustive"] = True
        datapoint = self.load_queries(
            pil_images,
            annotations,
            queries,
            img_metadata,
            datapoint_index=index,
            datapoint_id=id,
        )

        # skip datapoints with too many masklets to avoid OOM errors
        num_masklets_in_video = len(datapoint.images[0].objects)
        if num_masklets_in_video > self.max_masklet_num_in_video > 0:
            logging.warning(
                f"Datapoint {id} has ({num_masklets_in_video=}), exceeding "
                f"the maximum allowed ({self.max_masklet_num_in_video}). "
                "Skipping this datapoint."
            )
            next_index = (index + 1) % len(self)
            return self._load_datapoint(next_index)  # move to the next datapoint

        if self.is_tiling_single_image:
            datapoint = self._tile_single_image_data(datapoint, self.num_stages_sample)
        if self.max_query_num > 0:
            datapoint = self._subsample_queries(datapoint, self.max_query_num)

        # ensure that all find queries have the same processing order as their image id
        for query in datapoint.find_queries:
            assert query.image_id == query.query_processing_order, (
                f"find query has inconsistent image_id and "
                f"query_processing_order: {query.image_id=} vs "
                f"{query.query_processing_order=}"
            )
        return datapoint

    @staticmethod
    def _annotation_is_positive(annotation) -> bool:
        """Return whether an annotation/frame has a visible target object."""
        segmentation = annotation.get("segmentation", None)
        if segmentation is not None:
            return True

        bbox = annotation.get("bbox", None)
        if bbox is not None:
            # bboxes are normalized cxcywh tensors/lists in this API by the time
            # stage sampling sees them. Empty frames use [0, 0, 0, 0].
            width = bbox[2].item() if hasattr(bbox[2], "item") else bbox[2]
            height = bbox[3].item() if hasattr(bbox[3], "item") else bbox[3]
            if width > 0 and height > 0:
                return True

        area = annotation.get("area", 0)
        area = area.item() if hasattr(area, "item") else area
        return area > 0

    def _positive_stage_ids(self, queries, annotations) -> Set[int]:
        """Collect stage ids whose target annotation is visible/non-empty."""
        image_id_to_stage_id = {
            query["image_id"]: query["query_processing_order"] for query in queries
        }
        positive_stage_ids = set()
        for annotation in annotations:
            if not self._annotation_is_positive(annotation):
                continue
            image_id = annotation["image_id"]
            if image_id in image_id_to_stage_id:
                positive_stage_ids.add(image_id_to_stage_id[image_id])
        return positive_stage_ids

    def _sample_stage_ids_with_positive_retry(
        self, queries, annotations, num_stages_sample
    ):
        """Sample stages, optionally retrying to include enough positive frames.

        With ``min_positive_stages <= 0`` or ``max_stage_resample_attempts <= 1``
        (and ``require_first_stage_positive`` off), this is a single random-stride
        sample. Otherwise every attempt samples a fresh stride and start offset.
        If no attempt reaches the requested positive count, the best sampled
        candidate is returned so sparse datapoints are still trainable.
        """
        min_positive_stages = int(self.min_positive_stages or 0)
        max_attempts = int(self.max_stage_resample_attempts or 1)
        positive_stage_ids = self._positive_stage_ids(queries, annotations)
        target_positive_stages = min(min_positive_stages, len(positive_stage_ids))
        require_first_positive = bool(
            self.require_first_stage_positive and len(positive_stage_ids) > 0
        )

        if (
            min_positive_stages <= 0
            or max_attempts <= 1
            or len(positive_stage_ids) == 0
        ) and not require_first_positive:
            stage_stride = self.rng.randint(
                self.stage_stride_min, self.stage_stride_max
            )
            return self._sample_stage_ids(queries, num_stages_sample, stage_stride)

        best_stage_ids = None
        best_score = (-1, -1)
        for _ in range(max_attempts):
            # Resample both stride and start offset on every attempt. The start
            # offset is sampled inside _sample_stage_ids().
            stage_stride = self.rng.randint(
                self.stage_stride_min, self.stage_stride_max
            )
            stage_ids_to_keep = self._sample_stage_ids(
                queries,
                num_stages_sample,
                stage_stride,
                log_stride_adjustment=False,
                first_stage_candidates=(
                    positive_stage_ids if require_first_positive else None
                ),
            )
            positive_count = sum(
                stage_id in positive_stage_ids for stage_id in stage_ids_to_keep
            )
            first_positive = int(
                len(stage_ids_to_keep) > 0
                and stage_ids_to_keep[0] in positive_stage_ids
            )
            score = (first_positive, positive_count)
            if score > best_score:
                best_score = score
                best_stage_ids = stage_ids_to_keep
            if (
                (not require_first_positive or bool(first_positive))
                and positive_count >= target_positive_stages
            ):
                return stage_ids_to_keep

        return best_stage_ids

    def _pad_short_clip_with_existing_stages(
        self,
        queries,
        annotations,
        pil_images,
        img_metadata,
        target_num_stages: int,
        datapoint_id: int,
    ):
        """Pad a short training clip by repeating its last existing stage.

        ``_sample_stage_ids`` returns all available stages when a volume is
        shorter than ``num_stages_sample``, but the tracker model/collator
        require a rectangular [T, B] clip in a multi-sample batch.  Instead of skipping such datapoints, repeat the
        final real stage to reach ``target_num_stages``.  Repeating the last
        frame preserves temporal order (unlike cycling through earlier frames).
        Synthetic image/query/annotation ids are local to this loaded datapoint
        and duplicated queries are marked ``is_padded_stage`` so downstream
        losses/metrics can ignore them.
        """
        num_existing = len(pil_images)
        if num_existing >= target_num_stages:
            return queries, annotations, pil_images, img_metadata
        if num_existing == 0:
            raise ValueError("Cannot pad a clip with no available stages")

        stage_to_image_id = {}
        stage_to_queries = {}
        for query in queries:
            stage_id = query["query_processing_order"]
            stage_to_image_id.setdefault(stage_id, query["image_id"])
            stage_to_queries.setdefault(stage_id, []).append(query)

        anns_by_image_id = {}
        for ann in annotations:
            anns_by_image_id.setdefault(ann["image_id"], []).append(ann)

        padded_queries = list(queries)
        padded_annotations = list(annotations)
        padded_pil_images = list(pil_images)
        padded_img_metadata = list(img_metadata)

        existing_stage_ids = list(range(num_existing))
        # Negative ids avoid collisions with real COCO ids while remaining
        # parseable by downstream code that expects ints where possible.
        synthetic_base = -int(datapoint_id) * 1_000_000 - 1
        for new_stage_id in range(num_existing, target_num_stages):
            src_stage_id = existing_stage_ids[-1]
            src_image_id = stage_to_image_id[src_stage_id]
            src_img_pos = next(
                i for i, (image_id, _) in enumerate(padded_pil_images[:num_existing])
                if image_id == src_image_id
            )
            synthetic_image_id = synthetic_base - new_stage_id

            src_pil_image = padded_pil_images[src_img_pos][1]
            padded_pil_images.append((synthetic_image_id, src_pil_image.copy()))

            new_meta = copy.deepcopy(padded_img_metadata[src_img_pos])
            new_meta["id"] = synthetic_image_id
            padded_img_metadata.append(new_meta)

            ann_id_map = {}
            for ann_idx, ann in enumerate(anns_by_image_id.get(src_image_id, [])):
                new_ann = copy.deepcopy(ann)
                new_ann_id = synthetic_image_id * 1_000 + ann_idx
                new_ann["id"] = new_ann_id
                new_ann["image_id"] = synthetic_image_id
                new_ann["frame_index"] = new_stage_id
                new_ann["is_padded_stage"] = True
                padded_annotations.append(new_ann)
                ann_id_map[ann["id"]] = new_ann_id

            for query_idx, query in enumerate(stage_to_queries.get(src_stage_id, [])):
                new_query = copy.deepcopy(query)
                new_query["id"] = synthetic_image_id * 1_000 + 100_000 + query_idx
                new_query["image_id"] = synthetic_image_id
                new_query["query_processing_order"] = new_stage_id
                new_query["is_padded_stage"] = True
                new_query["object_ids_output"] = [
                    ann_id_map.get(obj_id, obj_id)
                    for obj_id in new_query.get("object_ids_output", [])
                ]
                padded_queries.append(new_query)

        return (
            padded_queries,
            padded_annotations,
            padded_pil_images,
            padded_img_metadata,
        )

    def _sample_stage_ids(
        self,
        queries,
        num_stages_sample,
        stage_stride,
        log_stride_adjustment: bool = True,
        first_stage_candidates: Optional[Set[int]] = None,
    ):
        """Sample a subset of stage ids from all queries."""
        # Later we can perhaps turn it into a Sampler class to be more flexible.
        all_stage_ids = sorted(set(q["query_processing_order"] for q in queries))
        num_stages_total = len(all_stage_ids)
        first_stage_candidates = (
            set(first_stage_candidates) if first_stage_candidates is not None else None
        )
        if num_stages_total < num_stages_sample:
            # Fewer stages than the clip length: return all available stages
            # (the caller pads the clip) instead of raising.
            if first_stage_candidates:
                positive_start_indices = [
                    i
                    for i, stage_id in enumerate(all_stage_ids)
                    if stage_id in first_stage_candidates
                ]
                if positive_start_indices:
                    # No start can produce a full clip, so start at the earliest
                    # positive stage to keep as many real stages as possible.
                    start_idx = min(positive_start_indices)
                    return all_stage_ids[start_idx:]
            return all_stage_ids

        # the difference in index between the first and the last sampled stage ids
        b_e_gap = (num_stages_sample - 1) * stage_stride
        if b_e_gap > num_stages_total - 1:
            # In this case, it's not possible to sample with the provide stride,
            # so we use the maximum possible stride.
            prev_stage_stride = stage_stride
            stage_stride = math.floor((num_stages_total - 1) / (num_stages_sample - 1))
            if log_stride_adjustment:
                logging.info(
                    f"lowering stride from {prev_stage_stride} to {stage_stride} to "
                    f"sample {num_stages_sample} stages (from {num_stages_total} total)"
                )
            b_e_gap = (num_stages_sample - 1) * stage_stride

        # randomly select a starting stage id (`randint` includes both ends)
        b_max = len(all_stage_ids) - 1 - b_e_gap
        if first_stage_candidates:
            positive_start_indices = [
                i
                for i, stage_id in enumerate(all_stage_ids[: b_max + 1])
                if stage_id in first_stage_candidates
            ]
            if not positive_start_indices:
                # If the sampled stride cannot form a full-length clip whose
                # first frame is positive, reduce the stride before falling back
                # to tail padding.  This preserves the random high-stride
                # behavior when possible, while avoiding unnecessarily short
                # clips for targets that appear late in the volume.
                for reduced_stride in range(stage_stride - 1, 0, -1):
                    reduced_gap = (num_stages_sample - 1) * reduced_stride
                    reduced_b_max = len(all_stage_ids) - 1 - reduced_gap
                    if reduced_b_max < 0:
                        continue
                    reduced_positive_start_indices = [
                        i
                        for i, stage_id in enumerate(
                            all_stage_ids[: reduced_b_max + 1]
                        )
                        if stage_id in first_stage_candidates
                    ]
                    if reduced_positive_start_indices:
                        stage_stride = reduced_stride
                        b_e_gap = reduced_gap
                        b_max = reduced_b_max
                        positive_start_indices = reduced_positive_start_indices
                        break
            if positive_start_indices:
                b = self.rng.choice(positive_start_indices)
            else:
                # Even stride=1 cannot form a full-length window from a positive
                # stage (e.g. a target appears only at the very end).  Start at
                # the earliest positive stage to keep the maximum number of real
                # frames; the caller will pad the tail with loss-masked stages.
                positive_start_indices = [
                    i
                    for i, stage_id in enumerate(all_stage_ids)
                    if stage_id in first_stage_candidates
                ]
                if positive_start_indices:
                    b = min(positive_start_indices)
                    return all_stage_ids[b : b + num_stages_sample]
                b = self.rng.randint(0, b_max)
        else:
            b = self.rng.randint(0, b_max)
        e = b + b_e_gap
        stage_ids_to_keep = all_stage_ids[b : e + 1 : stage_stride]
        return stage_ids_to_keep

    def _filter_query_and_anns(
        self, queries, annotations, stage_ids_to_keep, remap_stage_id, reverse_time_axis
    ):
        """Filter queries and annotations to only keep those in `stage_ids_to_keep`."""
        stage_ids_to_keep = set(stage_ids_to_keep)
        kept_img_ids = set()
        kept_stage_ids = set()

        # Filter queries -- keep those queries with stage_id in `stage_ids_to_keep`
        filtered_queries = []
        for query in queries:
            input_box = query.get("input_box", None)
            input_points = query.get("input_points", None)
            has_geo_input = input_box is not None or input_points is not None
            if has_geo_input and not self.tile_img_keep_find_queries_with_geo_inputs:
                continue
            stage_id = query["query_processing_order"]
            if stage_id in stage_ids_to_keep:
                kept_img_ids.add(query["image_id"])
                kept_stage_ids.add(stage_id)
                filtered_queries.append(query)
        # Check that all frames in `stage_ids_to_keep` are present after filtering
        all_frame_present = kept_stage_ids == stage_ids_to_keep
        assert all_frame_present, f"{kept_stage_ids=} vs {stage_ids_to_keep=}"
        if remap_stage_id:
            # Remap those kept stage ids to be contiguous and starting from 0
            old_stage_ids = sorted(kept_stage_ids, reverse=reverse_time_axis)
            stage_id_old2new = {old: new for new, old in enumerate(old_stage_ids)}
            for query in filtered_queries:
                ptr_x_is_empty = query["ptr_x_query_id"] in [None, -1]
                ptr_y_is_empty = query["ptr_y_query_id"] in [None, -1]
                assert (
                    ptr_x_is_empty and ptr_y_is_empty
                ), "Remapping stage ids is not supported for queries with non-empty ptr_x or ptr_y pointers"
                query["query_processing_order"] = stage_id_old2new[
                    query["query_processing_order"]
                ]

        # Filter annotations -- keep those annotations with image_id in `kept_img_ids`
        filtered_annotations = [
            ann for ann in annotations if ann["image_id"] in kept_img_ids
        ]

        return filtered_queries, filtered_annotations, kept_img_ids

    def _tile_single_image_data(self, datapoint: Datapoint, num_stages_sample: int):
        """
        Tile a single image and its queries to simulate video frames. The output is a
        datapoint with *identical video frames* (i.e. the same static image) and needs
        further transforms (e.g. affine) to get video frames with different content.
        """
        # tile `images: List[Image]`
        assert len(datapoint.images) == 1, "Expected only one single image"
        tiled_images = [
            copy.deepcopy(datapoint.images[0]) for _ in range(num_stages_sample)
        ]
        for stage_id, img in enumerate(tiled_images):
            for obj in img.objects:
                obj.frame_index = stage_id

        # tile `raw_images: Optional[List[PILImage.Image]] = None`
        tiled_raw_images = None
        if datapoint.raw_images is not None:
            assert len(datapoint.raw_images) == 1, "Expected only one single image"
            tiled_raw_images = [
                datapoint.raw_images[0].copy() for _ in range(num_stages_sample)
            ]

        # tile `find_queries: List[FindQueryLoaded]`
        tiled_find_queries_per_stage = [[] for _ in range(num_stages_sample)]
        for query in datapoint.find_queries:
            assert query.image_id == 0
            assert query.query_processing_order == 0
            # check and make sure that a query doesn't contain pointers or references
            # to other queries (that cannot be tiled)
            assert query.ptr_x is None and query.ptr_y is None
            assert query.ptr_mem is None
            # assert query.wkdata_qid is None
            # assert query.other_positive_qids is None
            # assert query.negative_qids is None
            has_geo_input = (
                query.input_bbox is not None or query.input_points is not None
            )
            if has_geo_input and not self.tile_img_keep_find_queries_with_geo_inputs:
                continue
            for stage_id in range(num_stages_sample):
                # copy the query and update the image_id
                new_query = copy.deepcopy(query)
                new_query.image_id = stage_id
                new_query.query_processing_order = stage_id
                if new_query.inference_metadata is not None:
                    new_query.inference_metadata.frame_index = stage_id
                tiled_find_queries_per_stage[stage_id].append(new_query)

        tiled_find_queries = sum(tiled_find_queries_per_stage, [])

        # tile `get_queries: List[GetQuery]` -- we skip them for now (since they involve
        # a pointer to a find query that is complicated to tile, and there is not an
        # imminent use case for them in the video grounding task in the near future)
        if self.tile_img_keep_get_queries:
            raise NotImplementedError("Tiling get queries is not implemented yet")
        else:
            tiled_get_queries = []

        return Datapoint(
            images=tiled_images,
            raw_images=tiled_raw_images,
            find_queries=tiled_find_queries,
            get_queries=tiled_get_queries,
        )

    def _subsample_queries(self, datapoint: Datapoint, max_query_num: int):
        """Subsample to keep at most `max_query_num` queries per frame in a datapoint."""
        # aggregate the find queries per stage
        num_frames = max(q.query_processing_order for q in datapoint.find_queries) + 1
        find_queries_per_stage = [[] for _ in range(num_frames)]
        for query in datapoint.find_queries:
            find_queries_per_stage[query.query_processing_order].append(query)

        # verify that all the stages have the same number of queries
        num_queries_per_stage = len(find_queries_per_stage[0])
        for queries in find_queries_per_stage:
            assert len(queries) == num_queries_per_stage
        if max_query_num <= 0 or num_queries_per_stage <= max_query_num:
            return datapoint

        # subsample the queries to keep only `max_query_num` queries
        sampled_inds = self.rng.sample(range(num_queries_per_stage), max_query_num)
        sampled_find_queries_per_stage = [
            [queries[idx] for idx in sampled_inds] for queries in find_queries_per_stage
        ]
        sampled_find_queries = sum(sampled_find_queries_per_stage, [])
        return Datapoint(
            images=datapoint.images,
            raw_images=datapoint.raw_images,
            find_queries=sampled_find_queries,
            get_queries=datapoint.get_queries,
        )
