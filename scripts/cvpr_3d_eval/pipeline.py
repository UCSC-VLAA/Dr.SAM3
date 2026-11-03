"""Dr.SAM3-T: detector + tracker inference on a 3D volume.

The volume is split at its middle axial slice into two clips that both start at
that slice; the tracker is prompted with the class name on the first frame of
each clip and propagates outward. Per-frame masks are merged back into volume
order. Microscopy vessel prompts run on four in-plane quadrants (as in training).
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from drsam3.assembly import SCORE_POLICY, tracker_chunk_scores


def _should_quadrant_split(text_prompt):
    """Microscopy vessel prompts are segmented per in-plane quadrant."""
    if os.environ.get("DISABLE_QUADRANT_SPLIT", "0") == "1":
        return False
    if not text_prompt:
        return False
    p = text_prompt.lower()
    return "microscopy" in p and "vessel" in p


def _stitch_quadrant_masks(quads, full_shape):
    """quads: list of (mask3d, y_off, x_off). Returns the OR-stitched (Z, H, W) mask."""
    full = np.zeros(full_shape, dtype=bool)
    for mask3d, y_off, x_off in quads:
        z, h, w = mask3d.shape
        assert z == full_shape[0]
        full[:, y_off:y_off + h, x_off:x_off + w] |= mask3d.astype(bool)
    return full


def normalize_slice(slice2d):
    """Clip to the 0.5-99.5 percentile range and scale to uint8 (non-finite voxels become 0)."""
    slice2d = np.nan_to_num(slice2d, nan=0.0, posinf=0.0, neginf=0.0)
    low = np.percentile(slice2d, 0.5)
    high = np.percentile(slice2d, 99.5)
    if high > low:
        normalized = np.clip((slice2d - low) / (high - low) * 255, 0, 255)
    else:
        normalized = np.zeros_like(slice2d)
    return normalized.astype(np.uint8)


class CVPR3DImagePipeline:
    def __init__(
        self,
        detector_checkpoint_path: Optional[str] = None,
        tracker_checkpoint_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        load_from_hf: bool = True,
        img_size=1008,
    ):
        """Build the SAM3 video predictor.

        Args:
            detector_checkpoint_path: fine-tuned detector weights.
            tracker_checkpoint_path: fine-tuned tracker weights.
            checkpoint_path: base SAM3 weights, loaded first. Parameters that are not
                in the fine-tuned checkpoints (e.g. the tracker neck) come from here.
            load_from_hf: download the base SAM3 weights when ``checkpoint_path`` is None.
            img_size: input resolution of the fine-tuned models (504 for Dr.SAM3).
        """
        print("Loading SAM3 model...")
        from sam3.model_builder import build_sam3_video_predictor
        if not load_from_hf and checkpoint_path is None:
            raise ValueError("Pass the base SAM3 checkpoint (checkpoint_path) when HF download is disabled")
        self.model = build_sam3_video_predictor(
            load_from_HF=load_from_hf,
            checkpoint_path=checkpoint_path,
            detector_checkpoint_path=detector_checkpoint_path,
            tracker_checkpoint_path=tracker_checkpoint_path,
            gpus_to_use=[0],
            img_size=img_size,
        )
        self.temp_save_path = None
        self.chunk1_path = None
        self.chunk2_path = None
        print("Model loaded successfully!")

    def start_session(self, volume_path):
        response = self.model.handle_request(
            request=dict(type="start_session", resource_path=str(volume_path))
        )
        return response, response["session_id"]

    def close_session(self, session_id):
        self.model.handle_request(request=dict(type="close_session", session_id=session_id))

    def propagate_in_video(self, session_id: str):
        outputs_per_frame = {}
        for response in self.model.handle_stream_request(
            request=dict(type="propagate_in_video", session_id=session_id)
        ):
            outputs_per_frame[response["frame_index"]] = response["outputs"]
        return outputs_per_frame

    def add_text_prompt(self, session_id, frame_idx, text_prompt):
        return self.model.handle_request(
            request=dict(type="add_prompt", session_id=session_id, frame_index=frame_idx, text=text_prompt)
        )

    @staticmethod
    def save_slices(save_path, volume, normalize: bool = True):
        """Write axial slices as numbered JPEG frames."""
        for d in range(volume.shape[0]):
            slice2d = normalize_slice(volume[d]) if normalize else volume[d]
            Image.fromarray(slice2d).convert("RGB").save(os.path.join(save_path, f"{d:05d}.jpg"))

    @staticmethod
    def split_two_chunks(volume):
        """Two clips that start at the middle slice: reversed lower half, upper half."""
        mid = volume.shape[0] // 2
        return volume[: mid + 1][::-1], volume[mid:]

    def process_data(self, volume, normalize: bool = True):
        chunk1, chunk2 = self.split_two_chunks(volume)
        self.temp_save_path = Path(tempfile.mkdtemp(prefix="drsam3_chunk_"))
        self.chunk1_path = self.temp_save_path / "chunk1"
        self.chunk2_path = self.temp_save_path / "chunk2"
        self.chunk1_path.mkdir()
        self.chunk2_path.mkdir()
        self.save_slices(self.chunk1_path, chunk1, normalize)
        self.save_slices(self.chunk2_path, chunk2, normalize)
        return chunk1, chunk2

    def process_chunk(self, chunk_path, text_prompt):
        response, session_id = self.start_session(chunk_path)
        try:
            prompt_response = self.add_text_prompt(session_id, 0, text_prompt)
            outputs_per_frame = self.propagate_in_video(session_id)
            outputs_per_frame[prompt_response["frame_index"]] = prompt_response["outputs"]
        finally:
            self.close_session(session_id)
        return outputs_per_frame

    @staticmethod
    def output_per_frame_to_masks(outputs_per_frame):
        """Per frame (in frame order), the list of object masks (None when empty)."""
        masks = []
        for frame_idx in sorted(outputs_per_frame):
            out = outputs_per_frame[frame_idx]
            masks.append([m if m.any() else None for m in out["out_binary_masks"][: len(out["out_obj_ids"])]])
        return masks

    @staticmethod
    def merge_masks(combined_masks, masks, chunk2_flag: bool = True):
        """Paint per-frame object masks into ``combined_masks`` (Z, H, W).

        Frame i of chunk 2 is slice depth // 2 + i; chunk-1 masks must already be
        in volume order. Masks at a different resolution are resized (nearest).
        """
        depth, target_h, target_w = combined_masks.shape
        for depth_idx, frame_masks in enumerate(masks):
            if chunk2_flag:
                depth_idx = depth // 2 + depth_idx
            if depth_idx >= depth:
                break
            for obj_idx, mask in enumerate(frame_masks):
                if mask is None:
                    continue
                bin_mask = (mask == True).astype(np.uint8)  # noqa: E712 (mask may be a tensor)
                if bin_mask.shape != (target_h, target_w):
                    bin_mask = np.array(
                        Image.fromarray(bin_mask).resize((target_w, target_h), resample=Image.NEAREST),
                        dtype=np.uint8,
                    )
                combined_masks[depth_idx][bin_mask > 0] = obj_idx + 1
        return combined_masks

    def process_3d(self, volume: np.ndarray, text_prompt: str, normalize: bool = True) -> dict:
        """Segment one prompt in a (Z, H, W) volume.

        Returns ``masks`` (binary uint8 foreground; instances are its 3D connected
        components) and ``scores`` (per-voxel tracker confidence, see drsam3.assembly).
        """
        volume_shape = volume.shape
        if (
            _should_quadrant_split(text_prompt)
            and getattr(self, "_quadrant_depth", 0) < 1  # split once, never recursively
            and min(volume_shape[1], volume_shape[2]) >= 128
        ):
            _, H, W = volume_shape
            h_half, w_half = H // 2, W // 2
            spans = [(0, h_half, 0, w_half), (0, h_half, w_half, W), (h_half, H, 0, w_half), (h_half, H, w_half, W)]
            quads = []
            full_scores = np.zeros(volume_shape, dtype=np.float32)
            self._quadrant_depth = getattr(self, "_quadrant_depth", 0) + 1
            try:
                for y0, y1, x0, x1 in spans:
                    sub_out = self.process_3d(volume[:, y0:y1, x0:x1], text_prompt, normalize=normalize)
                    quads.append((np.asarray(sub_out["masks"]), y0, x0))
                    full_scores[:, y0:y1, x0:x1] = sub_out["scores"]
            finally:
                self._quadrant_depth -= 1
            # Binary output: instances are 3D components of the whole volume, so
            # structures that cross a quadrant seam are not split.
            full_mask = _stitch_quadrant_masks(quads, volume_shape).astype(np.uint8)
            return {"masks": full_mask, "boxes": None, "scores": full_scores, "score_policy": SCORE_POLICY}

        try:
            self.process_data(volume, normalize)
            chunk1_outputs = self.process_chunk(self.chunk1_path, text_prompt)
            chunk2_outputs = self.process_chunk(self.chunk2_path, text_prompt)
            # Chunk 1 was reversed (frame 0 = middle slice); flip back to volume order.
            chunk1_masks = self.output_per_frame_to_masks(chunk1_outputs)[::-1]
            chunk2_masks = self.output_per_frame_to_masks(chunk2_outputs)

            combined_masks = np.zeros(volume_shape, dtype=np.int32)
            combined_masks = self.merge_masks(combined_masks, chunk1_masks, chunk2_flag=False)
            combined_masks = self.merge_masks(combined_masks, chunk2_masks, chunk2_flag=True)
            score_mask, confidence = tracker_chunk_scores(chunk1_outputs, chunk2_outputs, volume_shape)
            if not np.array_equal(score_mask, combined_masks > 0):
                raise RuntimeError("Tracker score coverage disagrees with the merged masks")
            # Painted values are per-frame object positions, not track IDs, so only the
            # foreground is returned; instances are its 3D connected components.
            return {
                "masks": (combined_masks > 0).astype(np.uint8),
                "boxes": None,
                "scores": confidence,
                "score_policy": SCORE_POLICY,
            }
        finally:
            if self.temp_save_path is not None:
                shutil.rmtree(self.temp_save_path, ignore_errors=True)
                self.temp_save_path = None
