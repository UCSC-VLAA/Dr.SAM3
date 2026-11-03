"""Fast Weight Long-Term Memory + Test-Time Training for SAM3.

Adds a parametric memory (W_fast) that encodes global volume context.
During training, W_proj / W_fast / alpha are learned normally.
During inference, W_fast is updated per volume via bidirectional consistency
loss (TTT), then frozen for the segmentation pass.

Pipeline per spatial token after STM cross-attention:
  q_ltm  = W_proj(f_stm)
  f_glob = W_fast(q_ltm)
  f_out  = f_stm + alpha * f_glob
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class FastWeightLTM(nn.Module):
    def __init__(self, d_model, alpha_min=0.1):
        super().__init__()
        self.w_proj = nn.Linear(d_model, d_model)
        self.w_fast = nn.Linear(d_model, d_model)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.alpha_min = alpha_min
        nn.init.xavier_uniform_(self.w_proj.weight)
        nn.init.xavier_uniform_(self.w_fast.weight)

    def forward(self, f_stm, w_fast_weight=None, w_fast_bias=None):
        """f_stm: (B, C, H, W) -> f_out: (B, C, H, W)

        When w_fast_weight/bias are provided (meta-TTT inner loop),
        use them instead of self.w_fast to keep the computation graph
        differentiable through the inner-loop update.
        """
        B, C, H, W = f_stm.shape
        f = f_stm.permute(0, 2, 3, 1).reshape(-1, C)
        q = F.gelu(self.w_proj(f))
        if w_fast_weight is not None:
            f_global = F.linear(q, w_fast_weight, w_fast_bias)
        else:
            f_global = self.w_fast(q)
        f_global = f_global.reshape(B, H, W, C).permute(0, 3, 1, 2)
        alpha = self.alpha.clamp(min=self.alpha_min)
        return f_stm + alpha * f_global

    def snapshot_w_fast(self):
        """Return a detached copy of W_fast params (for TTT regularization)."""
        return {
            "weight": self.w_fast.weight.data.clone(),
            "bias": self.w_fast.bias.data.clone(),
        }

    def w_fast_drift(self, init):
        """||W_fast - W_fast_init||^2"""
        return (
            (self.w_fast.weight - init["weight"]).pow(2).sum()
            + (self.w_fast.bias - init["bias"]).pow(2).sum()
        )

    def load_w_fast(self, state):
        with torch.no_grad():
            self.w_fast.weight.copy_(state["weight"])
            self.w_fast.bias.copy_(state["bias"])

    def cache_base_w_fast(self):
        self._base_w_fast = self.snapshot_w_fast()

    def restore_base_w_fast(self):
        if not hasattr(self, "_base_w_fast"):
            self.cache_base_w_fast()
        self.load_w_fast(self._base_w_fast)


# ---- TTT helpers ----

def _bernoulli_kl(p_ref, p_pred):
    return p_ref * (p_ref.log() - p_pred.log()) + (1 - p_ref) * (
        (1 - p_ref).log() - (1 - p_pred).log()
    )


def _symmetric_kl_masks(fwd, bwd):
    """Mask-level symmetric KL on sigmoid mask probabilities with stop-gradient."""
    eps = 1e-6
    p_f = torch.sigmoid(fwd)
    p_b = torch.sigmoid(bwd)
    return (
        _bernoulli_kl(p_f.detach().clamp(eps, 1 - eps), p_b.clamp(eps, 1 - eps)).mean()
        + _bernoulli_kl(p_b.detach().clamp(eps, 1 - eps), p_f.clamp(eps, 1 - eps)).mean()
    )


def _symmetric_mse_features(fwd, bwd):
    """MSE consistency on feature maps (lighter than mask-level KL)."""
    return F.mse_loss(fwd, bwd.detach()) + F.mse_loss(bwd, fwd.detach())


class MetaTTTStep:
    """Differentiable TTT inner loop for meta-learning during training.

    Performs a few gradient steps on W_fast using bidirectional consistency,
    then returns adapted (w_weight, w_bias) with the computation graph intact
    so the outer training loss can backprop through the inner loop.

    NOT an nn.Module to avoid circular reference with the tracker model.
    """

    def __init__(self, model, inner_steps=3, inner_lr=1e-3, reg_lambda=0.01,
                 num_sample_slices=5, use_mask_level=False):
        self.model = model
        self.inner_steps = inner_steps
        self.inner_lr = inner_lr
        self.reg_lambda = reg_lambda
        self.num_sample_slices = num_sample_slices
        self.use_mask_level = use_mask_level

    def forward(self, vision_feats, vision_pos_embeds, feat_sizes, images,
                num_frames, processing_order, init_cond_frames):
        """Run differentiable TTT inner loop and return adapted W_fast params.

        Returns (w_weight, w_bias) that can be passed to FastWeightLTM.forward()
        to keep gradients flowing to the outer loop.
        """
        ltm = self.model.fast_weight_ltm
        w_weight = ltm.w_fast.weight
        w_bias = ltm.w_fast.bias
        w_init_weight = w_weight.detach()
        w_init_bias = w_bias.detach()

        K = min(self.num_sample_slices, num_frames)
        all_indices = list(range(num_frames))

        for step in range(self.inner_steps):
            sampled = sorted(torch.randperm(num_frames)[:K].tolist())

            fwd_out = self._collect_outputs(
                vision_feats, vision_pos_embeds, feat_sizes, images,
                num_frames, processing_order, init_cond_frames,
                sampled, reverse=False,
                w_fast_weight=w_weight, w_fast_bias=w_bias,
            )
            bwd_out = self._collect_outputs(
                vision_feats, vision_pos_embeds, feat_sizes, images,
                num_frames, list(reversed(processing_order)), init_cond_frames,
                sampled, reverse=True,
                w_fast_weight=w_weight, w_fast_bias=w_bias,
            )
            if self.use_mask_level:
                loss_con = _symmetric_kl_masks(fwd_out, bwd_out)
            else:
                loss_con = _symmetric_mse_features(fwd_out, bwd_out)
            drift = (w_weight - w_init_weight).pow(2).sum() \
                  + (w_bias - w_init_bias).pow(2).sum()
            loss_inner = loss_con + self.reg_lambda * drift

            grad_w, grad_b = torch.autograd.grad(
                loss_inner, [w_weight, w_bias], create_graph=True,
            )
            w_weight = w_weight - self.inner_lr * grad_w
            w_bias = w_bias - self.inner_lr * grad_b

        return w_weight, w_bias

    def _collect_outputs(self, vision_feats, vision_pos_embeds, feat_sizes,
                         images, num_frames, processing_order, init_cond_frames,
                         sampled_indices, reverse,
                         w_fast_weight, w_fast_bias):
        """Run memory-conditioned forward for sampled frames, collecting
        pix_feat_with_mem (feature-level) or pred_masks (mask-level)."""
        model = self.model
        collect_key = "pred_masks" if self.use_mask_level else "pix_feat_with_mem"
        output_dict = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
            "long_term_memory": None,
        }

        collected = {}
        for stage_id in processing_order:
            is_init = len(output_dict["cond_frame_outputs"]) == 0
            current_vision_feats = [x[:, stage_id:stage_id+1] for x in vision_feats]
            current_vision_pos_embeds = [x[:, stage_id:stage_id+1] for x in vision_pos_embeds]
            current_image = images[stage_id:stage_id+1]

            current_out = model.track_step(
                frame_idx=stage_id,
                is_init_cond_frame=is_init,
                current_vision_feats=current_vision_feats,
                current_vision_pos_embeds=current_vision_pos_embeds,
                feat_sizes=feat_sizes,
                image=current_image,
                point_inputs=None,
                mask_inputs=None,
                output_dict=output_dict,
                num_frames=num_frames,
                track_in_reverse=reverse,
                run_mem_encoder=True,
                use_prev_mem_frame=True,
                return_pix_feat_with_mem=(not self.use_mask_level),
                w_fast_weight=w_fast_weight,
                w_fast_bias=w_fast_bias,
            )
            if stage_id in sampled_indices:
                collected[stage_id] = current_out[collect_key]
            compact_out = {
                "maskmem_features": current_out["maskmem_features"],
                "maskmem_pos_enc": current_out["maskmem_pos_enc"],
                "pred_masks": current_out["pred_masks"],
                "obj_ptr": current_out["obj_ptr"],
                "object_score_logits": current_out["object_score_logits"],
            }
            if is_init:
                output_dict["cond_frame_outputs"][stage_id] = compact_out
            else:
                output_dict["non_cond_frame_outputs"][stage_id] = compact_out

        return torch.stack([collected[i] for i in sorted(collected.keys())], dim=0)


class TTTRunner:
    """Runs bidirectional consistency TTT on W_fast before segmentation.

    Usage (once per volume, before running segmentation):
        runner = TTTRunner(model, ttt_steps=10)
        runner.run(frame_features)
    """

    def __init__(
        self,
        model,
        ttt_steps=10,
        ttt_lr=1e-3,
        reg_lambda=0.01,
        num_sample_slices=20,
        use_feature_level=False,
    ):
        self.model = model
        self.ttt_steps = ttt_steps
        self.ttt_lr = ttt_lr
        self.reg_lambda = reg_lambda
        self.num_sample_slices = num_sample_slices
        self.use_feature_level = use_feature_level

    @torch.enable_grad()
    def run(self, frame_features):
        """Run TTT on a single volume.

        `frame_features` is a dict keyed by frame_idx. Each value contains:
          - image: BCHW image tensor
          - current_vision_feats: tracker backbone features in HWBC format
          - current_vision_pos_embeds: tracker positional encodings in HWBC format
          - feat_sizes: tracker feature map sizes
        """
        model = self.model
        ltm = model.fast_weight_ltm
        if ltm is None:
            return False

        ttt_skipped = False
        w_fast_init = ltm.snapshot_w_fast()

        # Freeze everything except W_fast
        prev_grads = {}
        for name, p in model.named_parameters():
            prev_grads[name] = p.requires_grad
            p.requires_grad_(False)
        ltm.w_fast.weight.requires_grad_(True)
        ltm.w_fast.bias.requires_grad_(True)

        optimizer = torch.optim.Adam(
            [ltm.w_fast.weight, ltm.w_fast.bias], lr=self.ttt_lr
        )

        frame_indices = sorted(frame_features)
        num_frames = len(frame_indices)
        K = min(self.num_sample_slices, num_frames)

        for step in range(self.ttt_steps):
            optimizer.zero_grad()

            sampled = torch.randperm(num_frames)[:K].tolist()
            indices = sorted(frame_indices[idx] for idx in sampled)

            try:
                if self.use_feature_level:
                    fwd_feats = self._collect_features(frame_features, indices, reverse=False)
                    bwd_feats = self._collect_features(frame_features, indices, reverse=True)
                    loss_con = _symmetric_mse_features(fwd_feats, bwd_feats)
                else:
                    fwd_masks = self._collect_masks(frame_features, indices, reverse=False)
                    bwd_masks = self._collect_masks(frame_features, indices, reverse=True)
                    loss_con = _symmetric_kl_masks(fwd_masks, bwd_masks)

                drift = ltm.w_fast_drift(w_fast_init)
                loss_reg = self.reg_lambda * drift
                loss = loss_con + loss_reg
                loss.backward()
                optimizer.step()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                logger.warning("TTT step %d failed (%s), aborting TTT", step + 1, e)
                torch.cuda.empty_cache()
                ttt_skipped = True
                break

            logger.info(
                "TTT step %d/%d  loss=%.4f  con=%.4f  reg=%.4f  "
                "||W_fast drift||=%.6f  alpha=%.4f",
                step + 1, self.ttt_steps,
                loss.item(), loss_con.item(), loss_reg.item(),
                drift.sqrt().item(), ltm.alpha.item(),
            )

        # Freeze W_fast and restore original requires_grad
        ltm.w_fast.weight.requires_grad_(False)
        ltm.w_fast.bias.requires_grad_(False)
        for name, p in model.named_parameters():
            p.requires_grad_(prev_grads.get(name, False))
        del optimizer
        torch.cuda.empty_cache()
        return ttt_skipped

    def _collect_features(self, frame_features, indices, reverse):
        """Run per-frame memory attention for sampled slices and align outputs by frame."""
        model = self.model

        output_dict = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }

        frame_indices = sorted(frame_features)
        num_frames = len(frame_indices)
        if reverse:
            processing_order = list(reversed(frame_indices))
        else:
            processing_order = frame_indices

        collected = {}
        for frame_idx in processing_order:
            frame_data = frame_features[frame_idx]
            is_init = len(output_dict["cond_frame_outputs"]) == 0
            current_out = self._run_track_step(
                frame_idx,
                frame_data,
                output_dict,
                num_frames,
                reverse,
                is_init,
                return_pix_feat_with_mem=True,
            )
            if frame_idx in indices:
                collected[frame_idx] = current_out["pix_feat_with_mem"]
            compact_out = {
                "maskmem_features": current_out["maskmem_features"],
                "maskmem_pos_enc": current_out["maskmem_pos_enc"],
                "pred_masks": current_out["pred_masks"],
                "obj_ptr": current_out["obj_ptr"],
                "object_score_logits": current_out["object_score_logits"],
            }
            if is_init:
                output_dict["cond_frame_outputs"][frame_idx] = compact_out
            else:
                output_dict["non_cond_frame_outputs"][frame_idx] = compact_out

        return torch.stack([collected[frame_idx] for frame_idx in indices], dim=0)

    def _collect_masks(self, frame_features, indices, reverse):
        """Run full tracker step and align decoder mask logits by frame."""
        frame_indices = sorted(frame_features)
        num_frames = len(frame_indices)
        if reverse:
            processing_order = list(reversed(frame_indices))
        else:
            processing_order = frame_indices

        output_dict = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        collected = {}
        for frame_idx in processing_order:
            frame_data = frame_features[frame_idx]
            is_init = len(output_dict["cond_frame_outputs"]) == 0
            current_out = self._run_track_step(
                frame_idx,
                frame_data,
                output_dict,
                num_frames,
                reverse,
                is_init,
            )
            compact_out = {
                "maskmem_features": current_out["maskmem_features"],
                "maskmem_pos_enc": current_out["maskmem_pos_enc"],
                "pred_masks": current_out["pred_masks"],
                "obj_ptr": current_out["obj_ptr"],
                "object_score_logits": current_out["object_score_logits"],
            }
            if frame_idx in indices:
                collected[frame_idx] = current_out["pred_masks"]
            if is_init:
                output_dict["cond_frame_outputs"][frame_idx] = compact_out
            else:
                output_dict["non_cond_frame_outputs"][frame_idx] = compact_out

        return torch.stack([collected[frame_idx] for frame_idx in indices], dim=0)

    def _run_track_step(
        self,
        frame_idx,
        frame_data,
        output_dict,
        num_frames,
        reverse,
        is_init,
        return_pix_feat_with_mem=False,
    ):
        def fn(_w_dummy):
            return self.model.track_step(
                frame_idx=frame_idx,
                is_init_cond_frame=is_init,
                current_vision_feats=frame_data["current_vision_feats"],
                current_vision_pos_embeds=frame_data["current_vision_pos_embeds"],
                feat_sizes=frame_data["feat_sizes"],
                image=frame_data["image"],
                point_inputs=None,
                mask_inputs=None,
                output_dict=output_dict,
                num_frames=num_frames,
                track_in_reverse=reverse,
                run_mem_encoder=True,
                use_prev_mem_frame=True,
                return_pix_feat_with_mem=return_pix_feat_with_mem,
            )
        if torch.is_grad_enabled():
            w_fast = self.model.fast_weight_ltm.w_fast.weight
            return torch.utils.checkpoint.checkpoint(fn, w_fast, use_reentrant=False)
        return fn(None)
