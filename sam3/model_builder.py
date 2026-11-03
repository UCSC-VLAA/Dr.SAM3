# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import os
from importlib.resources import files
from typing import Optional

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from iopath.common.file_io import g_pathmgr
from sam3.model.decoder import (
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerDecoderLayerv2,
    TransformerEncoderCrossAttention,
)
from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
from sam3.model.geometry_encoders import SequenceGeometryEncoder, FusedMaskEncoder
from sam3.model.maskformer_segmentation import PixelDecoder, UniversalSegmentationHead, FinedPixelDecoder
from sam3.model.memory import (
    CXBlock,
    SimpleFuser,
    SimpleMaskDownSampler,
    SimpleMaskEncoder,
)
from sam3.model.model_misc import (
    DotProductScoring,
    MLP,
    MLP,
    MultiheadAttentionWrapper as MultiheadAttention,
    TransformerWrapper,
    QKNormMultiheadAttention,
)
from sam3.model.necks import Sam3DualViTDetNeck
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor
from sam3.model.sam3_image import Sam3Image, Sam3ImageOnVideoMultiGPU
from sam3.model.sam2train import SAM2Train
from sam3.model.sam3_tracking_predictor import Sam3TrackerPredictor
from sam3.model.sam3_video_inference import Sam3VideoInferenceWithInstanceInteractivity
from sam3.model.sam3_video_predictor import Sam3VideoPredictorMultiGPU
from sam3.model.text_encoder_ve import VETextEncoder
from sam3.model.tokenizer_ve import SimpleTokenizer
from sam3.model.vitdet import ViT
from sam3.model.vl_combiner import SAM3VLBackbone
from sam3.sam.transformer import RoPEAttention


# Setup TensorFloat-32 for Ampere GPUs if available
def _setup_tf32() -> None:
    """Enable TensorFloat-32 for Ampere GPUs if available."""
    if torch.cuda.is_available():
        device_props = torch.cuda.get_device_properties(0)
        if device_props.major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


_setup_tf32()


def _create_position_encoding(precompute_resolution=None):
    """Create position encoding for visual backbone."""
    return PositionEmbeddingSine(
        num_pos_feats=256,
        normalize=True,
        scale=None,
        temperature=10000,
        precompute_resolution=precompute_resolution,
    )


def _create_vit_backbone(compile_mode=None, img_size=1008, use_qk_norm=False):
    """Create ViT backbone for visual feature extraction."""
    return ViT(
        img_size=img_size,
        pretrain_img_size=336,
        patch_size=14,
        embed_dim=1024,
        depth=32,
        num_heads=16,
        mlp_ratio=4.625,
        norm_layer="LayerNorm",
        drop_path_rate=0.1,
        qkv_bias=True,
        use_abs_pos=True,
        tile_abs_pos=True,
        global_att_blocks=(7, 15, 23, 31),
        rel_pos_blocks=(),
        use_rope=True,
        use_interp_rope=True,
        window_size=24,
        pretrain_use_cls_token=True,
        retain_cls_token=False,
        ln_pre=True,
        ln_post=False,
        return_interm_layers=False,
        bias_patch_embed=False,
        compile_mode=compile_mode,
    )


def _create_vit_neck(position_encoding, vit_backbone, enable_inst_interactivity=False):
    """Create ViT neck for feature pyramid."""
    return Sam3DualViTDetNeck(
        position_encoding=position_encoding,
        d_model=256,
        scale_factors=[4.0, 2.0, 1.0, 0.5],
        trunk=vit_backbone,
        add_sam2_neck=enable_inst_interactivity,
        use_act_checkpoint=True,
    )


def _create_vl_backbone(vit_neck, text_encoder):
    """Create visual-language backbone."""
    return SAM3VLBackbone(visual=vit_neck, text=text_encoder, scalp=1)


def _create_transformer_encoder(use_qk_norm=False) -> TransformerEncoderFusion:
    """Create transformer encoder with its layer."""
    encoder_layer = TransformerEncoderLayer(
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=True,
        pos_enc_at_cross_attn_keys=False,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=True,
        ) if not use_qk_norm else QKNormMultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=True,
        ),
        cross_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=True,
        ) if not use_qk_norm else QKNormMultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=True,
        ),
    )

    encoder = TransformerEncoderFusion(
        layer=encoder_layer,
        num_layers=6,
        d_model=256,
        num_feature_levels=1,
        frozen=False,
        use_act_checkpoint=True,
        add_pooled_text_to_img_feat=False,
        pool_text_with_mask=True,
    )
    return encoder


def _create_transformer_decoder(img_size=1008, use_qk_norm=False) -> TransformerDecoder:
    """Create transformer decoder with its layer."""
    decoder_layer = TransformerDecoderLayer(
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        cross_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
        ),
        n_heads=8,
        use_text_cross_attention=True,
        use_qk_norm=use_qk_norm,
    )

    decoder = TransformerDecoder(
        layer=decoder_layer,
        num_layers=6,
        num_queries=200,
        return_intermediate=True,
        box_refine=True,
        num_o2m_queries=0,
        dac=True,
        boxRPB="log",
        d_model=256,
        frozen=False,
        interaction_layer=None,
        dac_use_selfatt_ln=True,
        resolution=img_size,
        stride=14,
        use_act_checkpoint=True,
        presence_token=True,
    )
    return decoder


def _create_dot_product_scoring():
    """Create dot product scoring module."""
    prompt_mlp = MLP(
        input_dim=256,
        hidden_dim=2048,
        output_dim=256,
        num_layers=2,
        dropout=0.1,
        residual=True,
        out_norm=nn.LayerNorm(256),
    )
    return DotProductScoring(d_model=256, d_proj=256, prompt_mlp=prompt_mlp)


def _create_segmentation_head(compile_mode=None, use_qk_norm=False):
    """Create segmentation head with pixel decoder."""
    pixel_decoder = PixelDecoder(
        num_upsampling_stages=3,
        interpolation_mode="nearest",
        hidden_dim=256,
        compile_mode=compile_mode,
        use_act_checkpoint=True,
    )

    cross_attend_prompt = MultiheadAttention(
        num_heads=8,
        dropout=0,
        embed_dim=256,
    ) if not use_qk_norm else QKNormMultiheadAttention(
        num_heads=8,
        dropout=0,
        embed_dim=256,
    )

    segmentation_head = UniversalSegmentationHead(
        hidden_dim=256,
        upsampling_stages=3,
        aux_masks=False,
        presence_head=False,
        dot_product_scorer=None,
        act_ckpt=True,
        cross_attend_prompt=cross_attend_prompt,
        pixel_decoder=pixel_decoder,
    )
    return segmentation_head


def _create_geometry_encoder(img_size=1008, use_qk_norm=False, with_mask_encoder=False):
    """Create geometry encoder with all its components."""
    # Create position encoding for geometry encoder
    geo_pos_enc = _create_position_encoding(precompute_resolution=img_size)
    # Create CX block for fuser
    cx_block = CXBlock(
        dim=256,
        kernel_size=7,
        padding=3,
        layer_scale_init_value=1.0e-06,
        use_dwconv=True,
    )
    # Create geometry encoder layer
    geo_layer = TransformerEncoderLayer(
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=False,
        pre_norm=True,
        self_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=False,
        ) if not use_qk_norm else QKNormMultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=False,
        ),
        pos_enc_at_cross_attn_queries=False,
        pos_enc_at_cross_attn_keys=True,
        cross_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=False,
        ) if not use_qk_norm else QKNormMultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=256,
            batch_first=False,
        ),
    )

    mask_encoder = None
    if with_mask_encoder:
        # Mask processing components
        if img_size == 1008:
            interpol_size = [1152, 1152]
        else:
            interpol_size = [1152//2, 1152//2]
        mask_downsampler = SimpleMaskDownSampler(
            kernel_size=3, stride=2, padding=1, interpol_size=interpol_size
        )
        fuser = SimpleFuser(layer=cx_block, num_layers=2)
        mask_encoder = FusedMaskEncoder(
            mask_downsampler=mask_downsampler,
            position_encoding=geo_pos_enc,
            fuser=fuser,
            out_dim=256
        )

    # Create geometry encoder
    input_geometry_encoder = SequenceGeometryEncoder(
        pos_enc=geo_pos_enc,
        encode_boxes_as_points=False,
        points_direct_project=True,
        points_pool=True,
        points_pos_enc=True,
        boxes_direct_project=True,
        boxes_pool=True,
        boxes_pos_enc=True,
        d_model=256,
        num_layers=3,
        layer=geo_layer,
        use_act_ckpt=True,
        add_cls=True,
        add_post_encode_proj=True,
        mask_encoder=mask_encoder,
    )
    return input_geometry_encoder


def _create_sam3_model(
    backbone,
    transformer,
    input_geometry_encoder,
    segmentation_head,
    dot_prod_scoring,
    inst_interactive_predictor,
    eval_mode,
):
    """Create the SAM3 image model."""
    common_params = {
        "backbone": backbone,
        "transformer": transformer,
        "input_geometry_encoder": input_geometry_encoder,
        "segmentation_head": segmentation_head,
        "num_feature_levels": 1,
        "o2m_mask_predict": True,
        "dot_prod_scoring": dot_prod_scoring,
        "use_instance_query": False,
        "multimask_output": True,
        "inst_interactive_predictor": inst_interactive_predictor,
    }

    matcher = None
    if not eval_mode:
        from sam3.train.matcher import BinaryHungarianMatcherV2

        matcher = BinaryHungarianMatcherV2(
            focal=True,
            cost_class=2.0,
            cost_bbox=5.0,
            cost_giou=2.0,
            alpha=0.25,
            gamma=2,
            stable=False,
        )
    common_params["matcher"] = matcher
    model = Sam3Image(**common_params)

    return model


def _create_tracker_maskmem_backbone(img_size=1008):
    """Create the SAM3 Tracker memory encoder."""
    # Position encoding for mask memory backbone
    position_encoding = PositionEmbeddingSine(
        num_pos_feats=64,
        normalize=True,
        scale=None,
        temperature=10000,
        precompute_resolution=img_size,
    )

    # Mask processing components
    if img_size == 1008:
        interpol_size = [1152, 1152]
    else:
        interpol_size = [1152//2, 1152//2]
    mask_downsampler = SimpleMaskDownSampler(
        kernel_size=3, stride=2, padding=1, interpol_size=interpol_size
    )

    cx_block_layer = CXBlock(
        dim=256,
        kernel_size=7,
        padding=3,
        layer_scale_init_value=1.0e-06,
        use_dwconv=True,
    )

    fuser = SimpleFuser(layer=cx_block_layer, num_layers=2)

    maskmem_backbone = SimpleMaskEncoder(
        out_dim=64,
        position_encoding=position_encoding,
        mask_downsampler=mask_downsampler,
        fuser=fuser,
    )

    return maskmem_backbone


def _create_tracker_transformer(use_qk_norm=False, use_long_term_memory=False):
    """Create the SAM3 Tracker transformer components."""
    # Self attention
    self_attention = RoPEAttention(
        embedding_dim=256,
        num_heads=1,
        downsample_rate=1,
        dropout=0.1,
        rope_theta=10000.0,
        feat_sizes=[72, 72],
        use_fa3=False,
        use_rope_real=False,
        use_qk_norm=use_qk_norm,
    )

    # Cross attention
    cross_attention = RoPEAttention(
        embedding_dim=256,
        num_heads=1,
        downsample_rate=1,
        dropout=0.1,
        kv_in_dim=64,
        rope_theta=10000.0,
        feat_sizes=[72, 72],
        rope_k_repeat=True,
        use_fa3=False,
        use_rope_real=False,
        use_qk_norm=use_qk_norm,
    )

    # Encoder layer
    encoder_layer = TransformerDecoderLayerv2(
        cross_attention_first=False,
        enable_long_term_memory=use_long_term_memory,
        activation="relu",
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=False,
        pre_norm=True,
        self_attention=self_attention,
        d_model=256,
        pos_enc_at_cross_attn_keys=True,
        pos_enc_at_cross_attn_queries=False,
        cross_attention=cross_attention,
    )

    # Encoder
    encoder = TransformerEncoderCrossAttention(
        remove_cross_attention_layers=[],
        batch_first=True,
        d_model=256,
        frozen=False,
        pos_enc_at_input=True,
        layer=encoder_layer,
        num_layers=4,
        use_act_checkpoint=False,
    )

    # Transformer wrapper
    transformer = TransformerWrapper(
        encoder=encoder,
        decoder=None,
        d_model=256,
    )

    return transformer


def build_tracker(
    apply_temporal_disambiguation: bool,
    with_backbone: bool = True,
    compile_mode=None,
    img_size=1008,
    train=False,
    use_qk_norm=False,
    use_long_term_memory=False,
    long_term_exclude_current_frame=True,
    use_fast_weight_ltm=False,
) -> Sam3TrackerPredictor:
    """
    Build the SAM3 Tracker module for video tracking.

    Returns:
        Sam3TrackerPredictor: Wrapped SAM3 Tracker module
    """

    # Create model components
    maskmem_backbone = _create_tracker_maskmem_backbone(img_size=img_size)
    transformer = _create_tracker_transformer(
        use_qk_norm=use_qk_norm,
        use_long_term_memory=use_long_term_memory,
    )
    backbone = None
    if with_backbone:
        vision_backbone = _create_vision_backbone(compile_mode=compile_mode, img_size=img_size, use_qk_norm=use_qk_norm)
        backbone = SAM3VLBackbone(scalp=1, visual=vision_backbone, text=None)
    # Create the Tracker module
    if train:
        model = SAM2Train(
            image_size=img_size,
            num_maskmem=7,
            backbone=backbone,
            backbone_stride=14,
            transformer=transformer,
            maskmem_backbone=maskmem_backbone,
            # SAM parameters
            multimask_output_in_sam=True,
            # Evaluation
            forward_backbone_per_frame_for_eval=True,
            trim_past_non_cond_mem_for_eval=False,
            # Multimask
            multimask_output_for_tracking=True,
            multimask_min_pt_num=0,
            multimask_max_pt_num=1,
            # Additional settings
            # Mask overlap
            non_overlap_masks_for_mem_enc=False,
            max_cond_frames_in_attn=4,
            offload_output_to_cpu_for_eval=False,
            # SAM decoder settings
            sam_mask_decoder_extra_args={
                "dynamic_multimask_via_stability": True,
                "dynamic_multimask_stability_delta": 0.05,
                "dynamic_multimask_stability_thresh": 0.98,
            },
            use_memory_selection=apply_temporal_disambiguation,
            use_long_term_memory=use_long_term_memory,
            long_term_exclude_current_frame=long_term_exclude_current_frame,
            use_fast_weight_ltm=use_fast_weight_ltm,
        )
    else:
        model = Sam3TrackerPredictor(
            image_size=img_size,
            num_maskmem=7,
            backbone=backbone,
            backbone_stride=14,
            transformer=transformer,
            maskmem_backbone=maskmem_backbone,
            # SAM parameters
            multimask_output_in_sam=True,
            # Evaluation
            forward_backbone_per_frame_for_eval=True,
            trim_past_non_cond_mem_for_eval=False,
            # Multimask
            multimask_output_for_tracking=True,
            multimask_min_pt_num=0,
            multimask_max_pt_num=1,
            # Additional settings
            always_start_from_first_ann_frame=False,
            # Mask overlap
            non_overlap_masks_for_mem_enc=False,
            max_cond_frames_in_attn=4,
            offload_output_to_cpu_for_eval=False,
            # SAM decoder settings
            sam_mask_decoder_extra_args={
                "dynamic_multimask_via_stability": True,
                "dynamic_multimask_stability_delta": 0.05,
                "dynamic_multimask_stability_thresh": 0.98,
            },
            clear_non_cond_mem_around_input=True,
            fill_hole_area=0,
            use_memory_selection=apply_temporal_disambiguation,
            use_long_term_memory=use_long_term_memory,
            long_term_exclude_current_frame=long_term_exclude_current_frame,
            use_fast_weight_ltm=use_fast_weight_ltm,
        )

    return model


def _create_text_encoder(bpe_path: str, use_qk_norm: bool = False) -> VETextEncoder:
    """Create SAM3 text encoder."""
    tokenizer = SimpleTokenizer(bpe_path=bpe_path)
    return VETextEncoder(
        tokenizer=tokenizer,
        d_model=256,
        width=1024,
        heads=16,
        layers=24,
        use_qk_norm=use_qk_norm,
    )


def _create_vision_backbone(
    compile_mode=None, enable_inst_interactivity=True, img_size=1008, use_qk_norm=False
) -> Sam3DualViTDetNeck:
    """Create SAM3 visual backbone with ViT and neck."""
    # Position encoding
    position_encoding = _create_position_encoding(precompute_resolution=img_size)
    # ViT backbone
    vit_backbone: ViT = _create_vit_backbone(compile_mode=compile_mode, img_size=img_size, use_qk_norm=use_qk_norm)
    vit_neck: Sam3DualViTDetNeck = _create_vit_neck(
        position_encoding,
        vit_backbone,
        enable_inst_interactivity=enable_inst_interactivity,
    )
    # Visual neck
    return vit_neck


def _create_sam3_transformer(has_presence_token: bool = True, img_size=1008, use_qk_norm=False) -> TransformerWrapper:
    """Create SAM3 transformer encoder and decoder."""
    encoder: TransformerEncoderFusion = _create_transformer_encoder(use_qk_norm=use_qk_norm)
    decoder: TransformerDecoder = _create_transformer_decoder(img_size=img_size, use_qk_norm=use_qk_norm)

    return TransformerWrapper(encoder=encoder, decoder=decoder, d_model=256)


def _load_checkpoint(model, checkpoint_path):
    """Load model checkpoint from file."""
    with g_pathmgr.open(checkpoint_path, "rb") as f:
        ckpt = torch.load(f, map_location="cpu", weights_only=True)
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]

    # Check if checkpoint has "detector" prefix (SAM3 video model checkpoint)
    # or is a direct model state_dict (trained from scratch or finetuned)
    has_detector_prefix = any("detector" in k for k in ckpt.keys())

    if has_detector_prefix:
        # SAM3 video model checkpoint format
        sam3_image_ckpt = {
            k.replace("detector.", ""): v for k, v in ckpt.items() if "detector" in k
        }
        if model.inst_interactive_predictor is not None:
            sam3_image_ckpt.update(
                {
                    k.replace("tracker.", "inst_interactive_predictor.model."): v
                    for k, v in ckpt.items()
                    if "tracker" in k
                }
            )
    else:
        # Direct model state_dict (e.g., from trainer.py)
        sam3_image_ckpt = ckpt

    # Filter out parameters with shape mismatch (e.g., freqs_cis when resolution changes)
    model_state = model.state_dict()
    filtered_ckpt = {}
    skipped_keys = []

    for k, v in sam3_image_ckpt.items():
        if k in model_state:
            if model_state[k].shape == v.shape:
                filtered_ckpt[k] = v
            else:
                skipped_keys.append(f"{k} (ckpt: {v.shape}, model: {model_state[k].shape})")
        else:
            filtered_ckpt[k] = v  # Will be handled by strict=False

    missing_keys, unexpected_keys = model.load_state_dict(filtered_ckpt, strict=False)

    if len(skipped_keys) > 0:
        print(f"Skipped loading parameters with shape mismatch:")
        for key in skipped_keys:
            print(f"  {key}")

    if len(missing_keys) > 0:
        print(
            f"loaded {checkpoint_path} and found "
            f"missing keys (will be randomly initialized):\n{missing_keys}"
        )

    if len(unexpected_keys) > 0:
        print(f"Unexpected keys in checkpoint:\n{unexpected_keys}")


def _load_checkpoint_tracker(model, checkpoint_path, backbone_checkpoint_path=None):
    """Load model checkpoint from file."""
    with g_pathmgr.open(checkpoint_path, "rb") as f:
        ckpt = torch.load(f, map_location="cpu", weights_only=True)
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]

    # Check if checkpoint has "tracker" prefix (SAM3 tracker model checkpoint)
    # or is a direct model state_dict (trained from scratch or finetuned)
    has_tracker_prefix = any("tracker" in k for k in ckpt.keys())
    has_detector_prefix = any("detector" in k for k in ckpt.keys())

    if has_tracker_prefix:
        # SAM3 tracker model checkpoint format
        sam3_tracker_ckpt = {
            k.replace("tracker.", ""): v for k, v in ckpt.items() if "tracker" in k
        }
    else:
        # Direct model state_dict (e.g., from trainer.py)
        sam3_tracker_ckpt = ckpt

    if has_detector_prefix:
        sam3_tracker_ckpt.update(
            {
                k.replace("detector.", ""): v for k, v in ckpt.items() if "detector" in k
            }
        )

    # Filter out parameters with shape mismatch (e.g., freqs_cis when resolution changes)
    model_state = model.state_dict()
    filtered_ckpt = {}
    skipped_keys = []

    for k, v in sam3_tracker_ckpt.items():
        if k in model_state:
            if model_state[k].shape == v.shape:
                filtered_ckpt[k] = v
            else:
                skipped_keys.append(f"{k} (ckpt: {v.shape}, model: {model_state[k].shape})")
        else:
            filtered_ckpt[k] = v  # Will be handled by strict=False

    missing_keys, unexpected_keys = model.load_state_dict(filtered_ckpt, strict=False)

    if len(skipped_keys) > 0:
        print(f"Skipped loading parameters with shape mismatch:")
        for key in skipped_keys:
            print(f"  {key}")

    if len(missing_keys) > 0:
        print(
            f"loaded {checkpoint_path} and found "
            f"missing keys (will be randomly initialized):\n{missing_keys}"
        )

    if len(unexpected_keys) > 0:
        print(f"Unexpected keys in checkpoint:\n{unexpected_keys}")

    if backbone_checkpoint_path is not None:
        print(f"LOAD BACKBONE CHECKPOINT FROM {backbone_checkpoint_path}")
        with g_pathmgr.open(backbone_checkpoint_path, "rb") as f:
            ckpt = torch.load(f, map_location="cpu", weights_only=True)
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            ckpt = ckpt["model"]
        backbone_ckpt = {}
        for k, v in ckpt.items():
            if k.startswith('backbone.vision_backbone'):
                backbone_ckpt[k] = v

        missing_keys, unexpected_keys = model.load_state_dict(backbone_ckpt, strict=False)
        # Only report keys under backbone.vision_backbone.
        missing_keys = [k for k in missing_keys if k.startswith("backbone.vision_backbone")]
        unexpected_keys = [k for k in unexpected_keys if k.startswith("backbone.vision_backbone")]
        print(f"loaded {backbone_checkpoint_path} and found "
            f"missing keys (will be randomly initialized):\n{missing_keys}")
        print(f"Unexpected keys in checkpoint:\n{unexpected_keys}")
        print("SUCCESSFULLY LOADED BACKBONE CHECKPOINT")


def _setup_device_and_mode(model, device, eval_mode):
    """Setup model device and evaluation mode."""
    if device == "cuda":
        model = model.cuda()
    if eval_mode:
        model.eval()
    return model


def build_sam3_tracker_model(
    bpe_path=None,
    device="cuda" if torch.cuda.is_available() else "cpu",
    eval_mode=False,
    backbone_checkpoint_path=None,
    checkpoint_path=None,
    load_from_HF=True,
    enable_segmentation=True,
    enable_inst_interactivity=False,
    compile=False,
    img_size=1008,
    use_qk_norm=False,
    freeze_prompt_encoder=False,
    use_long_term_memory=False,
    long_term_exclude_current_frame=True,
    use_fast_weight_ltm=False,
    enable_meta_ttt=False,
    meta_ttt_inner_steps=3,
    meta_ttt_inner_lr=1e-3,
    meta_ttt_reg_lambda=0.01,
    meta_ttt_num_sample_slices=5,
    meta_ttt_use_mask_level=False,
):
    """
    Build the trainable SAM3 tracker (``SAM2Train``) used for tracker fine-tuning.

    Args:
        checkpoint_path: Optional path to a tracker or full SAM3 checkpoint. If None
            and ``load_from_HF`` is True, the SAM3 checkpoint is downloaded from HF.
        backbone_checkpoint_path: Optional checkpoint (e.g. a fine-tuned detector)
            whose ``backbone.vision_backbone.*`` weights override the vision backbone.
        load_from_HF: Whether to download the SAM3 checkpoint when none is given.
        img_size: Input image resolution.
        use_qk_norm: Whether to apply QK-norm (per-head RMSNorm) in attention layers.
        freeze_prompt_encoder: Whether to freeze the SAM prompt encoder.
        use_long_term_memory: Whether to add the long-term memory cross-attention.
        long_term_exclude_current_frame: Exclude the current frame from long-term memory.
        use_fast_weight_ltm: Whether to add the fast-weight long-term memory module.
        enable_meta_ttt: Attach a differentiable test-time-training inner loop
            (requires ``use_fast_weight_ltm``); ``meta_ttt_*`` configure it.
        bpe_path, device, eval_mode, enable_segmentation, enable_inst_interactivity,
        compile: Accepted for signature compatibility with the other builders.

    Returns:
        A ``SAM2Train`` tracker model.
    """
    if bpe_path is None:
        bpe_path = str(files("drsam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz"))

    # Build Tracker module
    tracker = build_tracker(
        apply_temporal_disambiguation=True,
        img_size=img_size,
        train=True,
        use_qk_norm=use_qk_norm,
        use_long_term_memory=use_long_term_memory,
        long_term_exclude_current_frame=long_term_exclude_current_frame,
        use_fast_weight_ltm=use_fast_weight_ltm,
    )

    if load_from_HF and checkpoint_path is None:
        checkpoint_path = download_ckpt_from_hf()
    # Load checkpoint if provided
    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}")
        _load_checkpoint_tracker(tracker, checkpoint_path, backbone_checkpoint_path)

    if freeze_prompt_encoder:
        print("Freezing tracker prompt encoder parameters")
        for param in tracker.sam_prompt_encoder.parameters():
            param.requires_grad = False

    # Meta-TTT: attach differentiable inner loop for training
    if enable_meta_ttt and use_fast_weight_ltm:
        from sam3.model.fast_weight_ltm import MetaTTTStep
        tracker.meta_ttt = MetaTTTStep(
            tracker,
            inner_steps=meta_ttt_inner_steps,
            inner_lr=meta_ttt_inner_lr,
            reg_lambda=meta_ttt_reg_lambda,
            num_sample_slices=meta_ttt_num_sample_slices,
            use_mask_level=meta_ttt_use_mask_level,
        )
        print(f"Meta-TTT enabled: inner_steps={meta_ttt_inner_steps}, "
              f"inner_lr={meta_ttt_inner_lr}, reg_lambda={meta_ttt_reg_lambda}, "
              f"use_mask_level={meta_ttt_use_mask_level}")

    return tracker


def build_sam3_image_model(
    bpe_path=None,
    device="cuda" if torch.cuda.is_available() else "cpu",
    eval_mode=True,
    checkpoint_path=None,
    load_from_HF=True,
    enable_segmentation=True,
    enable_inst_interactivity=False,
    compile=False,
    img_size=1008,
    use_qk_norm=False,
):
    """
    Build SAM3 image model

    Args:
        bpe_path: Path to the BPE tokenizer vocabulary
        device: Device to load the model on ('cuda' or 'cpu')
        eval_mode: Whether to set the model to evaluation mode
        checkpoint_path: Optional path to model checkpoint
        enable_segmentation: Whether to enable segmentation head
        enable_inst_interactivity: Whether to enable instance interactivity (SAM 1 task)
        compile_mode: To enable compilation, set to "default"
        use_qk_norm: Whether to apply QK-norm (per-head RMSNorm on queries/keys) in attention layers

    Returns:
        A SAM3 image model
    """
    if bpe_path is None:
        bpe_path = str(files("drsam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz"))
    # Create visual components
    compile_mode = "default" if compile else None
    vision_encoder = _create_vision_backbone(
        compile_mode=compile_mode, enable_inst_interactivity=enable_inst_interactivity, img_size=img_size, use_qk_norm=use_qk_norm
    )

    # Create text components
    text_encoder = _create_text_encoder(bpe_path, use_qk_norm=use_qk_norm)

    # Create visual-language backbone
    backbone = _create_vl_backbone(vision_encoder, text_encoder)

    # Create transformer components
    transformer = _create_sam3_transformer(img_size=img_size, use_qk_norm=use_qk_norm)

    # Create dot product scoring
    dot_prod_scoring = _create_dot_product_scoring()

    # Create segmentation head if enabled
    segmentation_head = (
        _create_segmentation_head(compile_mode=compile_mode, use_qk_norm=use_qk_norm)
        if enable_segmentation
        else None
    )

    # Create geometry encoder
    input_geometry_encoder = _create_geometry_encoder(img_size=img_size, use_qk_norm=use_qk_norm)
    if enable_inst_interactivity:
        sam3_pvs_base = build_tracker(apply_temporal_disambiguation=False, img_size=img_size)
        inst_predictor = SAM3InteractiveImagePredictor(sam3_pvs_base)
    else:
        inst_predictor = None
    # Create the SAM3 model
    model = _create_sam3_model(
        backbone,
        transformer,
        input_geometry_encoder,
        segmentation_head,
        dot_prod_scoring,
        inst_predictor,
        eval_mode,
    )
    if load_from_HF and checkpoint_path is None:
        checkpoint_path = download_ckpt_from_hf()
    # Load checkpoint if provided
    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}")
        _load_checkpoint(model, checkpoint_path)

    # Setup device and mode
    model = _setup_device_and_mode(model, device, eval_mode)

    return model

def download_ckpt_from_hf():
    SAM3_MODEL_ID = "facebook/sam3"
    SAM3_CKPT_NAME = "sam3.pt"
    SAM3_CFG_NAME = "config.json"
    _ = hf_hub_download(repo_id=SAM3_MODEL_ID, filename=SAM3_CFG_NAME)
    checkpoint_path = hf_hub_download(repo_id=SAM3_MODEL_ID, filename=SAM3_CKPT_NAME)
    return checkpoint_path


def _checkpoint_has_fast_weight_ltm(checkpoint_path):
    if checkpoint_path is None:
        return False
    with g_pathmgr.open(checkpoint_path, "rb") as f:
        ckpt = torch.load(f, map_location="cpu", weights_only=True)
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]
    return any("fast_weight_ltm." in key for key in ckpt)


def build_sam3_video_model(
    checkpoint_path: Optional[str] = None,
    detector_checkpoint_path: Optional[str] = None,
    tracker_checkpoint_path: Optional[str] = None,
    load_from_HF=True,
    bpe_path: Optional[str] = None,
    has_presence_token: bool = True,
    geo_encoder_use_img_cross_attn: bool = True,
    strict_state_dict_loading: bool = True,
    apply_temporal_disambiguation: bool = True,
    img_size=1008,
    device="cuda" if torch.cuda.is_available() else "cpu",
    compile=False,
    use_fast_weight_ltm=None,
    ttt_steps=10,
    ttt_lr=1e-3,
    ttt_reg_lambda=0.01,
    ttt_num_sample_slices=20,
    ttt_use_feature_level=False,
) -> Sam3VideoInferenceWithInstanceInteractivity:
    """
    Build SAM3 dense tracking model.

    Args:
        checkpoint_path: Optional path to full model checkpoint file (for tracker and other components)
        detector_checkpoint_path: Optional path to detector-only checkpoint file (loaded under ``detector.``)
        tracker_checkpoint_path: Optional path to tracker-only checkpoint file (loaded under ``tracker.``)
        load_from_HF: Whether to load checkpoint from HuggingFace if checkpoint_path is None
        bpe_path: Path to the BPE tokenizer file
        has_presence_token: Whether to use presence token
        geo_encoder_use_img_cross_attn: Whether to use image cross attention in geometry encoder
        strict_state_dict_loading: Whether to use strict loading (deprecated, always uses non-strict)
        apply_temporal_disambiguation: Whether to apply temporal disambiguation heuristics
        img_size: Input image resolution
        device: Device to load model on
        compile: Whether to compile the model
        use_fast_weight_ltm: Whether to build the fast-weight LTM; if None, it is
            enabled when the tracker or full checkpoint contains its weights
        ttt_*: Test-time-training settings used when the fast-weight LTM is enabled

    Returns:
        Sam3VideoInferenceWithInstanceInteractivity: The instantiated dense tracking model
    """
    if bpe_path is None:
        bpe_path = str(files("drsam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz"))

    if use_fast_weight_ltm is None:
        use_fast_weight_ltm = _checkpoint_has_fast_weight_ltm(
            tracker_checkpoint_path
        ) or _checkpoint_has_fast_weight_ltm(checkpoint_path)

    # Build Tracker module
    tracker = build_tracker(
        apply_temporal_disambiguation=apply_temporal_disambiguation,
        img_size=img_size,
        with_backbone=False,
        use_fast_weight_ltm=use_fast_weight_ltm,
    )

    # Build Detector components
    visual_neck = _create_vision_backbone(img_size=img_size)
    text_encoder = _create_text_encoder(bpe_path)
    backbone = SAM3VLBackbone(scalp=1, visual=visual_neck, text=text_encoder)
    transformer = _create_sam3_transformer(has_presence_token=has_presence_token, img_size=img_size)
    segmentation_head: UniversalSegmentationHead = _create_segmentation_head()
    input_geometry_encoder = _create_geometry_encoder(img_size=img_size)

    # Create main dot product scoring
    main_dot_prod_mlp = MLP(
        input_dim=256,
        hidden_dim=2048,
        output_dim=256,
        num_layers=2,
        dropout=0.1,
        residual=True,
        out_norm=nn.LayerNorm(256),
    )
    main_dot_prod_scoring = DotProductScoring(
        d_model=256, d_proj=256, prompt_mlp=main_dot_prod_mlp
    )

    # Build Detector module
    detector = Sam3ImageOnVideoMultiGPU(
        num_feature_levels=1,
        backbone=backbone,
        transformer=transformer,
        segmentation_head=segmentation_head,
        semantic_segmentation_head=None,
        input_geometry_encoder=input_geometry_encoder,
        use_early_fusion=True,
        use_dot_prod_scoring=True,
        dot_prod_scoring=main_dot_prod_scoring,
        supervise_joint_box_scores=has_presence_token,
    )

    # Build the main SAM3 video model
    if apply_temporal_disambiguation:
        model = Sam3VideoInferenceWithInstanceInteractivity(
            detector=detector,
            tracker=tracker,
            score_threshold_detection=0.5,
            assoc_iou_thresh=0.1,
            det_nms_thresh=0.1,
            new_det_thresh=0.7,
            hotstart_delay=15,
            hotstart_unmatch_thresh=8,
            hotstart_dup_thresh=8,
            suppress_unmatched_only_within_hotstart=True,
            min_trk_keep_alive=-1,
            max_trk_keep_alive=30,
            init_trk_keep_alive=30,
            suppress_overlapping_based_on_recent_occlusion_threshold=0.7,
            suppress_det_close_to_boundary=False,
            fill_hole_area=16,
            recondition_every_nth_frame=16,
            masklet_confirmation_enable=False,
            decrease_trk_keep_alive_for_empty_masklets=False,
            image_size=img_size,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            compile_model=compile,
            ttt_steps=ttt_steps,
            ttt_lr=ttt_lr,
            ttt_reg_lambda=ttt_reg_lambda,
            ttt_num_sample_slices=ttt_num_sample_slices,
            ttt_use_feature_level=ttt_use_feature_level,
        )
    else:
        # a version without any heuristics for ablation studies
        model = Sam3VideoInferenceWithInstanceInteractivity(
            detector=detector,
            tracker=tracker,
            score_threshold_detection=0.5,
            assoc_iou_thresh=0.1,
            det_nms_thresh=0.1,
            new_det_thresh=0.7,
            hotstart_delay=0,
            hotstart_unmatch_thresh=0,
            hotstart_dup_thresh=0,
            suppress_unmatched_only_within_hotstart=True,
            min_trk_keep_alive=-1,
            max_trk_keep_alive=30,
            init_trk_keep_alive=30,
            suppress_overlapping_based_on_recent_occlusion_threshold=0.7,
            suppress_det_close_to_boundary=False,
            fill_hole_area=16,
            recondition_every_nth_frame=0,
            masklet_confirmation_enable=False,
            decrease_trk_keep_alive_for_empty_masklets=False,
            image_size=img_size,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            compile_model=compile,
            ttt_steps=ttt_steps,
            ttt_lr=ttt_lr,
            ttt_reg_lambda=ttt_reg_lambda,
            ttt_num_sample_slices=ttt_num_sample_slices,
            ttt_use_feature_level=ttt_use_feature_level,
        )

    # Load checkpoint if provided
    model_state = model.state_dict()

    # Step 1: Load full model checkpoint (e.g., from HuggingFace)
    if load_from_HF and checkpoint_path is None:
        checkpoint_path = download_ckpt_from_hf()

    if checkpoint_path is not None:
        print(f"Loading full model checkpoint from {checkpoint_path}")
        with g_pathmgr.open(checkpoint_path, "rb") as f:
            ckpt = torch.load(f, map_location="cpu", weights_only=True)

        if "model" in ckpt and isinstance(ckpt["model"], dict):
            ckpt = ckpt["model"]

        filtered_ckpt = {}
        skipped_keys = []

        for k, v in ckpt.items():
            if k in model_state:
                if model_state[k].shape == v.shape:
                    filtered_ckpt[k] = v
                else:
                    skipped_keys.append(f"{k} (ckpt: {v.shape}, model: {model_state[k].shape})")
            else:
                filtered_ckpt[k] = v  # Will be handled by strict=False

        missing_keys, unexpected_keys = model.load_state_dict(filtered_ckpt, strict=False)

        if len(missing_keys) > 0:
            print(f"Full model checkpoint missing keys (will be randomly initialized):\n{missing_keys}")

        if len(unexpected_keys) > 0:
            print(f"Unexpected keys in full model checkpoint:\n{unexpected_keys}")

    # Step 2: Load detector checkpoint if provided
    if detector_checkpoint_path is not None:
        print(f"Loading detector checkpoint from {detector_checkpoint_path}")
        with g_pathmgr.open(detector_checkpoint_path, "rb") as f:
            detector_ckpt = torch.load(f, map_location="cpu", weights_only=True)

        if "model" in detector_ckpt and isinstance(detector_ckpt["model"], dict):
            detector_ckpt = detector_ckpt["model"]

        # Add "detector." prefix to all keys
        detector_ckpt_with_prefix = {}
        for k, v in detector_ckpt.items():
            new_key = f"detector.{k}"
            detector_ckpt_with_prefix[new_key] = v

        missing_keys, unexpected_keys = model.load_state_dict(detector_ckpt_with_prefix, strict=False)

        # Only report keys under the detector.
        missing_keys = [k for k in missing_keys if k.startswith("detector.")]
        unexpected_keys = [k for k in unexpected_keys if k.startswith("detector.")]

        if len(missing_keys) > 0:
            print(f"Detector checkpoint missing keys (will be loaded from HF or randomly initialized):\n{missing_keys}")

        if len(unexpected_keys) > 0:
            print(f"Unexpected keys in detector checkpoint:\n{unexpected_keys}")

    # Step 3: Load tracker checkpoint if provided
    if tracker_checkpoint_path is not None:
        with g_pathmgr.open(tracker_checkpoint_path, "rb") as f:
            tracker_ckpt = torch.load(f, map_location="cpu", weights_only=True)

        if "model" in tracker_ckpt and isinstance(tracker_ckpt["model"], dict):
            tracker_ckpt = tracker_ckpt["model"]

        # Add "tracker." prefix to all keys
        tracker_ckpt_with_prefix = {}
        for k, v in tracker_ckpt.items():
            new_key = f"tracker.{k}"
            tracker_ckpt_with_prefix[new_key] = v

        missing_keys, unexpected_keys = model.load_state_dict(tracker_ckpt_with_prefix, strict=False)

        if len(missing_keys) > 0:
            print(f"Tracker checkpoint missing keys (will be loaded from HF or randomly initialized):\n{missing_keys}")

        if len(unexpected_keys) > 0:
            print(f"Unexpected keys in tracker checkpoint:\n{unexpected_keys}")

    if getattr(model.tracker, "fast_weight_ltm", None) is not None:
        model.tracker.fast_weight_ltm.cache_base_w_fast()

    model.to(device=device)
    return model


def build_sam3_video_predictor(*model_args, gpus_to_use=None, **model_kwargs):
    return Sam3VideoPredictorMultiGPU(
        *model_args, gpus_to_use=gpus_to_use, **model_kwargs
    )
