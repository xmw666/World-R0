"""Build VJEPA-style predictor with optional frame-causal RoPE."""

from __future__ import annotations

from typing import Optional, Tuple, Union

from torch import nn

from world_r0.attention import install_frame_causal_rope
from world_r0.predictor.vision_transformer_predictor import vit_predictor


def build_predictor(
    *,
    img_size: Union[int, Tuple[int, int]] = (256, 256),
    patch_size: int = 16,
    num_frames: int = 16,
    tubelet_size: int = 2,
    embed_dim: int = 1024,
    pred_embed_dim: int = 384,
    pred_depth: int = 12,
    pred_num_heads: int = 12,
    frame_causal: bool = True,
    use_activation_checkpointing: bool = False,
    use_mask_tokens: bool = True,
    num_mask_tokens: int = 2,
    zero_init_mask_tokens: bool = True,
    return_all_tokens: bool = True,
    teacher_embed_dim: Optional[int] = None,
    n_output_distillation: Optional[int] = None,
) -> nn.Module:
    if isinstance(img_size, int):
        img_size = (img_size, img_size)
    h_p = img_size[0] // patch_size
    w_p = img_size[1] // patch_size

    extra = {}
    if teacher_embed_dim is not None:
        extra["teacher_embed_dim"] = int(teacher_embed_dim)
    if n_output_distillation is not None:
        extra["n_output_distillation"] = int(n_output_distillation)

    predictor = vit_predictor(
        img_size=img_size,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        embed_dim=embed_dim,
        predictor_embed_dim=pred_embed_dim,
        depth=pred_depth,
        num_heads=pred_num_heads,
        use_mask_tokens=use_mask_tokens,
        num_mask_tokens=num_mask_tokens,
        zero_init_mask_tokens=zero_init_mask_tokens,
        use_rope=True,
        use_sdpa=True,
        is_causal=False,
        use_silu=False,
        wide_silu=True,
        use_activation_checkpointing=use_activation_checkpointing,
        return_all_tokens=return_all_tokens,
        uniform_power=True,
        interpolate_rope=True,
        modality_embedding=True,
        img_temporal_dim_size=1,
        **extra,
    )
    if frame_causal:
        install_frame_causal_rope(predictor, h_patches=h_p, w_patches=w_p)
    return predictor
