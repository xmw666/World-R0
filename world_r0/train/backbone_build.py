"""Build student (optional causal) and bidirectional JEPA teacher encoders."""

from __future__ import annotations

from typing import Tuple, Union

from torch import nn

from world_r0.attention import install_frame_causal_rope
from world_r0.backbone.vision_transformer import vit_giant_xformers, vit_large


def _img_size(image_size: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(image_size, int):
        return (image_size, image_size)
    return (int(image_size[0]), int(image_size[1]))


def build_student_encoder(
    *,
    image_size: Union[int, Tuple[int, int]] = 256,
    num_frames: int = 16,
    tubelet_size: int = 2,
    patch_size: int = 16,
    frame_causal: bool = True,
    use_activation_checkpointing: bool = False,
    n_output_distillation: int = 1,
) -> nn.Module:
    img_size = _img_size(image_size)
    h_p = img_size[0] // patch_size
    w_p = img_size[1] // patch_size
    encoder = vit_large(
        img_size=img_size,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        use_sdpa=True,
        use_silu=False,
        wide_silu=True,
        uniform_power=True,
        use_rope=True,
        use_activation_checkpointing=use_activation_checkpointing,
        is_causal=False,
        interpolate_rope=True,
        modality_embedding=True,
        img_temporal_dim_size=1,
        n_output_distillation=n_output_distillation,
    )
    if frame_causal:
        install_frame_causal_rope(encoder, h_patches=h_p, w_patches=w_p)
    return encoder


def build_jepa_teacher_encoder(
    *,
    image_size: Union[int, Tuple[int, int]] = 256,
    num_frames: int = 16,
    tubelet_size: int = 2,
    patch_size: int = 16,
    use_activation_checkpointing: bool = False,
    n_output_distillation: int = 1,
) -> nn.Module:
    """Bidirectional ViT-G — never installs frame-causal RoPE."""
    img_size = _img_size(image_size)
    return vit_giant_xformers(
        img_size=img_size,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        use_sdpa=True,
        use_silu=False,
        wide_silu=True,
        uniform_power=True,
        use_rope=True,
        use_activation_checkpointing=use_activation_checkpointing,
        is_causal=False,
        interpolate_rope=True,
        modality_embedding=True,
        img_temporal_dim_size=1,
        n_output_distillation=n_output_distillation,
    )
