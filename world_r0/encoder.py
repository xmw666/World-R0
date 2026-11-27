"""Standalone World-R0 causal video encoder (EMA weights, inference-only)."""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from einops import rearrange

from world_r0.attention import install_frame_causal_rope
from world_r0.backbone.vision_transformer import vit_large

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CKPT_DIR = os.path.join(_PKG_DIR, "checkpoints")

VARIANTS: Dict[str, Dict] = {
    "tubelet2": {
        "tubelet_size": 2,
        "default_ckpt": os.path.join(_DEFAULT_CKPT_DIR, "world_r0_tubelet2_ema.pt"),
    },
    "tubelet4": {
        "tubelet_size": 4,
        "default_ckpt": os.path.join(_DEFAULT_CKPT_DIR, "world_r0_tubelet4_ema.pt"),
    },
}


def _strip_prefix(state: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if not any(k.startswith(prefix) for k in state):
        return state
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state.items()
    }


def load_ema_state_dict(ckpt_path: str) -> Dict[str, torch.Tensor]:
    """Load a slim EMA checkpoint into a flat encoder state_dict."""
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "ema_encoder" in obj and isinstance(obj["ema_encoder"], dict):
        state = obj["ema_encoder"]
    elif isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        model_sd = obj["model"]
        state = {
            k[len("ema_encoder.") :]: v
            for k, v in model_sd.items()
            if k.startswith("ema_encoder.")
        }
        if not state:
            raise KeyError(f"no ema_encoder.* keys in model dict: {ckpt_path}")
    elif isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
        state = obj
    else:
        raise ValueError(f"unrecognized checkpoint format: {ckpt_path}")

    state = _strip_prefix(state, "module.")
    state = _strip_prefix(state, "ema_encoder.")
    state = _strip_prefix(state, "encoder.")
    return state


def build_backbone(
    *,
    image_size: int = 256,
    patch_size: int = 16,
    num_frames: int = 16,
    tubelet_size: int = 2,
    frame_causal: bool = True,
    use_activation_checkpointing: bool = False,
    n_output_distillation: int = 1,
) -> nn.Module:
    img_size = (image_size, image_size)
    h_p = image_size // patch_size
    w_p = image_size // patch_size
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


class WorldR0Encoder(nn.Module):
    """Causal ViT-L video encoder with EMA weights.

    Input:  ``video`` float tensor ``[B, T, 3, H, W]`` in ``[0, 1]``.
    Output: tokens ``[B, T_tok, H_p * W_p, D]`` with ``D=1024``.
    """

    def __init__(
        self,
        variant: str = "tubelet2",
        ckpt_path: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
        image_size: int = 256,
        num_frames: int = 16,
        patch_size: int = 16,
        frame_causal: bool = True,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant={variant!r}; choose from {sorted(VARIANTS)}")

        cfg = VARIANTS[variant]
        self.variant = variant
        self.tubelet_size = int(cfg["tubelet_size"])
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.num_frames = int(num_frames)
        self.frame_causal = bool(frame_causal)

        self.H_p = self.image_size // self.patch_size
        self.W_p = self.image_size // self.patch_size
        self.T_tok = self.num_frames // self.tubelet_size
        self.tokens_per_frame = self.H_p * self.W_p

        self.backbone = build_backbone(
            image_size=self.image_size,
            patch_size=self.patch_size,
            num_frames=self.num_frames,
            tubelet_size=self.tubelet_size,
            frame_causal=self.frame_causal,
            use_activation_checkpointing=False,
            n_output_distillation=1,
        )
        self.embed_dim = int(self.backbone.embed_dim)

        mean = torch.tensor(_IMAGENET_MEAN).view(1, 1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 1, 3, 1, 1)
        self.register_buffer("_img_mean", mean, persistent=False)
        self.register_buffer("_img_std", std, persistent=False)

        path = ckpt_path or cfg["default_ckpt"]
        if path and os.path.isfile(path):
            state = load_ema_state_dict(path)
            missing, unexpected = self.backbone.load_state_dict(state, strict=False)
            if unexpected:
                raise RuntimeError(f"unexpected keys when loading {path}: {unexpected[:8]}")
            # norms_block for unused hierarchical levels may be missing when
            # training froze dead norms; tolerate missing only those.
            bad_missing = [k for k in missing if not k.startswith("norms_block.")]
            if bad_missing:
                raise RuntimeError(f"missing keys when loading {path}: {bad_missing[:8]}")
            self.ckpt_path = path
        else:
            self.ckpt_path = None

        self.to(device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        # Keep backbone in eval for inference packaging.
        super().train(False)
        return self

    def expected_output_shape(self, batch_size: int = 1) -> Tuple[int, int, int, int]:
        return (batch_size, self.T_tok, self.tokens_per_frame, self.embed_dim)

    def _normalize(self, video: torch.Tensor) -> torch.Tensor:
        return (video - self._img_mean.to(dtype=video.dtype)) / self._img_std.to(
            dtype=video.dtype
        )

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """Encode a video clip.

        Args:
            video: ``[B, T, 3, H, W]`` RGB in ``[0, 1]``. ``T`` must equal
                ``num_frames`` (default 16). ``H``/``W`` must equal ``image_size``.

        Returns:
            ``[B, T_tok, H_p * W_p, D]`` token features.
        """
        if video.ndim != 5:
            raise ValueError(f"expected [B,T,3,H,W], got shape {tuple(video.shape)}")
        b, t, c, h, w = video.shape
        if c != 3:
            raise ValueError(f"expected 3 channels, got {c}")
        if t != self.num_frames:
            raise ValueError(f"expected T={self.num_frames}, got {t}")
        if h != self.image_size or w != self.image_size:
            raise ValueError(
                f"expected HxW={self.image_size}x{self.image_size}, got {h}x{w}"
            )

        x = self._normalize(video)
        x = rearrange(x, "b t c h w -> b c t h w")
        tokens = self.backbone(x, masks=None, training=False)
        if isinstance(tokens, (list, tuple)):
            tokens = tokens[-1]
        # [B, T_tok * HW, D] -> [B, T_tok, HW, D]
        return tokens.view(b, self.T_tok, self.tokens_per_frame, self.embed_dim)
