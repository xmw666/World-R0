"""Frozen bidirectional V-JEPA ViT-G with K7 mix."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from world_r0.train.backbone_build import build_jepa_teacher_encoder
from world_r0.train.k7 import combine_k7_outputs
from world_r0.train.load_pretrained import load_vjepa_checkpoint

DEFAULT_JEPA_G_WEIGHTS = ""  # must be provided via weights_path
DEFAULT_VJEPA_G_K7_LAYERS = [21, 25, 29, 33, 35, 37, 39]
JEPA_DIM = 1408
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def encode_vjepa_k7(
    encoder: nn.Module,
    x: torch.Tensor,
    layer_indices: Sequence[int],
) -> torch.Tensor:
    layers = [int(i) for i in layer_indices]
    wanted = set(layers)
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(idx: int):
        def _hook(_mod, _inp, out):
            tok = out[0] if isinstance(out, tuple) else out
            captured[idx] = tok

        return _hook

    param = next(encoder.parameters())
    x = x.to(device=param.device, dtype=param.dtype)
    for idx in wanted:
        hooks.append(encoder.blocks[idx].register_forward_hook(_make_hook(idx)))
    try:
        use_amp = param.device.type == "cuda" and param.dtype == torch.bfloat16
        with torch.autocast(
            device_type=param.device.type,
            dtype=torch.bfloat16,
            enabled=use_amp,
        ):
            encoder(x)
            last_ln = encoder.norms_block[-1]
            outputs = [last_ln(captured[i]) for i in layers]
            mixed = combine_k7_outputs(outputs)
    finally:
        for h in hooks:
            h.remove()
    missing = [i for i in layers if i not in captured]
    if missing:
        raise RuntimeError(f"VJEPA-G K7 missing blocks: {missing}")
    return mixed.float()


class FrozenJepaGK7Teacher(nn.Module):
    def __init__(self, encoder: nn.Module, *, k7_layers: Optional[Sequence[int]] = None):
        super().__init__()
        self.encoder = encoder
        self.k7_layers: List[int] = list(k7_layers or DEFAULT_VJEPA_G_K7_LAYERS)
        self.embed_dim = int(encoder.embed_dim)
        n_blocks = len(encoder.blocks)
        bad = [i for i in self.k7_layers if i < 0 or i >= n_blocks]
        if bad:
            raise ValueError(f"K7 layers {bad} out of range for depth={n_blocks}")
        if self.embed_dim != JEPA_DIM:
            raise ValueError(f"expected JEPA D={JEPA_DIM}, got {self.embed_dim}")

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor, masks=None, training: bool = False) -> torch.Tensor:
        del masks, training
        return encode_vjepa_k7(self.encoder, x, self.k7_layers)


def _freeze(encoder: nn.Module, dtype: torch.dtype) -> nn.Module:
    encoder.to(dtype)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def build_frozen_jepa_g_k7_teacher(
    *,
    weights_path: str = DEFAULT_JEPA_G_WEIGHTS,
    image_height: int = 256,
    image_width: int = 256,
    patch_size: int = 16,
    tubelet_size: int = 2,
    num_frames_padded: int = 16,
    dtype: str = "bf16",
    k7_layers: Optional[Sequence[int]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"teacher weights not found: {weights_path}")

    encoder = build_jepa_teacher_encoder(
        image_size=(image_height, image_width),
        num_frames=num_frames_padded,
        tubelet_size=tubelet_size,
        patch_size=patch_size,
        use_activation_checkpointing=False,
        n_output_distillation=1,
    )
    load_report = load_vjepa_checkpoint(encoder, weights_path, load_pretrained=True, strict=False)
    encoder_report = load_report.get("encoder", {}) or {}
    missing = int(encoder_report.get("missing", 0))
    if missing:
        sample = encoder_report.get("missing_sample", [])
        suffix = f"; sample={sample}" if sample else ""
        raise RuntimeError(
            f"teacher weights are incomplete: {missing} encoder key(s) missing "
            f"from {weights_path}{suffix}"
        )
    encoder = _freeze(encoder, _DTYPES[dtype])
    layers = list(k7_layers or DEFAULT_VJEPA_G_K7_LAYERS)
    teacher = FrozenJepaGK7Teacher(encoder, k7_layers=layers)
    report = {
        "role": "jepa_teacher_k7",
        "model_name": "vit_giant_xformers",
        "frame_causal": False,
        "embed_dim": int(teacher.embed_dim),
        "weights_path": os.path.abspath(weights_path),
        "k7_layers": layers,
        "feature_mode": "k7_mean_plus_last_spatial_mean",
    }
    return teacher, report
