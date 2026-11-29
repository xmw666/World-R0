"""Frozen DINOv3-H+ teacher (last-layer or K7 mix)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from world_r0.train.k7 import combine_k7_outputs

DEFAULT_DINO_H = ""  # must be provided via ckpt_path
DINO_DIM = 1280
_DINO_SPECIAL = 1 + 4
DEFAULT_DINO_H_K7_LAYERS = [19, 21, 23, 25, 27, 29, 31]
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def resolve_hf_ckpt_dir(path: str) -> str:
    if not path:
        raise FileNotFoundError("dino ckpt_path is empty")
    path = os.path.abspath(path)
    if os.path.isfile(os.path.join(path, "config.json")):
        return path
    snap_root = os.path.join(path, "snapshots")
    if os.path.isdir(snap_root):
        for name in ("master", "main"):
            cand = os.path.join(snap_root, name)
            if os.path.isfile(os.path.join(cand, "config.json")):
                return cand
        for name in sorted(os.listdir(snap_root)):
            cand = os.path.join(snap_root, name)
            if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
                return cand
    raise FileNotFoundError(f"dino ckpt_path not found or missing config.json: {path}")


def _get_dino_block_list(dino: nn.Module) -> nn.ModuleList:
    """Resolve ViT block ModuleList across transformers DINOv3 layouts.

    - older / some hubs: ``dino.layer``
    - transformers≥4.5x encoder wrapper: ``dino.encoder.layer``
    - transformers 5.x dinov3_vit: ``dino.model.layer`` (encoder named ``model``)
    """
    for path in (
        ("layer",),
        ("encoder", "layer"),
        ("model", "layer"),
    ):
        cur: Any = dino
        ok = True
        for attr in path:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    raise AttributeError(
        "expected DINOv3 blocks at .layer / .encoder.layer / .model.layer; "
        f"got type={type(dino).__name__} children={[n for n, _ in dino.named_children()]}"
    )


def _encode_dino_h_k7(
    dino: nn.Module,
    x: torch.Tensor,
    k7_layers: Sequence[int],
    n_patch: int,
) -> torch.Tensor:
    layers = [int(i) for i in k7_layers]
    blocks = _get_dino_block_list(dino)
    n_blocks = len(blocks)
    bad = [i for i in layers if i < 0 or i >= n_blocks]
    if bad:
        raise ValueError(f"DINO-H K7 layers {bad} out of range for depth={n_blocks}")

    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(idx: int):
        def _hook(_mod, _inp, out):
            tok = out[0] if isinstance(out, tuple) else out
            captured[idx] = tok

        return _hook

    for idx in set(layers):
        hooks.append(blocks[idx].register_forward_hook(_make_hook(idx)))
    try:
        dino(pixel_values=x)
        if not hasattr(dino, "norm"):
            raise AttributeError("expected DINOv3 model with final `.norm` LayerNorm")
        last_ln = dino.norm
        outputs = []
        for i in layers:
            tok = last_ln(captured[i])
            patch = tok[:, _DINO_SPECIAL : _DINO_SPECIAL + n_patch, :]
            if patch.shape[1] != n_patch:
                raise RuntimeError(
                    f"DINO-H K7 patch n={patch.shape[1]} != {n_patch} at layer {i}"
                )
            outputs.append(patch)
        mixed = combine_k7_outputs(outputs)
    finally:
        for h in hooks:
            h.remove()
    missing = [i for i in layers if i not in captured]
    if missing:
        raise RuntimeError(f"DINO-H K7 missing blocks: {missing}")
    return mixed.float()


class FrozenDinoHTeacher(nn.Module):
    def __init__(
        self,
        *,
        ckpt_path: str,
        image_height: int,
        image_width: int,
        patch_size: int = 16,
        frame_batch: int = 16,
        dtype: str = "bf16",
        k7_layers: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        ckpt_path = resolve_hf_ckpt_dir(ckpt_path)
        from transformers import AutoModel

        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.patch_size = int(patch_size)
        self.h_p = self.image_height // self.patch_size
        self.w_p = self.image_width // self.patch_size
        self.n_patch = self.h_p * self.w_p
        self.frame_batch = int(frame_batch)
        self.embed_dim = DINO_DIM
        self.ckpt_path = ckpt_path
        if k7_layers is None:
            self.k7_layers: List[int] = list(DEFAULT_DINO_H_K7_LAYERS)
        else:
            self.k7_layers = [int(i) for i in k7_layers]

        self.dino = AutoModel.from_pretrained(ckpt_path)
        dt = _DTYPES.get(str(dtype).lower(), torch.bfloat16)
        self.dino.to(dt)
        self.dino.eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)

        if self.k7_layers:
            n_blocks = len(_get_dino_block_list(self.dino))
            bad = [i for i in self.k7_layers if i < 0 or i >= n_blocks]
            if bad:
                raise ValueError(
                    f"DINO-H K7 layers {bad} out of range for depth={n_blocks}"
                )

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        return self

    @torch.no_grad()
    def forward(self, frames_norm: torch.Tensor) -> torch.Tensor:
        if frames_norm.ndim != 5:
            raise ValueError(f"expected [B,T,3,H,W], got {tuple(frames_norm.shape)}")
        b, t, c, h, w = frames_norm.shape
        if h != self.image_height or w != self.image_width:
            raise ValueError(
                f"expected HxW={self.image_height}x{self.image_width}, got {h}x{w}"
            )
        chunks = []
        for s in range(0, t, self.frame_batch):
            chunk = frames_norm[:, s : s + self.frame_batch]
            bt = chunk.shape[1]
            x = chunk.reshape(b * bt, c, h, w)
            param = next(self.dino.parameters())
            x = x.to(device=param.device, dtype=param.dtype)
            if self.k7_layers:
                feat = _encode_dino_h_k7(self.dino, x, self.k7_layers, self.n_patch)
            else:
                tokens = self.dino(pixel_values=x).last_hidden_state.float()
                feat = tokens[:, _DINO_SPECIAL : _DINO_SPECIAL + self.n_patch, :]
                if feat.shape[1] != self.n_patch:
                    raise RuntimeError(
                        f"DINO patch n={feat.shape[1]} != {self.n_patch} (H={h},W={w})"
                    )
            chunks.append(feat.reshape(b, bt, self.n_patch, DINO_DIM))
        feat = torch.cat(chunks, dim=1)
        return feat.reshape(b, t * self.n_patch, DINO_DIM)


def build_frozen_dino_h_teacher(
    *,
    ckpt_path: str = DEFAULT_DINO_H,
    image_height: int = 256,
    image_width: int = 256,
    patch_size: int = 16,
    num_frames: int = 16,
    frame_batch: int = 16,
    dtype: str = "bf16",
    k7_layers: Optional[Sequence[int]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    teacher = FrozenDinoHTeacher(
        ckpt_path=ckpt_path,
        image_height=image_height,
        image_width=image_width,
        patch_size=patch_size,
        frame_batch=frame_batch,
        dtype=dtype,
        k7_layers=k7_layers,
    )
    report = {
        "role": "dino_teacher_h_k7" if teacher.k7_layers else "dino_teacher",
        "ckpt_path": teacher.ckpt_path,
        "embed_dim": DINO_DIM,
        "dtype": dtype,
        "k7_layers": list(teacher.k7_layers),
        "feature_mode": (
            "k7_mean_plus_last_spatial_mean" if teacher.k7_layers else "last_layer"
        ),
    }
    return teacher, report
