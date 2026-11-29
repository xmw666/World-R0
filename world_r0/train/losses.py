"""Shared loss helpers for dual-teacher distill."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def apply_masks(x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    d = x.size(-1)
    idx = masks.unsqueeze(-1).expand(-1, -1, d)
    return torch.gather(x, dim=1, index=idx)


def norm_hier(h: torch.Tensor, embed_dim: int) -> torch.Tensor:
    chunks = [
        F.layer_norm(h[..., i * embed_dim : (i + 1) * embed_dim], (embed_dim,))
        for i in range(h.shape[-1] // embed_dim)
    ]
    return torch.cat(chunks, dim=-1)


def mask_distance_weights(
    masks_pred: torch.Tensor,
    masks_enc: torch.Tensor,
    h_patches: int,
    w_patches: int,
) -> torch.Tensor:
    tpf = h_patches * w_patches

    def _sep(ids):
        t = ids // tpf
        rem = ids - t * tpf
        h = rem // w_patches
        w = rem - h * w_patches
        return torch.stack([t.float(), h.float(), w.float()], dim=-1)

    pred = _sep(masks_pred)
    enc = _sep(masks_enc)
    dist = torch.cdist(enc, pred, p=2)
    dmin = dist.min(dim=-1).values.clamp_min(1e-3) ** 0.5
    return dmin
