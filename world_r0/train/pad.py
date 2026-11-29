"""First-frame pad helper."""

from __future__ import annotations

import torch


def pad_first_frame(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 5:
        raise ValueError(f"expected [B,T,3,H,W], got shape {tuple(images.shape)}")
    first = images[:, :1]
    return torch.cat([first, images], dim=1)
