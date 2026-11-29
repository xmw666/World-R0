"""JEPA / DINO prediction heads and tubelet index expand."""

from __future__ import annotations

import torch
from torch import nn


def expand_tubelet_indices(
    idx: torch.Tensor,
    tokens_per_frame: int,
    expand_factor: int = 2,
) -> torch.Tensor:
    f = int(expand_factor)
    if f < 1:
        raise ValueError(f"expand_factor must be >= 1, got {f}")
    if f == 1:
        return idx
    hw = int(tokens_per_frame)
    t_tok = idx // hw
    spat = idx % hw
    parts = [(f * t_tok + k) * hw + spat for k in range(f)]
    return torch.stack(parts, dim=-1).reshape(*idx.shape[:-1], idx.shape[-1] * f)


def unpack_expand_features(feat: torch.Tensor, expand_factor: int = 2) -> torch.Tensor:
    f = int(expand_factor)
    if f < 1:
        raise ValueError(f"expand_factor must be >= 1, got {f}")
    b, l, c_f = feat.shape
    if c_f % f != 0:
        raise ValueError(f"last dim {c_f} not divisible by expand_factor={f}")
    c = c_f // f
    return feat.view(b, l, f, c).reshape(b, l * f, c)


class JepaHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 1408):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class ExpandUnpackHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, expand_factor: int = 2):
        super().__init__()
        self.out_dim = int(out_dim)
        self.expand_factor = int(expand_factor)
        if self.expand_factor < 1:
            raise ValueError(f"expand_factor must be >= 1, got {self.expand_factor}")
        self.proj = nn.Linear(in_dim, self.expand_factor * self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unpack_expand_features(self.proj(x), expand_factor=self.expand_factor)
