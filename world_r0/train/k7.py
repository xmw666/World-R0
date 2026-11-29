"""DINOv3-style K7 feature mix."""

from __future__ import annotations

import torch


def combine_k7_outputs(outputs: list[torch.Tensor]) -> torch.Tensor:
    """outputs: list of [B, L, D] → [B, L, D]."""
    if len(outputs) == 1:
        patch_tokens = outputs[0]
    else:
        patch_tokens = torch.stack(outputs, dim=0).mean(dim=0)
    final_mean = outputs[-1].mean(dim=1, keepdim=True)
    return patch_tokens + final_mean
