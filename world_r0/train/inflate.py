"""Inflate tubelet=2 ckpt tensors into tubelet=4 shapes when needed."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


def inflate_conv3d_temporal(weight: Tensor, new_t: int) -> Tensor:
    if weight.ndim != 5:
        raise ValueError(f"expected 5D Conv3d weight, got shape {tuple(weight.shape)}")
    old_t = int(weight.shape[2])
    new_t = int(new_t)
    if new_t == old_t:
        return weight
    if new_t % old_t != 0:
        raise ValueError(f"new_t={new_t} not divisible by old_t={old_t}")
    reps = new_t // old_t
    return weight.repeat(1, 1, reps, 1, 1) / float(reps)


def inflate_linear_out(
    weight: Tensor,
    bias: Optional[Tensor],
    new_out: int,
) -> Tuple[Tensor, Optional[Tensor]]:
    if weight.ndim != 2:
        raise ValueError(f"expected 2D Linear weight, got shape {tuple(weight.shape)}")
    old_out = int(weight.shape[0])
    new_out = int(new_out)
    if new_out == old_out:
        return weight, bias
    if new_out % old_out != 0:
        raise ValueError(f"new_out={new_out} not divisible by old_out={old_out}")
    reps = new_out // old_out
    w = weight.repeat(reps, 1) / float(reps)
    b = None if bias is None else bias.repeat(reps) / float(reps)
    return w, b


def inflate_param_if_needed(
    name: str,
    ckpt_t: Tensor,
    model_t: Tensor,
) -> Optional[Tensor]:
    if not hasattr(ckpt_t, "shape") or not hasattr(model_t, "shape"):
        return None
    if tuple(ckpt_t.shape) == tuple(model_t.shape):
        return None

    if name.endswith("patch_embed.proj.weight") and ckpt_t.ndim == 5 and model_t.ndim == 5:
        if (
            ckpt_t.shape[0] == model_t.shape[0]
            and ckpt_t.shape[1] == model_t.shape[1]
            and ckpt_t.shape[3:] == model_t.shape[3:]
        ):
            return inflate_conv3d_temporal(ckpt_t, int(model_t.shape[2]))

    if (
        (name.endswith("jepa_head.proj.weight") or name.endswith("dino_head.proj.weight"))
        and ckpt_t.ndim == 2
        and model_t.ndim == 2
        and ckpt_t.shape[1] == model_t.shape[1]
    ):
        w, _ = inflate_linear_out(ckpt_t, None, int(model_t.shape[0]))
        return w

    if (
        (name.endswith("jepa_head.proj.bias") or name.endswith("dino_head.proj.bias"))
        and ckpt_t.ndim == 1
        and model_t.ndim == 1
    ):
        old = int(ckpt_t.shape[0])
        new = int(model_t.shape[0])
        if new % old == 0 and new != old:
            reps = new // old
            return ckpt_t.repeat(reps) / float(reps)

    return None
