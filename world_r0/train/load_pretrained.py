"""Load official V-JEPA 2.1 checkpoints into World-R0 encoders."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
from torch import nn

from world_r0.train.inflate import inflate_param_if_needed


def _strip_prefix(key: str) -> str:
    k = key
    for p in ("module.", "backbone."):
        if k.startswith(p):
            k = k[len(p) :]
    return k


def _extract_state(ckpt: dict, preferred: Tuple[str, ...]) -> dict:
    for key in preferred:
        if key in ckpt and isinstance(ckpt[key], dict):
            return {_strip_prefix(k): v for k, v in ckpt[key].items()}
    if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return {_strip_prefix(k): v for k, v in ckpt.items()}
    raise KeyError(f"No encoder/predictor state in checkpoint keys={list(ckpt.keys())[:20]}")


def load_vjepa_checkpoint(
    encoder: nn.Module,
    path: str,
    *,
    load_pretrained: bool = True,
    predictor: Optional[nn.Module] = None,
    strict: bool = False,
) -> dict:
    """Load encoder weights when ``load_pretrained``; predictor stays random."""
    report = {"loaded": False, "encoder": None, "predictor": "from_scratch"}
    if not load_pretrained:
        return report
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"vjepa21 weights not found: {path}")

    state = torch.load(path, map_location="cpu", weights_only=False)
    enc_sd = _extract_state(state, ("ema_encoder", "target_encoder", "encoder"))
    model_sd = encoder.state_dict()
    filtered_sd = {}
    inflated_keys = []
    skipped_shape = []

    for k, v in enc_sd.items():
        if k not in model_sd:
            filtered_sd[k] = v
            continue
        target = model_sd[k]
        if hasattr(v, "shape") and tuple(v.shape) == tuple(target.shape):
            filtered_sd[k] = v
            continue
        inflated = inflate_param_if_needed(k, v, target)
        if inflated is not None and tuple(inflated.shape) == tuple(target.shape):
            filtered_sd[k] = inflated
            inflated_keys.append(f"{k}: ckpt {tuple(v.shape)} -> model {tuple(target.shape)}")
        else:
            skipped_shape.append(
                f"{k}: ckpt {tuple(v.shape)} -> model {tuple(target.shape)}"
            )

    enc_msg = encoder.load_state_dict(filtered_sd, strict=strict)
    report["encoder"] = {
        "missing": len(enc_msg.missing_keys),
        "unexpected": len(enc_msg.unexpected_keys),
        "inflated": len(inflated_keys),
        "skipped_shape": len(skipped_shape),
        "missing_sample": enc_msg.missing_keys[:8],
        "unexpected_sample": enc_msg.unexpected_keys[:8],
    }
    report["loaded"] = True
    if predictor is not None:
        report["predictor"] = "from_scratch"
    return report
