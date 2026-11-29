"""Checkpoint save/load helpers."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    payload: Dict[str, Any] = {
        "step": int(step),
        "encoder": raw.encoder.state_dict(),
        "ema_encoder": raw.ema_encoder.state_dict(),
        "predictor": raw.predictor.state_dict(),
        "jepa_head": raw.jepa_head.state_dict(),
        "dino_head": raw.dino_head.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> int:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    raw = model.module if hasattr(model, "module") else model
    if "ema_encoder" in obj:
        raw.ema_encoder.load_state_dict(obj["ema_encoder"], strict=False)
    if "encoder" in obj:
        raw.encoder.load_state_dict(obj["encoder"], strict=False)
    if "predictor" in obj and hasattr(raw, "predictor"):
        raw.predictor.load_state_dict(obj["predictor"], strict=False)
    if optimizer is not None and "optimizer" in obj:
        optimizer.load_state_dict(obj["optimizer"])
    return int(obj.get("step", 0))
