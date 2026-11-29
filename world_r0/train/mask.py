"""Multiblock 3D tube masker on (T, H, W) tubelet grid."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch


def _default_mask_cfgs():
    return [
        {
            "aspect_ratio": [0.75, 1.5],
            "num_blocks": 8,
            "spatial_scale": [0.15, 0.15],
            "temporal_scale": [1.0, 1.0],
        },
        {
            "aspect_ratio": [0.75, 1.5],
            "num_blocks": 2,
            "spatial_scale": [0.7, 0.7],
            "temporal_scale": [1.0, 1.0],
        },
    ]


class _OneMultiBlockTube3D:
    def __init__(
        self,
        spatial_scale: Sequence[float] = (0.15, 0.15),
        temporal_scale: Sequence[float] = (1.0, 1.0),
        aspect_ratio: Sequence[float] = (0.75, 1.5),
        num_blocks: int = 8,
        max_tries: int = 50,
    ):
        self.spatial_scale = (float(spatial_scale[0]), float(spatial_scale[1]))
        self.temporal_scale = (float(temporal_scale[0]), float(temporal_scale[1]))
        self.aspect_ratio = (float(aspect_ratio[0]), float(aspect_ratio[1]))
        self.num_blocks = int(num_blocks)
        self.max_tries = max_tries

    def _sample_block_thw(self, T: int, H: int, W: int) -> Tuple[int, int, int]:
        min_t, max_t = self.temporal_scale
        t_scale = min_t + torch.rand(1).item() * (max_t - min_t)
        t = max(1, int(T * t_scale))
        min_s, max_s = self.spatial_scale
        s_scale = min_s + torch.rand(1).item() * (max_s - min_s)
        spatial_num = int(H * W * s_scale)
        min_ar, max_ar = self.aspect_ratio
        aspect = min_ar + torch.rand(1).item() * (max_ar - min_ar)
        h = int(round(math.sqrt(max(spatial_num, 1) * aspect)))
        w = int(round(math.sqrt(max(spatial_num, 1) / aspect)))
        h = min(max(h, 1), H)
        w = min(max(w, 1), W)
        return t, h, w

    def _sample_one(self, T: int, H: int, W: int, t: int, h: int, w: int, device=None):
        for _ in range(self.max_tries):
            mask_e = torch.ones(T, H, W, dtype=torch.int32)
            for _b in range(self.num_blocks):
                start = int(torch.randint(0, T - t + 1, (1,)).item())
                top = int(torch.randint(0, H - h + 1, (1,)).item())
                left = int(torch.randint(0, W - w + 1, (1,)).item())
                mask_e[start : start + t, top : top + h, left : left + w] = 0
            flat = mask_e.flatten()
            idx_mask = (flat == 0).nonzero(as_tuple=True)[0]
            idx_keep = (flat == 1).nonzero(as_tuple=True)[0]
            if idx_keep.numel() > 0 and idx_mask.numel() > 0:
                if device is not None:
                    idx_mask = idx_mask.to(device)
                    idx_keep = idx_keep.to(device)
                return idx_keep, idx_mask
        n = T * H * W
        n_mask = max(1, n // 2)
        flat = torch.zeros(n, dtype=torch.bool)
        flat[:n_mask] = True
        idx_mask = flat.nonzero(as_tuple=True)[0]
        idx_keep = (~flat).nonzero(as_tuple=True)[0]
        if device is not None:
            idx_mask = idx_mask.to(device)
            idx_keep = idx_keep.to(device)
        return idx_keep, idx_mask

    def __call__(
        self,
        T: int,
        H: int,
        W: int,
        batch_size: int = 1,
        device=None,
        independent_batch: bool = False,
    ):
        t, h, w = self._sample_block_thw(T, H, W)
        if independent_batch and batch_size > 1:
            keep_list, mask_list = [], []
            for _ in range(batch_size):
                ik, im = self._sample_one(T, H, W, t, h, w, device=device)
                keep_list.append(ik)
                mask_list.append(im)
            min_k = min(v.numel() for v in keep_list)
            min_m = min(v.numel() for v in mask_list)
            idx_keep = torch.stack([v[:min_k] for v in keep_list])
            idx_mask = torch.stack([v[:min_m] for v in mask_list])
            return idx_keep, idx_mask
        idx_keep, idx_mask = self._sample_one(T, H, W, t, h, w, device=device)
        if batch_size == 1:
            return idx_keep, idx_mask
        return (
            idx_keep.unsqueeze(0).expand(batch_size, -1).contiguous(),
            idx_mask.unsqueeze(0).expand(batch_size, -1).contiguous(),
        )


class MultiBlockTubeMasker3D:
    def __init__(self, mask_cfgs: List[dict] | None = None):
        if mask_cfgs is None:
            mask_cfgs = _default_mask_cfgs()
        self.generators = [
            _OneMultiBlockTube3D(
                spatial_scale=cfg.get("spatial_scale", [0.15, 0.15]),
                temporal_scale=cfg.get("temporal_scale", [1.0, 1.0]),
                aspect_ratio=cfg.get("aspect_ratio", [0.75, 1.5]),
                num_blocks=cfg.get("num_blocks", 8),
            )
            for cfg in mask_cfgs
        ]

    def __call__(
        self,
        T: int,
        H: int,
        W: int,
        batch_size: int = 1,
        device=None,
        independent_batch: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        return [
            g(T, H, W, batch_size=batch_size, device=device, independent_batch=independent_batch)
            for g in self.generators
        ]
