"""Generic mp4-folder dataset for World-R0 encoder training."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset


def _resize_cover_crop(frames_thwc: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    import torch.nn.functional as F

    n, h, w, c = frames_thwc.shape
    scale = max(target_w / w, target_h / h)
    rw, rh = int(round(w * scale)), int(round(h * scale))
    frames = frames_thwc.permute(0, 3, 1, 2).float()
    frames = F.interpolate(frames, size=(rh, rw), mode="bilinear", align_corners=False)
    start_w = (rw - target_w) // 2
    start_h = (rh - target_h) // 2
    frames = frames[:, :, start_h : start_h + target_h, start_w : start_w + target_w]
    return frames  # N,C,H,W


def _list_mp4s(video_dir: str) -> list[str]:
    root = Path(video_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"[Mp4Folder] video_root is not a directory: {video_dir}")
    paths = sorted(str(p) for p in root.rglob("*.mp4"))
    if not paths:
        raise FileNotFoundError(f"[Mp4Folder] no *.mp4 found under {video_dir}")
    return paths


class Mp4FolderDataset(TorchDataset):
    """Consecutive ``num_frames`` from mp4 files under ``data.video_root``."""

    def __init__(self, config):
        d = config.data
        self.num_frames = int(d.num_frames)
        self.frame_stride = int(d.get("frame_stride", 1))
        if self.frame_stride != 1:
            raise ValueError("only frame_stride=1 is supported")
        self.target_h = int(d.image_height)
        self.target_w = int(d.image_width)

        index_path = d.get("index_path", None) or d.get("filtered_index_path", None)
        if index_path:
            index_path = str(index_path)
            if not os.path.isfile(index_path):
                raise FileNotFoundError(f"[Mp4Folder] index_path not found: {index_path}")
            with open(index_path, "r", encoding="utf-8") as f:
                self.video_paths = [ln.strip() for ln in f if ln.strip()]
            if not self.video_paths:
                raise ValueError(f"[Mp4Folder] empty index: {index_path}")
            return

        video_root = d.get("video_root", None) or d.get("video_dir", None)
        if not video_root:
            raise ValueError("[Mp4Folder] need data.video_root or data.index_path")
        self.video_paths = _list_mp4s(str(video_root))

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, index: int) -> dict:
        path = self.video_paths[index % len(self.video_paths)]
        import decord

        decord.bridge.set_bridge("torch")
        vr = decord.VideoReader(path)
        total = len(vr)
        need = self.num_frames * self.frame_stride
        if total < need:
            idxs = list(range(total)) + [total - 1] * (need - total)
        else:
            start = random.randint(0, total - need)
            idxs = list(range(start, start + need, self.frame_stride))
        frames = vr.get_batch(idxs)  # T,H,W,C uint8
        frames = _resize_cover_crop(frames, self.target_h, self.target_w)
        video = (frames / 255.0).contiguous()  # T,C,H,W
        return {"image": video, "path": path}
