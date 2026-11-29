"""Slim DDP training entry for DualTeacherDistillModel."""

from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from world_r0.train.checkpoint import load_checkpoint, save_checkpoint
from world_r0.train.config_util import to_attr
from world_r0.train.data import Mp4FolderDataset
from world_r0.train.model import DualTeacherDistillModel


def _is_main() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def _setup_distributed() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, world, device


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    progress = (step - warmup) / float(max(total - warmup, 1))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def main(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = to_attr(yaml.safe_load(f))

    rank, world, device = _setup_distributed()
    tcfg = cfg.training
    seed = int(tcfg.get("seed", 3407)) + rank
    random.seed(seed)
    torch.manual_seed(seed)

    dataset = Mp4FolderDataset(cfg)
    if len(dataset) == 0:
        raise RuntimeError("empty dataset")
    sampler = DistributedSampler(dataset, shuffle=True) if world > 1 else None
    num_workers = int(tcfg.get("num_workers", 4))
    loader = DataLoader(
        dataset,
        batch_size=int(tcfg.get("batch_size_per_gpu", 1)),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )

    model = DualTeacherDistillModel(cfg).to(device)
    if world > 1:
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=bool(tcfg.get("ddp_find_unused_parameters", True)),
        )

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(
        params,
        lr=float(tcfg.get("lr", 6e-4)),
        betas=(float(tcfg.get("beta1", 0.9)), float(tcfg.get("beta2", 0.95))),
        weight_decay=float(tcfg.get("weight_decay", 0.05)),
    )

    ckpt_dir = Path(tcfg.get("checkpoint_dir", "./world_r0_train_ckpts"))
    if _is_main():
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    resume = tcfg.get("resume", None)
    if resume and os.path.isfile(str(resume)):
        start_step = load_checkpoint(str(resume), model, optim)

    train_steps = int(tcfg.get("train_steps", 200000))
    warmup = int(tcfg.get("warmup", 8000))
    base_lr = float(tcfg.get("lr", 6e-4))
    print_every = int(tcfg.get("print_every", 10))
    ckpt_every = int(tcfg.get("checkpoint_every", 5000))
    use_amp = bool(tcfg.get("use_amp", True))
    amp_dtype = torch.bfloat16 if str(tcfg.get("amp_dtype", "bf16")) == "bf16" else torch.float16
    grad_clip = float(tcfg.get("grad_clip_norm", 5.0))

    step = start_step
    raw = model.module if hasattr(model, "module") else model
    data_iter = iter(loader)

    while step < train_steps:
        if sampler is not None:
            sampler.set_epoch(step)
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        lr = _cosine_lr(step, train_steps, base_lr, warmup)
        for pg in optim.param_groups:
            pg["lr"] = lr

        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            out = model(batch)
            loss = out.loss_metrics.loss
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optim.step()
        raw.ema_update_after_step()

        if _is_main() and step % print_every == 0:
            m = out.loss_metrics
            print(
                f"step={step} loss={float(m.loss):.4f} "
                f"jepa={float(m.loss_jepa):.4f} dino={float(m.loss_dino):.4f} lr={lr:.2e}",
                flush=True,
            )
        if _is_main() and ckpt_every > 0 and step > 0 and step % ckpt_every == 0:
            save_checkpoint(
                str(ckpt_dir / f"step_{step:08d}.pt"),
                model=model,
                optimizer=optim,
                step=step,
            )
        step += 1

    if _is_main():
        save_checkpoint(str(ckpt_dir / "last.pt"), model=model, optimizer=optim, step=step)
        # slim EMA export for WorldR0Encoder
        torch.save({"ema_encoder": raw.ema_encoder.state_dict()}, str(ckpt_dir / "ema_encoder.pt"))

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
