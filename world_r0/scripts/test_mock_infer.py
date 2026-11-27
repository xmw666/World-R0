#!/usr/bin/env python3
""" Inference smoke test for World-R0 encoders."""

from __future__ import annotations

import argparse
import os
import sys

import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from world_r0.encoder import WorldR0Encoder, VARIANTS  # noqa: E402


def run_variant(variant: str, device: torch.device, batch_size: int = 2) -> None:
    cfg = VARIANTS[variant]
    ckpt = cfg["default_ckpt"]
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(
            f"missing checkpoint for {variant}: {ckpt}\n"
            "Run: python -m world_r0.scripts.export_ema_ckpt"
        )

    print(f"\n=== variant={variant} device={device} ===")
    enc = WorldR0Encoder(variant=variant, ckpt_path=ckpt, device=device)
    video = torch.rand(batch_size, 16, 3, 256, 256, device=device)
    out = enc(video)
    expect = enc.expected_output_shape(batch_size)
    print(f"input.shape  = {tuple(video.shape)}")
    print(f"output.shape = {tuple(out.shape)}")
    print(f"expect.shape = {expect}")
    print(f"dtype={out.dtype} device={out.device}")
    if tuple(out.shape) != expect:
        raise AssertionError(f"shape mismatch: got {tuple(out.shape)} expect {expect}")
    print("OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=["tubelet2", "tubelet4", "all"],
        default="all",
    )
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    if args.cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")

    variants = ["tubelet2", "tubelet4"] if args.variant == "all" else [args.variant]
    for v in variants:
        run_variant(v, device=device, batch_size=args.batch_size)
    print("\nAll variants passed.")


if __name__ == "__main__":
    main()
