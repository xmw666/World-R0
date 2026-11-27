# World-R0 Encoder (Inference)

Standalone causal ViT-L video encoder for World-R0.

<p align="center">
  <img src="../assets/framework.webp" alt="World-R0 encoder framework" width="100%"/>
</p>

Checkpoints are hosted under the `checkpoints/` directory of [huggingface.co/koun123/World-R0](https://huggingface.co/koun123/World-R0).

## Variants

| Variant | Tubelet | Token shape (`T=16`, `256×256`) | Hugging Face path |
| --- | ---: | --- | --- |
| `tubelet2` | 2 | `[B, 8, 256, 1024]` | `encoder/world_r0_tubelet2_ema.pt` |
| `tubelet4` | 4 | `[B, 4, 256, 1024]` | `encoder/world_r0_tubelet4_ema.pt` |

Both checkpoints contain EMA student weights only (`ema_encoder`).

## Install

```bash
# from the World-R0 repo root
pip install -r world_r0/requirements.txt
pip install huggingface_hub
```

## Download checkpoints

```bash
huggingface-cli download koun123/World-R0 \
  encoder/world_r0_tubelet2_ema.pt \
  encoder/world_r0_tubelet4_ema.pt \
  --local-dir world_r0/checkpoints \
  --local-dir-use-symlinks False
```

Place the downloaded files under `world_r0/checkpoints/`, or pass a path via `ckpt_path` when loading.

## Quick start

```python
import torch
from world_r0 import WorldR0Encoder

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = WorldR0Encoder(variant="tubelet2", device=device)

video = torch.rand(1, 16, 3, 256, 256, device=device)  # RGB in [0, 1]
tokens = enc(video)  # [1, 8, 256, 1024]
print(tokens.shape)
```

Input layout: `[B, T, 3, H, W]` with `T=16`, `H=W=256`, values in `[0, 1]` .