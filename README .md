<h1 align="center">World-R0: A Unified Representation for World Modeling</h1>

<p align="center">
  <strong>Yifeng Shi<sup>*,&dagger;</sup>, Mingwei Xing<sup>*</sup>, Xinliang Wang<sup>*</sup>, Jinrang Jia, Zhenjia Li</strong>
</p>

<p align="center">
  <strong>Ke Holdings Inc.</strong>
</p>

<p align="center">
  <sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.37003"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.37003-b31b1b.svg"></a>
  <a href="https://xmw666.github.io/world-r0-pages/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-2f80ed.svg"></a>
  <a href="https://huggingface.co/koun123/World-R0"><img alt="Model" src="https://img.shields.io/badge/Model-HuggingFace-f97316.svg"></a>
</p>

World-R0 is a general-purpose world representation that supports causal updates and can serve as a unified interface across different world models.

![World-R0 overview](assets/hero-4k.webp)

## Repository Layout

```text
World-R0/
├── assets/                # figures and other media used by READMEs
├── world_r0/              # ✅ Encoder inference  |  ✅ Encoder training
├── video_generation/      # 🚧 Video reconstruction & generation
├── 3dgs_generation/       # 🚧 3D scene generation 
└── action_generation/     # 🚧 Action generation 
```



## Release Plan

- [x] World-R0 Encoder weights (`tubelet2` / `tubelet4` EMA) and inference scripts under `world_r0/`
- [x] World-R0 Encoder training code (`world_r0/train/`, dual-teacher distill)
- [ ] Video reconstruction & generation: weights, training and inference scripts
- [ ] Action model scaffold: 2-stage train + infer under `action_generation/`
- [ ] 3DGS generation scaffold under `3dgs_generation/`



## Checkpoints

Download released checkpoints from [koun123/World-R0](https://huggingface.co/koun123/World-R0) and place encoder weights under `world_r0/checkpoints/` (or pass `ckpt_path` when loading).


| Component                     | Hugging Face path                  | Default local path                              |
| ----------------------------- | ---------------------------------- | ----------------------------------------------- |
| World-R0 Encoder (`tubelet2`) | `encoder/world_r0_tubelet2_ema.pt` | `world_r0/checkpoints/world_r0_tubelet2_ema.pt` |
| World-R0 Encoder (`tubelet4`) | `encoder/world_r0_tubelet4_ema.pt` | `world_r0/checkpoints/world_r0_tubelet4_ema.pt` |


```bash
huggingface-cli download koun123/World-R0 \
  encoder/world_r0_tubelet2_ema.pt \
  encoder/world_r0_tubelet4_ema.pt \
  --local-dir world_r0/checkpoints \
  --local-dir-use-symlinks False
```



## Quick Start (Encoder)

Encoder inference lives under `world_r0/`. Full details: `[world_r0/README.md](world_r0/README.md)`.

```python
import torch
from world_r0 import WorldR0Encoder

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = WorldR0Encoder(variant="tubelet2", device=device)

video = torch.rand(1, 16, 3, 256, 256, device=device)  # RGB in [0, 1]
tokens = enc(video)  # [1, 8, 256, 1024]
print(tokens.shape)
```


| Variant    | Tubelet | Token shape (`T=16`, `256×256`) |
| ---------- | ------- | ------------------------------- |
| `tubelet2` | 2       | `[B, 8, 256, 1024]`             |
| `tubelet4` | 4       | `[B, 4, 256, 1024]`             |


Input layout: `[B, T, 3, H, W]` with `T=16`, `H=W=256`, values in `[0, 1]` (ImageNet normalize is applied inside the encoder).

## Citation

```bibtex
@misc{shi2026worldr0unifiedrepresentationworld,
  title={World-R0: A Unified Representation for World Modeling},
  author={Yifeng Shi and Mingwei Xing and Xinliang Wang and Jinrang Jia and Zhenjia Li},
  year={2026},
  eprint={2611.37003},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.37003}
}
```



## License

This project is intended to be released under the Apache 2.0 License. Third-party code kept in this repository retains its original license notices.

## Acknowledgements

We thank the authors of the following projects for their open-source contributions:

- [RAEv2](https://github.com/nanovisionx/RAEv2)
- [V-RAE](https://github.com/V-RAE/V-RAE)
- [V-JEPA 2](https://github.com/facebookresearch/vjepa2)
- [V-JEPA Policy](https://github.com/breez3young/VJEPA-Policy)
- [YoNoSplat](https://github.com/cvg/YoNoSplat)

