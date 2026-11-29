# World-R0 Encoder

Causal ViT-L video encoder for World-R0: **inference** (released EMA weights) and **training**.

![World-R0 encoder framework](../assets/framework.webp)

Released encoder checkpoints: [huggingface.co/koun123/World-R0](https://huggingface.co/koun123/World-R0) (`checkpoints/` / `encoder/`).

---

## Install

From the **World-R0 repo root**:

```bash
pip install -r world_r0/requirements.txt
```

Inference needs `torch`, `einops`, `timm`. Training also needs `pyyaml`, `transformers`, `decord` (already listed in `requirements.txt`).

Use a CUDA PyTorch build that works with your `timm` / `transformers` (e.g. torch 2.5 + cu121).

```bash
# optional: HF CLI for downloads
pip install -U "huggingface_hub[cli]"
```

---



## 1. Inference (released World-R0 encoder)



### Variants


| Variant    | Tubelet | Token shape (`T=16`, `256×256`) | Hugging Face file                  |
| ---------- | ------- | ------------------------------- | ---------------------------------- |
| `tubelet2` | 2       | `[B, 8, 256, 1024]`             | `encoder/world_r0_tubelet2_ema.pt` |
| `tubelet4` | 4       | `[B, 4, 256, 1024]`             | `encoder/world_r0_tubelet4_ema.pt` |


Both files store EMA student weights (`ema_encoder`).

### Download released checkpoints

```bash
# from World-R0 repo root
mkdir -p world_r0/checkpoints
huggingface-cli download koun123/World-R0 \
  encoder/world_r0_tubelet2_ema.pt \
  encoder/world_r0_tubelet4_ema.pt \
  --local-dir /tmp/world_r0_hf \
  --local-dir-use-symlinks False

# flatten into the default load path
cp /tmp/world_r0_hf/encoder/world_r0_tubelet2_ema.pt world_r0/checkpoints/
cp /tmp/world_r0_hf/encoder/world_r0_tubelet4_ema.pt world_r0/checkpoints/
```

Or pass any path via `ckpt_path=` when constructing `WorldR0Encoder`.

### Quick start

```python
import torch
from world_r0 import WorldR0Encoder

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = WorldR0Encoder(variant="tubelet2", device=device)
# optional: print(enc.ckpt_path)  # None means weights were not found / not loaded

video = torch.rand(1, 16, 3, 256, 256, device=device)  # RGB in [0, 1]
tokens = enc(video)  # [1, 8, 256, 1024]
print(tokens.shape)
```

Input: `[B, T, 3, H, W]`, `T=16`, `H=W=256`, values in `[0, 1]`.

---



## 2. Training

Train a **causal ViT-L** student (initialized from bidirectional V-JEPA 2.1 ViT-L) by distilling:

- **JEPA teacher**: frozen **bidirectional** ViT-G  (default weights **required**; missing file → `FileNotFoundError` at init)
- **DINO teacher**: frozen DINOv3-H+ (per-frame) 

### 2.1 Download pretrained models (for training)

Create a local weight directory (example):

```bash
mkdir -p world_r0/pretrained
cd world_r0/pretrained
```

**Student init (bi ViT-L, V-JEPA 2.1)** — Meta public file:

```bash
wget -c https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt
```

**JEPA teacher (bi ViT-g / giant, V-JEPA 2.1)** — required; missing file → `FileNotFoundError` at init:

```bash
wget -c https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt
```

**DINO teacher (DINOv3-H+)** — Hugging Face snapshot (directory must contain `config.json`):

```bash
huggingface-cli download facebook/dinov3-vith16plus-pretrain-lvd1689m \
  --local-dir ./dinov3-vith16plus-pretrain-lvd1689m \
  --local-dir-use-symlinks False
```

Point the YAML at these paths (absolute paths recommended):


| Config key                        | Example path                                                  |
| --------------------------------- | ------------------------------------------------------------- |
| `model.vjepa21_weights`           | `.../world_r0/pretrained/vjepa2_1_vitl_dist_vitG_384.pt`      |
| `model.jepa_teacher.weights_path` | `.../world_r0/pretrained/vjepa2_1_vitg_384.pt`                |
| `model.dino_teacher.ckpt_path`    | `.../world_r0/pretrained/dinov3-vith16plus-pretrain-lvd1689m` |




### 2.2 Prepare training data

The open trainer uses a **generic mp4 folder** (not the internal 240w multi-dataset mix).

**Requirements**

- Videos as `.mp4` (RGB). Decoder: `decord`.
- Each clip should have enough frames for a window of `num_frames` (default **16**). Shorter clips are padded by repeating the last frame.
- Geometry in config: resize + center-crop to **256×256**.

**Option A — flat / nested folder**

```text
/data/my_videos/
  clip_0001.mp4
  clip_0002.mp4
  subset_a/.../*.mp4   # rglob is used; nested dirs OK
```

Set in YAML:

```yaml
data:
  video_root: /data/my_videos
  index_path: null
  num_frames: 16
  image_height: 256
  image_width: 256
```

**Option B — index file** (one absolute or relative path per line)

```bash
find /data/my_videos -name '*.mp4' | sort > /data/my_videos_index.txt
```

```yaml
data:
  video_root: /data/my_videos   # still required by schema; index takes precedence for listing
  index_path: /data/my_videos_index.txt
```

Corrupt / unreadable mp4s **raise** at `__getitem__` (no silent random noise). Filter bad files before training if needed.

Any large video corpus in mp4 form works (Kinetics-style, web clips, etc.). Convert other containers with ffmpeg, e.g.:

```bash
ffmpeg -y -i input.mkv -c:v libx264 -an -pix_fmt yuv420p output.mp4
```



### 2.3 Edit the training config

```bash
cp world_r0/train/configs/train_dual_teacher.yaml \
   world_r0/train/configs/train_dual_teacher_local.yaml
# edit weight paths, data.video_root / index_path, checkpoint_dir, batch_size_per_gpu, ...

# or use the filled-in smoke config (UCF-101 + local InternVideo weights):
#   world_r0/train/configs/debug.yaml
```

Important fields:

- `training.checkpoint_dir` — where step ckpts + final `ema_encoder.pt` are written  
- `training.batch_size_per_gpu`, `train_steps`, `lr`, `mask_cfgs` — algorithm defaults match the dual-teacher recipe  
- `model.jepa_teacher` stays **bidirectional** (do not enable frame-causal on the teacher)



### 2.4 Launch training

From the **World-R0 repo root**, with `PYTHONPATH` including the repo:

**Single process (debug)**

```bash
cd /path/to/World-R0
export PYTHONPATH=.
python -m world_r0.train.train_loop \
  --config world_r0/train/configs/debug.yaml
```

**Single node, multi-GPU (**`torchrun`**)**

```bash
cd /path/to/World-R0
export PYTHONPATH=.
CONFIG=world_r0/train/configs/train_dual_teacher_local.yaml \
NPROC_PER_NODE=8 \
bash world_r0/train/launch_torchrun.sh
```

**Multi-node** — set env only (no hard-coded IPs in the script):

```bash
CONFIG=world_r0/train/configs/train_dual_teacher_local.yaml \
NNODES=2 \
NODE_RANK=0 \                 # 0 on master, 1 on worker, ...
NPROC_PER_NODE=8 \
MASTER_ADDR=<master_ip> \
MASTER_PORT=29500 \
bash world_r0/train/launch_torchrun.sh
```

Optional: `PYTHON=/path/to/your/python` if `python` on `PATH` is not the training env.

### 2.5 Use trained EMA weights

After training, `training.checkpoint_dir` contains:

- `step_XXXXXXXX.pt` — full train state (encoder / ema / predictor / heads / optim)
- `last.pt` — last full state
- `ema_encoder.pt` — slim `{"ema_encoder": ...}` for inference

```python
from world_r0 import WorldR0Encoder

enc = WorldR0Encoder(
    variant="tubelet2",
    ckpt_path="/path/to/checkpoint_dir/ema_encoder.pt",
    device="cuda",
)
```

---



## Layout

```text
world_r0/
├── encoder.py          # WorldR0Encoder (inference)
├── attention.py        # frame-causal RoPE
├── backbone/           # ViT student / JEPA teacher factories
├── predictor/          # VJEPA-style predictor (training)
├── checkpoints/        # place released EMA .pt here
├── pretrained/         # (suggested) V-JEPA / DINO weights for training
├── train/              # DualTeacherDistill + data + launch
│   ├── configs/train_dual_teacher.yaml
│   ├── configs/debug.yaml
│   └── launch_torchrun.sh
└── scripts/            # smoke / unit tests
```



## Tests (optional)

```bash
cd /path/to/World-R0
export PYTHONPATH=.
python -m world_r0.scripts.test_predictor_smoke
python -m world_r0.scripts.test_train_helpers
python -m world_r0.scripts.test_mp4_dataset
python -m world_r0.scripts.test_ema_export_roundtrip
```

