"""Dual-teacher K7 distill: causal ViT-L student, bi ViT-G + DINOv3-H teachers."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import torch
from einops import rearrange
from torch import nn

from world_r0.predictor import build_predictor
from world_r0.train.backbone_build import build_student_encoder
from world_r0.train.heads import ExpandUnpackHead, JepaHead, expand_tubelet_indices
from world_r0.train.load_pretrained import load_vjepa_checkpoint
from world_r0.train.losses import apply_masks, mask_distance_weights, norm_hier
from world_r0.train.mask import MultiBlockTubeMasker3D
from world_r0.train.pad import pad_first_frame
from world_r0.train.schedules import LambdaLinearWarmupHold
from world_r0.train.teachers.dino_h_k7 import (
    DINO_DIM,
    build_frozen_dino_h_teacher,
)
from world_r0.train.teachers.jepa_g_k7 import (
    DEFAULT_JEPA_G_WEIGHTS,
    JEPA_DIM,
    build_frozen_jepa_g_k7_teacher,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_DEFAULT_STUDENT = ""  # must be provided via config.model.vjepa21_weights
_DEFAULT_DINO_H = ""  # must be provided via config.model.dino_teacher.ckpt_path
class DualTeacherDistillModel(nn.Module):
    """Causal ViT-L (bi init) + shared predictor → JEPA-G-K7 / DINO-H-K7."""

    def __init__(self, config):
        super().__init__()
        mcfg = config.model
        tcfg = config.training

        self.image_height = int(mcfg.get("image_height", 256))
        self.image_width = int(mcfg.get("image_width", 256))
        self.patch_size = int(mcfg.get("patch_size", 16))
        self.tubelet_size = int(mcfg.get("tubelet_size", 2))
        self.num_frames_padded = int(mcfg.get("num_frames_padded", 16))
        self.frame_causal = bool(mcfg.get("frame_causal", True))
        self.ignore_padded_tubelet = bool(mcfg.get("ignore_padded_tubelet", False))

        self.H_p = self.image_height // self.patch_size
        self.W_p = self.image_width // self.patch_size
        self.T_tok = self.num_frames_padded // self.tubelet_size
        self.tokens_per_frame = self.H_p * self.W_p
        self.num_patches = self.T_tok * self.tokens_per_frame

        student_ckpt = mcfg.get("vjepa21_weights", _DEFAULT_STUDENT)
        load_pt = bool(mcfg.get("load_pretrained", True))
        use_ckpt = bool(tcfg.get("use_activation_checkpointing", True))
        self.n_levels = int(mcfg.get("n_output_distillation", 1))

        pred_depth = int(tcfg.get("pred_depth", 12))
        pred_dim = int(tcfg.get("pred_embed_dim", 384))
        pred_heads = int(tcfg.get("pred_num_heads", 12))
        mask_cfgs = tcfg.get("mask_cfgs", None)
        self.masker = MultiBlockTubeMasker3D(mask_cfgs=mask_cfgs)
        n_mask_tokens = max(len(self.masker.generators), 2)

        self.encoder = build_student_encoder(
            image_size=(self.image_height, self.image_width),
            num_frames=self.num_frames_padded,
            tubelet_size=self.tubelet_size,
            patch_size=self.patch_size,
            frame_causal=self.frame_causal,
            use_activation_checkpointing=use_ckpt,
            n_output_distillation=self.n_levels,
        )
        self.embed_dim = int(self.encoder.embed_dim)
        self.student_ckpt = str(student_ckpt)

        jtch = mcfg.get("jepa_teacher", mcfg.get("teacher", {}))
        self.jepa_teacher_tubelet = int(jtch.get("tubelet_size", 2))
        if self.tubelet_size % self.jepa_teacher_tubelet != 0:
            raise ValueError(
                f"student tubelet_size={self.tubelet_size} must be divisible by "
                f"jepa_teacher tubelet_size={self.jepa_teacher_tubelet}"
            )
        self.jepa_expand = self.tubelet_size // self.jepa_teacher_tubelet
        self.dino_expand = self.tubelet_size

        jepa_teacher, self.jepa_teacher_report = build_frozen_jepa_g_k7_teacher(
            weights_path=jtch.get("weights_path", DEFAULT_JEPA_G_WEIGHTS),
            image_height=self.image_height,
            image_width=self.image_width,
            patch_size=self.patch_size,
            tubelet_size=self.jepa_teacher_tubelet,
            num_frames_padded=self.num_frames_padded,
            dtype=str(jtch.get("dtype", "bf16")),
            k7_layers=jtch.get("k7_layers", None),
        )
        self._jepa_teacher = [jepa_teacher]
        self._jepa_dtype = next(jepa_teacher.parameters()).dtype
        self.jepa_embed_dim = int(jepa_teacher.embed_dim)

        dtch = mcfg.get("dino_teacher", {})
        dino_teacher, self.dino_teacher_report = build_frozen_dino_h_teacher(
            ckpt_path=dtch.get("ckpt_path", _DEFAULT_DINO_H),
            image_height=self.image_height,
            image_width=self.image_width,
            patch_size=self.patch_size,
            num_frames=self.num_frames_padded,
            frame_batch=int(dtch.get("frame_batch", 16)),
            dtype=str(dtch.get("dtype", "bf16")),
            k7_layers=dtch.get("k7_layers", None),
        )
        self._dino_teacher = [dino_teacher]
        self.dino_embed_dim = int(dino_teacher.embed_dim)
        if self.dino_embed_dim != DINO_DIM:
            raise ValueError(f"expected DINO D={DINO_DIM}, got {self.dino_embed_dim}")

        self.shared_pred_dim = int(mcfg.get("shared_pred_dim", self.embed_dim))
        self.predictor = build_predictor(
            img_size=(self.image_height, self.image_width),
            patch_size=self.patch_size,
            num_frames=self.num_frames_padded,
            tubelet_size=self.tubelet_size,
            embed_dim=self.embed_dim,
            pred_embed_dim=pred_dim,
            pred_depth=pred_depth,
            pred_num_heads=pred_heads,
            frame_causal=self.frame_causal,
            use_activation_checkpointing=use_ckpt,
            use_mask_tokens=True,
            num_mask_tokens=n_mask_tokens,
            return_all_tokens=bool(tcfg.get("predict_all", True)),
            teacher_embed_dim=self.shared_pred_dim,
            n_output_distillation=self.n_levels,
        )
        if self.jepa_expand == 1:
            self.jepa_head = JepaHead(self.shared_pred_dim, out_dim=JEPA_DIM)
        else:
            self.jepa_head = ExpandUnpackHead(
                self.shared_pred_dim, out_dim=JEPA_DIM, expand_factor=self.jepa_expand
            )
        self.dino_head = ExpandUnpackHead(
            self.shared_pred_dim,
            out_dim=self.dino_embed_dim,
            expand_factor=self.dino_expand,
        )

        load_vjepa_checkpoint(
            self.encoder,
            student_ckpt if load_pt else "",
            load_pretrained=load_pt,
            predictor=self.predictor,
            strict=False,
        )

        self.dead_norm_levels = [
            i
            for i, layer in enumerate(self.encoder.hierarchical_layers)
            if layer not in self.encoder.out_layers_distillation
        ]
        for i in self.dead_norm_levels:
            for p in self.encoder.norms_block[i].parameters():
                p.requires_grad_(False)

        self.ema_encoder = copy.deepcopy(self.encoder)
        for p in self.ema_encoder.parameters():
            p.requires_grad_(False)

        self.loss_exp = float(tcfg.get("loss_exp", 1.0))
        self.predict_all = bool(tcfg.get("predict_all", True))
        self.weight_distance_loss = bool(tcfg.get("weight_distance_loss", True))
        self.normalize_predictor = bool(tcfg.get("normalize_predictor", False))
        self.lambda_jepa = float(tcfg.get("lambda_jepa", 1.0))
        self.lambda_dino = float(tcfg.get("lambda_dino", 0.5))

        self.ema_start = float(tcfg.get("ema_momentum_start", 0.99925))
        self.ema_end = float(tcfg.get("ema_momentum_end", 0.99925))
        self.train_steps = int(tcfg.get("train_steps", 50_000))
        self.register_buffer("_ema_step", torch.tensor(0, dtype=torch.long))

        self._lambda_sched = LambdaLinearWarmupHold(
            lambda_value=float(tcfg.get("lambda_context", 0.5)),
            start_step=int(tcfg.get("lambda_warmup_start", 2_000)),
            end_step=int(tcfg.get("lambda_warmup_end", 8_000)),
            floor=float(tcfg.get("lambda_context_floor", 0.05)),
        )

        mean = torch.tensor(_IMAGENET_MEAN).view(1, 1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 1, 3, 1, 1)
        self.register_buffer("_img_mean", mean, persistent=False)
        self.register_buffer("_img_std", std, persistent=False)

    @property
    def jepa_teacher(self) -> nn.Module:
        return self._jepa_teacher[0]

    @property
    def dino_teacher(self) -> nn.Module:
        return self._dino_teacher[0]

    def _apply(self, *args, **kwargs):
        out = super()._apply(*args, **kwargs)
        self._jepa_teacher[0]._apply(*args, **kwargs)
        self._dino_teacher[0]._apply(*args, **kwargs)
        return out

    def _get_ema_momentum(self) -> float:
        progress = min(self._ema_step.item() / max(self.train_steps, 1), 1.0)
        return self.ema_start + (self.ema_end - self.ema_start) * progress

    @torch.no_grad()
    def _ema_update(self):
        m = self._get_ema_momentum()
        for p_q, p_k in zip(self.encoder.parameters(), self.ema_encoder.parameters()):
            p_k.data.mul_(m).add_(p_q.data, alpha=1.0 - m)
        for b_q, b_k in zip(self.encoder.buffers(), self.ema_encoder.buffers()):
            b_k.data.copy_(b_q.data)

    def ema_update_after_step(self):
        self._ema_update()
        self._ema_step += 1

    def _normalize_rgb(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self._img_mean.to(dtype=images.dtype)) / self._img_std.to(
            dtype=images.dtype
        )

    def _to_bcthw(self, images_btchw: torch.Tensor) -> torch.Tensor:
        return rearrange(images_btchw, "b t c h w -> b c t h w")

    def _prep_video(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = int(images.shape[1])
        if t == self.num_frames_padded:
            video = images
        elif t == self.num_frames_padded - 1:
            video = pad_first_frame(images)
        else:
            raise ValueError(
                f"expected T={self.num_frames_padded} or "
                f"{self.num_frames_padded - 1} (then pad), got {t}"
            )
        frames_norm = self._normalize_rgb(video)
        return self._to_bcthw(frames_norm), frames_norm

    def _filter_padded_tubelet(self, idx: torch.Tensor) -> torch.Tensor:
        if not self.ignore_padded_tubelet:
            return idx
        if idx.ndim == 1:
            return idx[idx >= self.tokens_per_frame]
        keep = idx >= self.tokens_per_frame
        n = int(keep.sum(dim=1).min().item())
        return torch.stack([idx[b][keep[b]][:n] for b in range(idx.shape[0])], dim=0)

    def _branch_losses(
        self,
        *,
        pred: torch.Tensor,
        context: torch.Tensor | None,
        h: torch.Tensor,
        idx_mask_gather: torch.Tensor,
        idx_keep_gather: torch.Tensor,
        distance_w_keep: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        h_mask = apply_masks(h, idx_mask_gather)
        loss_pred = torch.mean(torch.abs(pred - h_mask) ** self.loss_exp) / self.loss_exp
        has_ctx = bool(self.predict_all and context is not None)
        if not has_ctx:
            return loss_pred, pred.new_zeros(()), False
        h_ctx = apply_masks(h, idx_keep_gather)
        if self.weight_distance_loss and distance_w_keep is not None:
            loss_n = torch.abs(context - h_ctx) ** self.loss_exp * distance_w_keep
            loss_ctx = torch.mean(loss_n) / self.loss_exp
        else:
            loss_ctx = (
                torch.mean(torch.abs(context - h_ctx) ** self.loss_exp) / self.loss_exp
            )
        return loss_pred, loss_ctx, True

    def forward(self, batch: dict) -> SimpleNamespace:
        images = batch["image"]
        b = images.shape[0]
        device = images.device

        x, frames_norm = self._prep_video(images)
        pairs = self.masker(
            self.T_tok,
            self.H_p,
            self.W_p,
            batch_size=b,
            device=device,
            independent_batch=False,
        )

        with torch.no_grad():
            h_jepa = self._jepa_teacher[0](
                x.to(dtype=self._jepa_dtype), masks=None, training=True
            )
            h_jepa = norm_hier(h_jepa.to(dtype=x.dtype), self.jepa_embed_dim)
            h_dino = self._dino_teacher[0](frames_norm)
            h_dino = norm_hier(h_dino.to(dtype=x.dtype), self.dino_embed_dim)

        loss_j_pred = images.new_zeros(())
        loss_j_ctx = images.new_zeros(())
        loss_d_pred = images.new_zeros(())
        loss_d_ctx = images.new_zeros(())
        n_pred = 0
        n_ctx = 0
        n_vis_total = 0.0

        for mi, (idx_keep, idx_mask) in enumerate(pairs):
            if idx_keep.ndim == 1:
                idx_keep = idx_keep.unsqueeze(0).expand(b, -1)
                idx_mask = idx_mask.unsqueeze(0).expand(b, -1)
            idx_keep = self._filter_padded_tubelet(idx_keep)
            idx_mask = self._filter_padded_tubelet(idx_mask)

            z = self.encoder(x, masks=[idx_keep], training=True)
            z_pred, z_context = self.predictor(
                z, [idx_keep], [idx_mask], mask_index=mi, mod="video"
            )

            if self.normalize_predictor:
                z_pred = norm_hier(z_pred, self.shared_pred_dim)
                if self.predict_all and z_context is not None:
                    z_context = norm_hier(z_context, self.shared_pred_dim)

            p_j = self.jepa_head(z_pred)
            p_d = self.dino_head(z_pred)
            c_j = self.jepa_head(z_context) if z_context is not None else None
            c_d = self.dino_head(z_context) if z_context is not None else None

            idx_mask_j = expand_tubelet_indices(
                idx_mask, self.tokens_per_frame, expand_factor=self.jepa_expand
            )
            idx_keep_j = expand_tubelet_indices(
                idx_keep, self.tokens_per_frame, expand_factor=self.jepa_expand
            )
            idx_mask_d = expand_tubelet_indices(
                idx_mask, self.tokens_per_frame, expand_factor=self.dino_expand
            )
            idx_keep_d = expand_tubelet_indices(
                idx_keep, self.tokens_per_frame, expand_factor=self.dino_expand
            )

            dist_w_j = None
            dist_w_d = None
            if self.weight_distance_loss and self.predict_all and z_context is not None:
                d = mask_distance_weights(idx_mask, idx_keep, self.H_p, self.W_p)
                dist_w = (1.0 / d).unsqueeze(-1)
                dist_w_j = dist_w.repeat_interleave(self.jepa_expand, dim=1)
                dist_w_d = dist_w.repeat_interleave(self.dino_expand, dim=1)

            lj_p, lj_c, has_ctx = self._branch_losses(
                pred=p_j,
                context=c_j,
                h=h_jepa,
                idx_mask_gather=idx_mask_j,
                idx_keep_gather=idx_keep_j,
                distance_w_keep=dist_w_j,
            )
            ld_p, ld_c, _ = self._branch_losses(
                pred=p_d,
                context=c_d,
                h=h_dino,
                idx_mask_gather=idx_mask_d,
                idx_keep_gather=idx_keep_d,
                distance_w_keep=dist_w_d,
            )

            loss_j_pred = loss_j_pred + lj_p
            loss_d_pred = loss_d_pred + ld_p
            n_pred += 1
            n_vis_total += float(idx_keep.shape[-1])
            if has_ctx:
                loss_j_ctx = loss_j_ctx + lj_c
                loss_d_ctx = loss_d_ctx + ld_c
                n_ctx += 1

        loss_j_pred = loss_j_pred / max(n_pred, 1)
        loss_d_pred = loss_d_pred / max(n_pred, 1)
        lam = 0.0
        if n_ctx > 0:
            loss_j_ctx = loss_j_ctx / n_ctx
            loss_d_ctx = loss_d_ctx / n_ctx
            lam = self._lambda_sched.value(int(self._ema_step.item()))
        else:
            loss_j_ctx = images.new_zeros(())
            loss_d_ctx = images.new_zeros(())

        loss_jepa = loss_j_pred + lam * loss_j_ctx
        loss_dino = loss_d_pred + lam * loss_d_ctx
        loss = self.lambda_jepa * loss_jepa + self.lambda_dino * loss_dino

        metrics = SimpleNamespace(
            loss=loss,
            loss_jepa=loss_jepa.detach(),
            loss_dino=loss_dino.detach(),
            loss_jepa_pred=loss_j_pred.detach(),
            loss_jepa_ctx=loss_j_ctx.detach(),
            loss_dino_pred=loss_d_pred.detach(),
            loss_dino_ctx=loss_d_ctx.detach(),
            lambda_context=torch.tensor(lam, device=device),
            ema_momentum=torch.tensor(self._get_ema_momentum(), device=device),
            n_visible=torch.tensor(n_vis_total / max(n_pred, 1), device=device),
        )
        return SimpleNamespace(loss_metrics=metrics)
