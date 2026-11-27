"""Tubelet-frame causal attention mask + RoPEAttention install helper."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Dense-path mask depends only on (L, tokens_per_frame, device, dtype); reuse across blocks.
_DENSE_CAUSAL_MASK_CACHE: dict[tuple, torch.Tensor] = {}


def build_tubelet_frame_causal_attn_mask(
    abs_ids: torch.Tensor,
    tokens_per_frame: int,
) -> torch.Tensor:
    """Additive SDPA mask: query at tubelet t may attend keys with t' ≤ t.

    Args:
        abs_ids: absolute token indices ``[B, L]`` (dense arange or gathered).
        tokens_per_frame: ``H_p * W_p``.

    Returns:
        ``[B, 1, L, L]`` with ``0`` allow / ``-inf`` block.
    """
    if abs_ids.ndim != 2:
        raise ValueError(f"abs_ids must be [B,L], got {tuple(abs_ids.shape)}")
    if tokens_per_frame <= 0:
        raise ValueError("tokens_per_frame must be positive")
    frame = abs_ids // int(tokens_per_frame)  # [B, L]
    allow = frame.unsqueeze(-1) >= frame.unsqueeze(-2)  # [B, L, L]
    mask = torch.zeros(
        abs_ids.shape[0],
        1,
        abs_ids.shape[1],
        abs_ids.shape[1],
        device=abs_ids.device,
        dtype=torch.float32,
    )
    mask = mask.masked_fill(~allow.unsqueeze(1), float("-inf"))
    return mask


def _get_dense_frame_causal_mask(
    length: int,
    tokens_per_frame: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Cached ``[1,1,L,L]`` mask for contiguous tubelet tokens (probe dense path)."""
    key = (int(length), int(tokens_per_frame), str(device), dtype)
    cached = _DENSE_CAUSAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    frame = torch.arange(length, device=device) // int(tokens_per_frame)
    allow = frame.unsqueeze(1) >= frame.unsqueeze(0)  # [L, L]
    mask = torch.zeros(1, 1, length, length, device=device, dtype=dtype)
    mask.masked_fill_(~allow.view(1, 1, length, length), float("-inf"))
    _DENSE_CAUSAL_MASK_CACHE[key] = mask
    return mask


def install_frame_causal_rope(
    root: torch.nn.Module,
    *,
    h_patches: int,
    w_patches: int,
) -> None:
    """Monkey-patch every ``RoPEAttention`` under ``root`` for frame-causal SDPA.

    Also forces nonsquare ``(H_p, W_p)`` for RoPE position decode (predictor
    blocks do not pass H/W by default).
    """
    tokens_per_frame = int(h_patches * w_patches)

    for module in root.modules():
        if module.__class__.__name__ != "RoPEAttention":
            continue
        if getattr(module, "_frame_causal_installed", False):
            continue
        module._force_hw = (int(h_patches), int(w_patches))
        module.frame_causal = True
        module._tokens_per_frame = tokens_per_frame
        module._orig_forward = module.forward

        def _forward(
            self,
            x,
            mask=None,
            T=None,
            H_patches=None,
            W_patches=None,
            return_attn=False,
        ):
            B, N, C = x.size()
            N_ctx = N - self.n_registers

            qkv = (
                self.qkv(x)
                .unflatten(-1, (3, self.num_heads, -1))
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]

            # Prefer H/W from forward (supports non-train resolutions, e.g. 224); else _force_hw.
            if H_patches is None or W_patches is None:
                H_patches, W_patches = self._force_hw
            tokens_per_frame = int(H_patches) * int(W_patches)

            # RoPE pos must broadcast with q/k [B, heads, N, D]:
            #   - masked: [B, heads, N] (same as official RoPEAttention)
            #   - dense:  1D [N] (do not use [B, N]; with B>1 it conflicts with heads on dim1)
            dense_ids = None
            if mask is not None:
                abs_ids = mask  # [B, N] or [N] broadcast
                if abs_ids.ndim == 1:
                    abs_ids = abs_ids.unsqueeze(0).expand(B, -1)
                rope_mask = abs_ids.unsqueeze(1).repeat(1, self.num_heads, 1)
                d_mask, h_mask, w_mask = self.separate_positions(
                    rope_mask, H_patches, W_patches
                )
            else:
                dense_ids = torch.arange(
                    int(T * H_patches * W_patches)
                    if T is not None
                    else N_ctx,
                    device=x.device,
                )
                if dense_ids.numel() != N_ctx:
                    dense_ids = torch.arange(N_ctx, device=x.device)
                abs_ids = dense_ids.unsqueeze(0).expand(B, -1)
                d_mask, h_mask, w_mask = self.separate_positions(
                    dense_ids, H_patches, W_patches
                )

            if self.interpolate_rope:
                h_mask = h_mask * (self.pretrained_grid_size - 1) / (H_patches - 1)
                w_mask = w_mask * (self.pretrained_grid_size - 1) / (W_patches - 1)

            from world_r0.backbone.modules import rotate_queries_or_keys

            s = 0
            qd = rotate_queries_or_keys(
                q[..., s : s + self.d_dim],
                pos=d_mask,
                n_registers=self.n_registers,
                has_cls_first=self.has_cls_first,
            )
            kd = rotate_queries_or_keys(
                k[..., s : s + self.d_dim],
                pos=d_mask,
                n_registers=self.n_registers,
                has_cls_first=self.has_cls_first,
            )
            s += self.d_dim
            qh = rotate_queries_or_keys(
                q[..., s : s + self.h_dim],
                pos=h_mask,
                n_registers=self.n_registers,
                has_cls_first=self.has_cls_first,
            )
            kh = rotate_queries_or_keys(
                k[..., s : s + self.h_dim],
                pos=h_mask,
                n_registers=self.n_registers,
                has_cls_first=self.has_cls_first,
            )
            s += self.h_dim
            qw = rotate_queries_or_keys(
                q[..., s : s + self.w_dim],
                pos=w_mask,
                n_registers=self.n_registers,
                has_cls_first=self.has_cls_first,
            )
            kw = rotate_queries_or_keys(
                k[..., s : s + self.w_dim],
                pos=w_mask,
                n_registers=self.n_registers,
                has_cls_first=self.has_cls_first,
            )
            s += self.w_dim

            if s < self.head_dim:
                qr = q[..., s:]
                kr = k[..., s:]
                q = torch.cat([qd, qh, qw, qr], dim=-1)
                k = torch.cat([kd, kh, kw, kr], dim=-1)
            else:
                q = torch.cat([qd, qh, qw], dim=-1)
                k = torch.cat([kd, kh, kw], dim=-1)

            # ``rotate_queries_or_keys`` can promote q/k out of the input dtype:
            # ``interpolate_rope`` divides the integer position grids by an int,
            # and true division yields fp32, while ``v`` is never rotated. Under
            # autocast SDPA reconciles that silently; outside autocast it is a
            # hard dtype error. Normalize here so the causal path is
            # dtype-agnostic (identical to what autocast would have done).
            if q.dtype != v.dtype:
                q = q.to(v.dtype)
                k = k.to(v.dtype)

            attn_mask = None
            if getattr(self, "frame_causal", False):
                if dense_ids is not None and mask is None:
                    # probe/dense: cache [1,1,L,L]; SDPA broadcasts over batch
                    attn_mask = _get_dense_frame_causal_mask(
                        N_ctx, tokens_per_frame, q.device, q.dtype,
                    )
                else:
                    attn_mask = build_tubelet_frame_causal_attn_mask(
                        abs_ids, tokens_per_frame
                    ).to(dtype=q.dtype)

            if self.use_sdpa:
                with torch.backends.cuda.sdp_kernel():
                    out = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        attn_mask=attn_mask,
                        dropout_p=self.proj_drop_prob,
                        is_causal=False,
                    )
                    attn = None
            else:
                attn = (q @ k.transpose(-2, -1)) * self.scale
                if attn_mask is not None:
                    attn = attn + attn_mask
                attn = attn.softmax(dim=-1)
                attn = self.attn_drop(attn)
                out = attn @ v

            out = out.transpose(1, 2).reshape(B, N, C)
            out = self.proj(out)
            out = self.proj_drop(out)
            if return_attn:
                return out, attn
            return out, None

        import types

        module.forward = types.MethodType(_forward, module)
        module._frame_causal_installed = True
