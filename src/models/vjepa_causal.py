"""Causal V-JEPA: predict future-clip features from past-clip features.

The encoder is exactly the same VJEPAEncoder used by v3a-v8 (same state-dict
layout, so Stage 2 / ViTMAEEncoder can load `target_encoder` weights without
renaming). The structural change is:

  - No mask sampler. The "what to predict" is a different clip, not a subset
    of the same clip's patches.
  - The predictor is a transformer decoder: stack of
    SelfAttn(future queries) → CrossAttn(future ← past) → FFN.
    Future-queries communicate with each other for spatial coherence; they
    only ever look at past tokens through cross-attention, never the reverse,
    preserving the causal direction.
  - Loss: SmoothL1(LN(z_pred), LN(z_future_features))
        + pixel_weight · MSE(LN_patch(rgb_future), pix_proj(z_pred))
        + optional aux_weight · CE(aux_head(z_past[:,0]), label)
  - EMA target encoder, just like v3-v8. Collapse risk is structurally lower
    because the target features come from a temporally-disjoint clip — the
    predictor cannot copy patches it has already seen.

Saved checkpoint format mirrors VJEPA: `encoder_state_dict` (the EMA target
encoder, MAE/iBOT key layout) for Stage 2 reuse.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, Mlp
from timm.models.vision_transformer import Block

from models._vit_utils import _sincos_2d_posembed
from models.vjepa import VJEPAEncoder, _CrossAttnBlock


class _DecoderBlock(nn.Module):
    """Transformer decoder block:  SelfAttn(q) → CrossAttn(q←kv) → MLP.

    Mirrors the original "Attention is All You Need" decoder, with pre-norm
    + DropPath in the timm convention. Queries can talk to each other in
    self-attn (so future tokens get spatial coherence among themselves), then
    cross-attend to past tokens for the temporal-prediction signal.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        # Phase 1 — self-attention among queries.
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=attn_drop, batch_first=True
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        # Phase 2 — cross-attention to past tokens.
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=attn_drop, batch_first=True
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        # Phase 3 — MLP.
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=proj_drop)
        self.drop_path3 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q_n = self.norm_self(q)
        sa, _ = self.self_attn(q_n, q_n, q_n, need_weights=False)
        q = q + self.drop_path1(self.proj_drop(sa))

        q_n = self.norm_q(q)
        kv_n = self.norm_kv(kv)
        ca, _ = self.cross_attn(q_n, kv_n, kv_n, need_weights=False)
        q = q + self.drop_path2(self.proj_drop(ca))

        q = q + self.drop_path3(self.mlp(self.norm_mlp(q)))
        return q


class CausalPredictor(nn.Module):
    """Decoder-style predictor mapping past-clip features → future-clip features.

    Inputs:
        z_past:   (B, T_tok*N, D_enc) — past-clip context tokens (excl. CLS).
        T:        int                  — number of temporal token slices per clip.

    The future queries are constructed from (mask_token + space/time pos-embed)
    at every (t, h, w) position of the future clip. They self-attend among
    themselves and cross-attend to z_past through `depth` decoder blocks.

    Output: (B, T_tok*N, D_enc) — predicted future tokens at every position.
    Optionally, with `pixel_out_dim > 0`, also returns per-token pixel logits
    (B, T_tok*N, pixel_out_dim) for the defensive pixel anchor.
    """

    def __init__(
        self,
        encoder_dim: int = 384,
        predictor_dim: int = 384,
        depth: int = 5,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        num_patches: int = 196,
        max_frames: int = 8,
        drop_path_rate: float = 0.0,
        pixel_out_dim: int = 0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1; got {depth}")
        self.encoder_dim = encoder_dim
        self.predictor_dim = predictor_dim
        self.num_patches = num_patches
        self.max_frames = max_frames
        self.pixel_out_dim = pixel_out_dim
        self.depth = depth

        self.proj_in = nn.Linear(encoder_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))

        grid = int(math.sqrt(num_patches))
        if grid * grid != num_patches:
            raise ValueError(f"num_patches must be a square; got {num_patches}")
        self.register_buffer(
            "pos_embed_space",
            _sincos_2d_posembed(predictor_dim, grid, cls_token=False).unsqueeze(1),  # (1, 1, N, P)
            persistent=False,
        )
        self.pos_embed_time = nn.Parameter(torch.zeros(1, max_frames, 1, predictor_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [_DecoderBlock(predictor_dim, num_heads, mlp_ratio, drop_path=dpr[i]) for i in range(depth)]
        )
        self.norm = nn.LayerNorm(predictor_dim)
        self.proj_out = nn.Linear(predictor_dim, encoder_dim)

        if pixel_out_dim > 0:
            self.pixel_proj = nn.Linear(predictor_dim, pixel_out_dim)
        else:
            self.pixel_proj = None

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed_time, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z_past: torch.Tensor, T: int):
        B, S, D = z_past.shape
        N = self.num_patches
        P = self.predictor_dim
        if S != T * N:
            raise ValueError(f"z_past has {S} tokens; expected T*N={T * N}")
        if T > self.max_frames:
            raise ValueError(f"T={T} exceeds max_frames={self.max_frames}")

        # Past tokens carry their own pos embeds added in the predictor space.
        kv = self.proj_in(z_past).reshape(B, T, N, P)
        pos = self.pos_embed_space + self.pos_embed_time[:, :T]                # (1, T, N, P)
        kv = (kv + pos).reshape(B, T * N, P)                                   # (B, T*N, P)

        # Future queries: mask_token + (same) space-time pos embed. The queries
        # correspond to positions of the FUTURE clip; the pos embed is shared
        # with the past because spatial structure is shared (same camera, same
        # grid) and the time embed runs over the future clip's local frame index.
        queries = (self.mask_token + pos.reshape(1, T * N, P)).expand(B, -1, -1)
        queries = queries.contiguous()

        for blk in self.blocks:
            queries = blk(queries, kv)
        queries = self.norm(queries)

        z_feat = self.proj_out(queries)                                         # (B, T*N, D_enc)
        if self.pixel_proj is None:
            return z_feat
        z_pix = self.pixel_proj(queries)                                        # (B, T*N, pixel_out_dim)
        return z_feat, z_pix


class CausalVJEPA(nn.Module):
    """Wrapper: shared encoder + EMA target encoder + decoder-style predictor.

    forward(past, future, labels=None) returns dict(loss, loss_jepa, loss_pix,
    loss_aux, cos_sim, target_std).
    """

    def __init__(
        self,
        variant: str = "vit_s_16",
        image_size: int = 224,
        predictor_dim: int = 384,
        predictor_depth: int = 5,
        predictor_heads: int = 6,
        num_frames: int = 4,
        tubelet_size: int = 2,
        patch_size: int = 16,
        loss_beta: float = 2.0,
        pixel_weight: float = 0.2,
        aux_weight: float = 0.0,
        aux_num_classes: int = 33,
    ) -> None:
        super().__init__()
        if num_frames < 2:
            raise ValueError("num_frames must be >= 2")
        if tubelet_size < 1:
            raise ValueError(f"tubelet_size must be >= 1; got {tubelet_size}")
        if tubelet_size > 1 and num_frames % tubelet_size != 0:
            raise ValueError(f"num_frames {num_frames} must be divisible by tubelet_size {tubelet_size}")

        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.t_tokens = num_frames // tubelet_size
        self.loss_beta = loss_beta
        self.pixel_weight = pixel_weight
        self.aux_weight = aux_weight
        self.patch_size = patch_size

        enc_kwargs = dict(
            variant=variant,
            image_size=image_size,
            tubelet_size=tubelet_size,
            num_frames=num_frames,
        )
        self.context_encoder = VJEPAEncoder(**enc_kwargs)
        self.target_encoder = VJEPAEncoder(**enc_kwargs)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        encoder_dim = self.context_encoder.embed_dim
        num_patches = self.context_encoder.num_patches
        grid = int(math.sqrt(num_patches))
        if grid * grid != num_patches:
            raise ValueError(f"num_patches must be a square; got {num_patches}")
        self.grid = grid
        self.num_patches = num_patches

        # Pixel output: per-tubelet RGB block.
        self.pixel_out_dim = 3 * tubelet_size * patch_size * patch_size if pixel_weight > 0 else 0

        self.predictor = CausalPredictor(
            encoder_dim=encoder_dim,
            predictor_dim=predictor_dim,
            depth=predictor_depth,
            num_heads=predictor_heads,
            num_patches=num_patches,
            max_frames=self.t_tokens,
            pixel_out_dim=self.pixel_out_dim,
        )

        # Auxiliary supervised head on the context CLS token (α option).
        # One linear layer, ~13k params, fully trainable. Disabled when aux_weight == 0.
        if aux_weight > 0.0:
            self.aux_head = nn.Linear(encoder_dim, aux_num_classes)
        else:
            self.aux_head = None

    def _encode(self, clip: torch.Tensor, target: bool = False):
        """Encode a (B, T, 3, H, W) clip with context (target=False) or EMA target encoder.
        Returns (cls, patches) where patches has shape (B, T_tok*N, D)."""
        encoder = self.target_encoder if target else self.context_encoder
        if self.tubelet_size == 1:
            B, T, C, H, W = clip.shape
            z_all = encoder(clip.reshape(B * T, C, H, W)).reshape(B, self.t_tokens, 1 + self.num_patches, -1)
            cls = z_all[:, :, 0, :].mean(dim=1)                                  # (B, D) — temporally mean-pooled CLS
            patches = z_all[:, :, 1:, :].reshape(B, self.t_tokens * self.num_patches, -1)
        else:
            z_all = encoder(clip)                                                # (B, 1+T_tok*N, D)
            cls = z_all[:, 0, :]                                                 # (B, D)
            patches = z_all[:, 1:, :]                                            # (B, T_tok*N, D)
        return cls, patches

    def _pixel_targets(self, clip: torch.Tensor) -> torch.Tensor:
        """Per-tubelet RGB target with per-patch LayerNorm, for the pixel anchor."""
        B, T, C, H, W = clip.shape
        ts = self.tubelet_size
        P = self.patch_size
        H_p = self.grid
        W_p = self.grid
        T_tok = self.t_tokens
        rgb = clip.reshape(B, T_tok, ts, C, H_p, P, W_p, P)
        rgb = rgb.permute(0, 1, 4, 6, 2, 5, 7, 3).contiguous()
        rgb = rgb.flatten(4).reshape(B, T_tok * self.num_patches, ts * P * P * C)
        mean = rgb.mean(-1, keepdim=True)
        var = rgb.var(-1, keepdim=True, unbiased=False)
        return ((rgb - mean) / (var + 1e-6).sqrt()).detach()

    def forward(
        self,
        past: torch.Tensor,
        future: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if past.shape != future.shape:
            raise ValueError(f"past {past.shape} != future {future.shape}")
        B, T, C, H, W = past.shape
        if T != self.num_frames:
            raise ValueError(f"got T={T}, expected num_frames={self.num_frames}")
        T_tok = self.t_tokens
        D = self.context_encoder.embed_dim

        # Encode past with context encoder (grad), future with EMA target (no grad).
        cls_past, z_past = self._encode(past, target=False)
        with torch.no_grad():
            _, z_future = self._encode(future, target=True)

        # Predictor: past tokens → future tokens.
        pred_out = self.predictor(z_past, T_tok)
        if self.pixel_out_dim > 0:
            z_pred, z_pix = pred_out
        else:
            z_pred = pred_out
            z_pix = None

        # Feature loss: SmoothL1 with LN on the target. LN on prediction matches scale.
        z_future_n = F.layer_norm(z_future, (D,)).detach()
        z_pred_n = F.layer_norm(z_pred, (D,))
        loss_jepa = F.smooth_l1_loss(z_pred_n, z_future_n, beta=self.loss_beta)

        with torch.no_grad():
            cos_sim = F.cosine_similarity(z_pred_n, z_future_n, dim=-1).mean()
            target_std = z_future_n.std(dim=0).mean()

        # Pixel anchor: predicted pixels vs per-patch-normalized RGB of future clip.
        if z_pix is not None:
            rgb_target = self._pixel_targets(future)                              # (B, T_tok*N, pixel_out_dim)
            loss_pix = F.mse_loss(z_pix, rgb_target)
        else:
            loss_pix = torch.zeros((), device=past.device)

        # α auxiliary head on past CLS.
        if self.aux_head is not None and labels is not None:
            aux_logits = self.aux_head(cls_past)                                  # (B, C_aux)
            loss_aux = F.cross_entropy(aux_logits, labels)
        else:
            loss_aux = torch.zeros((), device=past.device)

        loss = loss_jepa + self.pixel_weight * loss_pix + self.aux_weight * loss_aux

        return {
            "loss": loss,
            "loss_jepa": loss_jepa.detach(),
            "loss_pix": loss_pix.detach(),
            "loss_aux": loss_aux.detach(),
            "cos_sim": cos_sim.detach(),
            "target_std": target_std.detach(),
        }

    @torch.no_grad()
    def ema_step(self, momentum: float) -> None:
        for pt, pc in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            pt.data.mul_(momentum).add_(pc.data, alpha=1.0 - momentum)
