"""ST-Head: joint spatiotemporal Transformer over the full VideoMAE token grid.

Consumes the full ``(B, T', N, D)`` token grid from a VideoMAE-style spatial
encoder (no CLS, factorized 3D-sincos PE already added by the encoder) and
runs ``depth`` joint spatiotemporal Transformer blocks: every token attends
to every other across both axes. Final mean-pool over all (T'·N) tokens
yields a single video vector; the modular Classifier turns it into logits.

Why one head, not two: with full LLRD encoder finetune + this joint ST stack,
the heavy lifting is in the encoder + token-level mixing. An extra attentive
probe or DETR class-queries branch doubles capacity for marginal gain over
mean-pool — VideoMAE-V2 / Hiera / InternVideo2 finetune all converge here.

Inside each block: LayerScale (``layer_scale_init``) keeps the residual stream
stable when the head is first plugged on top of the pretrained encoder;
DropPath linear 0 → ``drop_path`` across ``depth`` is standard ViT regularisation.

Head-level positional embedding is small, factorised (separate temporal and
spatial banks summed per token), and zero-init — at step 0 the only positional
signal is the encoder's own sincos 3D PE, and these params learn delta
corrections during finetuning.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from timm.layers import DropPath

from models.base import TemporalProcessor


class _STBlock(nn.Module):
    """Pre-norm self-attention + MLP with LayerScale + DropPath."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
        layer_scale_init: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.gamma1 = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.gamma2 = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop_path(self.gamma1 * a)
        x = x + self.drop_path(self.gamma2 * self.mlp(self.norm2(x)))
        return x


class STHeadTemporal(TemporalProcessor):
    def __init__(
        self,
        in_dim: int,
        out_dim: Optional[int] = None,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path: float = 0.20,
        layer_scale_init: float = 1e-4,
        max_t_grid: int = 2,
        max_hw_count: int = 196,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim if out_dim is not None else in_dim
        self.max_t_grid = int(max_t_grid)
        self.max_hw_count = int(max_hw_count)

        # Factorised 3D PE (learned, zero-init). Step-0 forward leaves the
        # encoder's own sincos 3D pos-embed unchanged; these params learn
        # delta corrections during finetuning. Named with the ``pos_embed``
        # suffix so the LLRD param-grouper routes them to the no-decay bucket.
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, self.max_t_grid, 1, in_dim))
        self.spatial_pos_embed = nn.Parameter(torch.zeros(1, 1, self.max_hw_count, in_dim))

        dp_rates = [float(drop_path) * i / max(1, depth - 1) for i in range(depth)]
        self.blocks = nn.ModuleList(
            [
                _STBlock(
                    dim=in_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=dp_rates[i],
                    layer_scale_init=layer_scale_init,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(in_dim)
        self.proj = (
            nn.Linear(in_dim, self.out_dim) if self.out_dim != in_dim else nn.Identity()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``(B, T', N, D) -> (B, out_dim)``.

        T' = ``num_frames / tubelet_time`` (= 2 for the default VideoMAE-S setup).
        N  = H'·W'                       (= 196 for 14×14 ViT-S/16 at 224 px).
        """
        if features.dim() != 4:
            raise ValueError(
                f"STHeadTemporal expects (B, T', N, D); got shape {tuple(features.shape)}"
            )
        B, T, N, D = features.shape
        if T > self.max_t_grid:
            raise ValueError(f"T'={T} exceeds max_t_grid={self.max_t_grid}")
        if N > self.max_hw_count:
            raise ValueError(f"N={N} exceeds max_hw_count={self.max_hw_count}")

        x = features + self.temporal_pos_embed[:, :T, :, :] + self.spatial_pos_embed[:, :, :N, :]
        x = x.reshape(B, T * N, D)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        pooled = x.mean(dim=1)
        return self.proj(pooled)
