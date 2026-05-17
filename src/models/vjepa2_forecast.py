"""V-JEPA 2 encoder + analytic temporal extrapolation + compact bottleneck + attentive probe.

Pipeline:
  backbone(4 frames)
      -> t0 (B, N_s, d)   frames 1-2  (tubelet position 0)
         t1 (B, N_s, d)   frames 3-4  (tubelet position 1)

  Analytic (zero params):
    t2_hat = (2·t1 − t0).detach()        constant-velocity +1 step in feature space

  Learned (compact):
    bottleneck(t0.detach(), t1.detach())  K=8 queries cross-attend over [t0, t1]
    → (B, K, d) temporal concept tokens

  probe([t0, t1, t2_hat, bottleneck])    256+256+256+K = 776 tokens
  head → (B, num_classes)

Backbone gradient paths: only t0, t1 directly — identical to probe-only.
If bottleneck produces degenerate tokens the probe gracefully ignores them
and falls back to probe-only performance (K/776 ≈ 1% of context).

Token-split assumption
----------------------
V-JEPA 2 with tubelet_size=2 flattens in (temporal, height, width) order:
  tokens[0 : N_s]      = tubelet t=0  (frames 1, 2)
  tokens[N_s : 2*N_s]  = tubelet t=1  (frames 3, 4)
where N_s = (image_size // patch_size)^2 = 256 for the default 256px/16px config.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.vjepa2 import VJepa2EncoderWrap
from models.vjepa2_probe import AttnProbe


class TemporalBottleneck(nn.Module):
    """Compress [t0, t1] temporal dynamics into K learned concept tokens.

    K queries cross-attend over the full 512-token temporal context.
    Inputs must be detached by the caller — gradient flows only to
    bottleneck parameters, never back to the backbone.
    """

    def __init__(self, dim: int, n_tokens: int = 8, n_heads: int = 8) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads, batch_first=True, dropout=0.1
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
        # t0, t1: (B, N_s, d) — caller must detach
        kv = self.norm_kv(torch.cat([t0, t1], dim=1))  # (B, 512, d)
        q = self.queries.expand(kv.size(0), -1, -1)    # (B, K, d)
        out, _ = self.cross_attn(q, kv, kv)
        return self.norm_out(out)                        # (B, K, d)


class VJepa2ForecastClassifier(nn.Module):
    """V-JEPA 2 backbone + analytic extrapolation + TemporalBottleneck + AttnProbe."""

    def __init__(
        self,
        num_classes: int,
        hf_id: str = "facebook/vjepa2-vitl-fpc64-256",
        pretrained: bool = True,
        num_frames: int = 4,
        image_size: int = 256,
        patch_size: int = 16,
        drop_path: float = 0.2,
        head_dropout: float = 0.1,
        probe_n_blocks: int = 2,
        probe_n_queries: int = 16,
        probe_n_heads: int = 16,
        probe_mlp_ratio: int = 4,
        bottleneck_n_tokens: int = 8,
        bottleneck_n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.spatial = VJepa2EncoderWrap(
            hf_id=hf_id,
            pretrained=pretrained,
            num_frames=num_frames,
            image_size=image_size,
            drop_path=drop_path,
        )
        d = self.spatial.embed_dim
        self._n_spatial = (image_size // patch_size) ** 2  # 256 for default config

        self.bottleneck = TemporalBottleneck(
            dim=d,
            n_tokens=bottleneck_n_tokens,
            n_heads=bottleneck_n_heads,
        )
        # Probe sees: t0(256) + t1(256) + t2_hat(256) + bottleneck(K) tokens
        self.probe = AttnProbe(
            dim=d,
            n_blocks=probe_n_blocks,
            n_queries=probe_n_queries,
            n_heads=probe_n_heads,
            mlp_ratio=probe_mlp_ratio,
        )
        self.head_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(d, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        tokens = self.spatial(video)                           # (B, 512, d)
        N_s = self._n_spatial
        t0 = tokens[:, :N_s]                                  # (B, 256, d) frames 1,2
        t1 = tokens[:, N_s : 2 * N_s]                         # (B, 256, d) frames 3,4

        # Analytic constant-velocity extrapolation — detached to avoid the asymmetric
        # backbone gradient push (d(2t1-t0)/dt0=-1, /dt1=+2) that caused past collapses.
        t2_hat = (2.0 * t1 - t0).detach()                     # (B, 256, d)

        # Compact bottleneck: K learned tokens summarising temporal dynamics.
        # Backbone inputs detached — gradient reaches only bottleneck params.
        t_summ = self.bottleneck(t0.detach(), t1.detach())     # (B, K, d)

        ctx = torch.cat([t0, t1, t2_hat, t_summ], dim=1)      # (B, 768+K, d)
        return self.head(self.head_drop(self.probe(ctx)))

    def ordered_layers(self):
        """Shallowest -> deepest, for build_llrd_param_groups."""
        return self.spatial.ordered_layers()
