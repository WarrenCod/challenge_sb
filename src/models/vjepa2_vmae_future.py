"""V-JEPA 2 probe + a cached VideoMAE "future" token bag fused into the probe.

V-JEPA sees only 4 frames; the rest of the clip is encoded offline by a frozen
VideoMAE and cached per clip (preprocessing/vmae_future_cache.py). The cached
tokens are lifted through an adapter MLP into V-JEPA's width and concatenated
onto the probe context alongside the 512 visible tokens. Declares
``needs_extras = ("vmae_future",)``; cached tensors arrive pre-detached.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.vjepa2 import VJepa2EncoderWrap
from models.vjepa2_probe import AttnProbe


class VmaeFutureAdapter(nn.Module):
    """LN -> Linear(d_in, d_hidden) -> GELU -> Dropout -> Linear(d_hidden, d_out) -> LN."""

    def __init__(self, d_in: int, d_out: int, d_hidden: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.norm_out = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm_in(x)
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        return self.norm_out(h)


class VJepa2VmaeFutureClassifier(nn.Module):
    """V-JEPA 2 + cached VideoMAE 'future' tokens fused in the probe."""

    needs_extras = ("vmae_future",)

    def __init__(
        self,
        num_classes: int,
        hf_id: str = "facebook/vjepa2-vitl-fpc64-256",
        pretrained: bool = True,
        num_frames: int = 4,
        image_size: int = 256,
        drop_path: float = 0.2,
        head_dropout: float = 0.1,
        probe_n_blocks: int = 2,
        probe_n_queries: int = 16,
        probe_n_heads: int = 16,
        probe_mlp_ratio: int = 4,
        vmae_n_tokens: int = 96,
        vmae_token_dim: int = 1024,
        adapter_hidden: int = 1024,
        adapter_dropout: float = 0.1,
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
        self.adapter = VmaeFutureAdapter(
            d_in=vmae_token_dim, d_out=d,
            d_hidden=adapter_hidden, dropout=adapter_dropout,
        )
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
        self._vmae_n_tokens = vmae_n_tokens
        self._vmae_token_dim = vmae_token_dim

    def forward(self, video: torch.Tensor, vmae_future: torch.Tensor) -> torch.Tensor:
        # video: (B, T, C, H, W); vmae_future: (B, T_v, d_v)
        if vmae_future.dim() != 3:
            raise ValueError(
                f"vmae_future must be (B, T_v, d_v); got shape {tuple(vmae_future.shape)}"
            )
        # Cached features are precomputed; detach defensively in case the cache
        # is ever wired to a live extractor.
        future_in = vmae_future.detach()
        visible = self.spatial(video)                       # (B, N_v, d)
        future_tokens = self.adapter(future_in)             # (B, T_v, d)
        ctx = torch.cat([visible, future_tokens], dim=1)    # (B, N_v + T_v, d)
        pooled = self.probe(ctx)                            # (B, d)
        return self.head(self.head_drop(pooled))

    def ordered_layers(self):
        """Shallowest -> deepest, for build_llrd_param_groups."""
        return self.spatial.ordered_layers()
