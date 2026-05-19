"""ViT-Ti video classifier (Track 1, from scratch).

Input:  (B, T, C, H, W)
Output: (B, num_classes)

Each frame is embedded independently by a ViT-Ti encoder → CLS token.
An attentive pool aggregates the T CLS tokens. Linear head classifies.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer


class AttentivePool(nn.Module):
    """Learnable per-frame attention weights; returns a weighted sum over T."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = nn.Linear(dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        w = self.attn(x).softmax(dim=1)  # (B, T, 1)
        return (w * x).sum(dim=1)        # (B, D)


class ViTClassifier(nn.Module):
    """ViT-Ti (patch=14) + attentive temporal pool + linear head."""

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        patch_size: int = 14,
        img_size: int = 224,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            num_classes=0,       # no head — forward() returns CLS token
            global_pool="token",
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            class_token=True,
            drop_path_rate=drop_path_rate,
        )
        self.pool = AttentivePool(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """video: (B, T, C, H, W) → logits: (B, num_classes)"""
        B, T, C, H, W = video.shape
        cls = self.encoder(video.reshape(B * T, C, H, W))  # (B*T, D)
        cls = cls.view(B, T, -1)                           # (B, T, D)
        return self.head(self.pool(cls))                   # (B, num_classes)
