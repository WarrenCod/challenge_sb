"""VideoMAE classifier: joint space-time ViT, K400-pretrained.

Loads an HF ``MCG-NJU/videomae-*`` encoder (tubelet (2,16,16): 4 frames @ 224
-> 392 tokens, joint space-time attention). Mean-pools all tokens -> LayerNorm +
dropout + Linear head. Exposes ``ordered_layers()`` so LLRD applies to the
backbone while the head trains at base LR. K400-supervised prior — the
comparison partner to V-JEPA's SSL prior.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn

from transformers import VideoMAEConfig, VideoMAEModel


class VideoMAEEncoderWrap(nn.Module):
    """HuggingFace VideoMAEModel + ordered_layers for LLRD compatibility."""

    def __init__(
        self,
        hf_id: str = "MCG-NJU/videomae-base",
        pretrained: bool = True,
        num_frames: int = 4,
        image_size: int = 224,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        if pretrained:
            cfg = VideoMAEConfig.from_pretrained(
                hf_id,
                num_frames=num_frames,
                image_size=image_size,
                drop_path_rate=drop_path,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.encoder = VideoMAEModel.from_pretrained(hf_id, config=cfg)
        else:
            cfg = VideoMAEConfig(
                num_frames=num_frames,
                image_size=image_size,
                drop_path_rate=drop_path,
            )
            self.encoder = VideoMAEModel(cfg)
        self.embed_dim = self.encoder.config.hidden_size

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        # HF VideoMAE expects (B, T, C, H, W) — same layout as our dataset.
        return self.encoder(video).last_hidden_state  # (B, N, d)

    def ordered_layers(self):
        """Shallowest -> deepest, for build_llrd_param_groups."""
        yield ("embed", self.encoder.embeddings)
        for i, blk in enumerate(self.encoder.encoder.layer):
            yield (f"block_{i}", blk)
        # K400-supervised checkpoints set use_mean_pooling=True; in that case
        # HF skips encoder.layernorm (the final norm lives in the classifier
        # head, which we replace with our own head_norm in VideoMAEClassifier).
        if self.encoder.layernorm is not None:
            yield ("norm", self.encoder.layernorm)


class VideoMAEClassifier(nn.Module):
    """Mean-pooled space-time tokens -> linear head."""

    def __init__(
        self,
        num_classes: int,
        hf_id: str = "MCG-NJU/videomae-base",
        pretrained: bool = True,
        num_frames: int = 4,
        image_size: int = 224,
        drop_path: float = 0.1,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.spatial = VideoMAEEncoderWrap(
            hf_id=hf_id,
            pretrained=pretrained,
            num_frames=num_frames,
            image_size=image_size,
            drop_path=drop_path,
        )
        d = self.spatial.embed_dim
        self.head_norm = nn.LayerNorm(d)
        self.head_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(d, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        tokens = self.spatial(video)            # (B, N, d)
        pooled = tokens.mean(dim=1)             # (B, d)
        return self.head(self.head_drop(self.head_norm(pooled)))
