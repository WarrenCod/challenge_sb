"""V-JEPA 2 + motion-magnitude feature + attentive probe — the static/intent specialist.

Purpose
-------
The vjepa2_forecast and vjepa2_anticipator models COLLAPSE static-start classes
(Picking-up 0.30->0.03, Spilling 0.60->0.00, Pretending-put 0.24->0.00): their
forecast/anticipator tokens carry a motion extrapolation that is pure noise when
the object is static in frames 1-4, so those classes get absorbed into moving
neighbours. The bare probe does NOT collapse them (it has no forecast tokens) —
so this specialist is built on the probe context, deliberately WITHOUT any
forecast/anticipator tokens.

It adds one thing the bare probe lacks: an explicit per-token motion-magnitude
feature. ||t1 - t0|| per spatial token tells the probe which patches moved and
which are static — the cue that separates a static-start action from a moving
one. Combined with class-balanced CE (train.py: training.loss=balanced_ce) this
directly targets the collapse classes.

Pipeline::

  backbone(4 frames)  ->  (B, 512, d)
      t0 = tokens[:, :256]    frames 1,2
      t1 = tokens[:, 256:]    frames 3,4

  motion = MotionMagnitudeEncoder((t1 - t0).detach())   (B, 256, d)
  probe context = cat(t0, t1, motion)                   (B, 768, d)
  probe -> mean-pool -> Linear -> (B, 33)

Detach contract: motion sees only detached backbone signal; backbone gradient
reaches the encoder solely through the probe's t0/t1 keys — the same single
fine-tuning path as vjepa2_probe (no collapse risk).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.vjepa2 import VJepa2EncoderWrap
from models.vjepa2_probe import AttnProbe


class MotionMagnitudeEncoder(nn.Module):
    """Per-token motion magnitude ||t1 - t0|| -> d-dim feature tokens.

    The input delta must be detached by the caller. The magnitude is scale-
    normalised by the per-clip mean so the feature encodes *relative* motion
    (which patches moved, vs which are static) rather than absolute pixel speed.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        hidden = max(dim // 4, 1)
        self.proj = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        # delta: (B, N, d) — caller passes (t1 - t0).detach()
        mag = delta.norm(dim=-1, keepdim=True)                 # (B, N, 1)
        mag = mag / (mag.mean(dim=1, keepdim=True) + 1e-6)      # per-clip relative
        return self.norm(self.proj(mag))                       # (B, N, d)


class VJepa2StaticSpecialistClassifier(nn.Module):
    """V-JEPA 2 encoder + MotionMagnitudeEncoder + AttnProbe + Linear head."""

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

        self.motion = MotionMagnitudeEncoder(dim=d)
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
        tokens = self.spatial(video)                            # (B, 512, d)
        N_s = self._n_spatial
        t0 = tokens[:, :N_s]                                    # (B, 256, d) frames 1,2
        t1 = tokens[:, N_s : 2 * N_s]                           # (B, 256, d) frames 3,4

        # Motion magnitude — detached, so gradient reaches only motion params,
        # never the backbone (same contract as vjepa2_forecast/anticipator).
        delta = (t1 - t0).detach()                              # (B, 256, d)
        motion = self.motion(delta)                             # (B, 256, d)

        ctx = torch.cat([t0, t1, motion], dim=1)                # (B, 768, d)
        pooled = self.probe(ctx)                                # (B, d)
        return self.head(self.head_drop(pooled))

    def ordered_layers(self):
        """Shallowest -> deepest, for build_llrd_param_groups."""
        return self.spatial.ordered_layers()
