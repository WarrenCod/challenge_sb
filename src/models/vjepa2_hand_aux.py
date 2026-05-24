"""V-JEPA 2 + cached MediaPipe Hand features fused into a single classifier.

Pipeline::

  video (B, 4, C, H, W) ---> VJepa2 encoder ---> AttnProbe ---> clip_emb (B, d=1024)
  hand_features (B, 278) ---> small MLP -----------> hand_emb (B, 64)
  concat(clip_emb, hand_emb) (B, d+64) ---> Linear((d+64) -> 33) ---> logits

The clip side is byte-identical to ``vjepa2_probe`` — same backbone, same probe.
The hand side is fed *pre-computed* per-clip features (see
``src/preprocessing/hand_features.py``). Those features arrive already detached
(they were produced by MediaPipe on CPU and cached to Parquet); they flow
through a learnable MLP, which is fine.

This model expects the *dataset* to yield ``(video, hand, label)`` triplets. We
expose ``needs_extras = ("hand",)`` so the training loop knows to pass both
tensors and any future variant can opt in to extra inputs the same way.

CRITICAL: This model has no horizontal-flip awareness in the hand features —
the cache was extracted with `static_image_mode=True` on the raw frames, so
augmentations that flip the video left/right would invalidate the hand
keypoints. Do not pair this model with HFlip augmentations until the cache is
recomputed accordingly. The label-swap pair (18,19) HFlip is the *one*
flip permitted in this project, and it should be kept off when training this
model — assert at train-time via the experiment config.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.vjepa2 import VJepa2EncoderWrap
from models.vjepa2_probe import AttnProbe


class HandFeatureMLP(nn.Module):
    """Tiny MLP that lifts the 278-dim hand feature vector to ``out_dim``.

    Two hidden Linear layers with GELU + dropout. No LayerNorm — the inputs are
    already in well-bounded ranges (keypoint coords in [0,1], bbox in [0,1],
    angles in [-pi,pi], velocities ~small). The model is small enough that
    over-fitting is the dominant risk, not optimisation stability.
    """

    def __init__(
        self,
        in_dim: int = 278,
        hidden_dim: int = 128,
        out_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.fc1(x)))
        return self.drop2(self.act2(self.fc2(h)))


class VJepa2HandAuxClassifier(nn.Module):
    """V-JEPA 2 + cached hand-keypoint features -> 33-way classifier."""

    # The training loop reads this attribute to decide which extra tensors to
    # forward into the model. The dataset must yield the named tensors in this
    # order, after the video tensor and before the label.
    needs_extras = ("hand",)
    HAND_FEATURE_DIM = 278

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
        hand_in_dim: int = 278,
        hand_hidden_dim: int = 128,
        hand_out_dim: int = 64,
        hand_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if hand_in_dim != self.HAND_FEATURE_DIM:
            raise ValueError(
                f"hand_in_dim must be {self.HAND_FEATURE_DIM} (matches "
                "src/preprocessing/hand_features.py FEATURE_DIM); got "
                f"{hand_in_dim}"
            )
        self.spatial = VJepa2EncoderWrap(
            hf_id=hf_id,
            pretrained=pretrained,
            num_frames=num_frames,
            image_size=image_size,
            drop_path=drop_path,
        )
        d = self.spatial.embed_dim
        self.probe = AttnProbe(
            dim=d,
            n_blocks=probe_n_blocks,
            n_queries=probe_n_queries,
            n_heads=probe_n_heads,
            mlp_ratio=probe_mlp_ratio,
        )
        self.head_drop = nn.Dropout(head_dropout)

        self.hand_mlp = HandFeatureMLP(
            in_dim=hand_in_dim,
            hidden_dim=hand_hidden_dim,
            out_dim=hand_out_dim,
            dropout=hand_dropout,
        )

        self.head = nn.Linear(d + hand_out_dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, video: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
        # video: (B, T, C, H, W); hand: (B, 278)
        tokens = self.spatial(video)                 # (B, N, d)
        clip_emb = self.probe(tokens)                # (B, d)
        hand_emb = self.hand_mlp(hand)               # (B, hand_out_dim)
        fused = torch.cat([self.head_drop(clip_emb), hand_emb], dim=-1)
        return self.head(fused)

    def ordered_layers(self):
        """Shallowest -> deepest, for build_llrd_param_groups."""
        return self.spatial.ordered_layers()
