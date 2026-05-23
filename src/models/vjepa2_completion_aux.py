"""V-JEPA 2 + completion-pair auxiliary head.

Same backbone, motion module, anticipator, and attentive probe as
``vjepa2_anticipator``. Adds ONE small binary head on the global pooled
feature, supervised by a "pretend vs real" target derived from class-pair
groupings:

  pretend (label 0):  14 Pretending-pick   15 Pretending-pour-out
                      16 Pretending-put    17 Pretending-throw
  real (label 1):     11 Picking-up        13 Pouring-out
                      22 Putting-into      29 Throwing
  other (ignore -1):  all 24 remaining classes

The motivation is to give the shared representation an explicit
pretend/real signal — these are the classes where the existing models
collapse the most, and the pretend/real distinction is the discriminative
feature the main head keeps failing to learn from CE alone.

Aux loss policy
---------------
- BCEWithLogitsLoss over valid samples only (masked).
- If a batch has NO valid samples, the aux loss is returned as ``None``
  for that step; train.py treats ``None`` as "no aux contribution this step".
- Averaging is over valid samples (NOT over the full batch) so the effective
  weight isn't diluted when most batches have few pretend/real samples.
- aux_weight is read from ``cfg.aux_weights.completion`` and is capped at
  0.15 by train.py per the project-wide aux-weight rule.

Detach contract
---------------
The aux head shares the global probe feature with the main classifier —
that's the whole point of aux supervision. NO detach here.

Class-27 absence
----------------
Class 27 is absent from the dataset. The aux target derivation iterates over
``PRETEND_LABELS`` and ``REAL_LABELS`` (explicit allowlists) so a missing
class 27 changes nothing.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from models.vjepa2_anticipator import VJepa2AnticipatorClassifier


# Class indices in the on-disk label space (verified against processed_data/train/).
PRETEND_LABELS = (14, 15, 16, 17)
REAL_LABELS = (11, 13, 22, 29)


def _completion_targets(labels: torch.Tensor) -> torch.Tensor:
    """Map int64 class labels to {0 (pretend), 1 (real), -1 (ignore)}.

    Returns a tensor of the same shape as labels, dtype int64. The -1 entries
    are masked out in the BCE computation.
    """
    targets = torch.full_like(labels, -1, dtype=torch.int64)
    for c in PRETEND_LABELS:
        targets = torch.where(labels == c, torch.zeros_like(targets), targets)
    for c in REAL_LABELS:
        targets = torch.where(labels == c, torch.ones_like(targets), targets)
    return targets


class VJepa2CompletionAuxClassifier(nn.Module):
    """Anticipator architecture + a binary completion head on the global feature.

    Forward signature parallels VJepa2AnticipatorClassifier but always returns
    ``(logits, aux_loss_dict)`` during training (where aux_loss_dict has the
    one key ``"completion"`` mapped to either a scalar tensor or None) and
    just ``logits`` during eval.
    """

    # Tells train.py to pass `labels` as a second arg in forward (needed for the
    # masked completion aux loss).
    needs_labels: bool = True

    def __init__(
        self,
        num_classes: int,
        hf_id: str = "facebook/vjepa2-vitl-fpc64-256",
        pretrained: bool = True,
        num_frames: int = 4,
        image_size: int = 256,
        patch_size: int = 16,
        drop_path: float = 0.3,
        head_dropout: float = 0.1,
        probe_n_blocks: int = 2,
        probe_n_heads: int = 16,
        probe_mlp_ratio: int = 4,
        n_global_queries: int = 16,
        n_future_tokens: int = 32,
    ) -> None:
        super().__init__()
        # Reuse the entire anticipator pipeline (backbone + motion + anticipator +
        # probe + dual head). We don't subclass: we compose, so the aux head
        # attaches without changing the backbone's forward / weight-loading path.
        self.base = VJepa2AnticipatorClassifier(
            num_classes=num_classes,
            hf_id=hf_id,
            pretrained=pretrained,
            num_frames=num_frames,
            image_size=image_size,
            patch_size=patch_size,
            drop_path=drop_path,
            head_dropout=head_dropout,
            probe_n_blocks=probe_n_blocks,
            probe_n_heads=probe_n_heads,
            probe_mlp_ratio=probe_mlp_ratio,
            n_global_queries=n_global_queries,
            n_future_tokens=n_future_tokens,
        )
        d = self.base.spatial.embed_dim
        # Binary head — small on purpose (regularises hard, only 0.1 aux weight).
        self.completion_head = nn.Linear(d, 1)
        nn.init.trunc_normal_(self.completion_head.weight, std=0.02)
        nn.init.zeros_(self.completion_head.bias)

        # BCEWithLogits with no reduction; we average manually over valid samples.
        self._bce = nn.BCEWithLogitsLoss(reduction="none")
        # Keep the label set as a buffer so it moves with .to(device).
        self.register_buffer(
            "_pretend_labels",
            torch.tensor(list(PRETEND_LABELS), dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_real_labels",
            torch.tensor(list(REAL_LABELS), dtype=torch.int64),
            persistent=False,
        )

    def _completion_targets(self, labels: torch.Tensor) -> torch.Tensor:
        """Same as the module-level function; uses the registered buffers so the
        device is correct without any explicit .to() calls in forward."""
        targets = torch.full_like(labels, -1, dtype=torch.int64)
        for c in self._pretend_labels.tolist():
            targets = torch.where(labels == c, torch.zeros_like(targets), targets)
        for c in self._real_labels.tolist():
            targets = torch.where(labels == c, torch.ones_like(targets), targets)
        return targets

    def _forward_pooled(self, visible: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Replays the anticipator forward but returns (logits, global_out).

        We don't have a clean handle on global_out from the base forward —
        re-implementing the visible-frames pass locally so the aux head can
        attach to global_out without changing VJepa2AnticipatorClassifier.
        """
        import torch.nn.functional as F

        b = self.base  # short alias
        tokens = b.spatial(visible)
        N_s = b._n_spatial
        t0 = tokens[:, :N_s]
        t1 = tokens[:, N_s : 2 * N_s]
        delta = (t1 - t0).detach()
        motion = b.motion(delta)
        anticip_ctx = torch.cat([t0.detach(), t1.detach(), motion], dim=1)
        future = b.anticipator(anticip_ctx)

        B = visible.shape[0]
        queries = torch.cat([b.class_queries, b.global_queries], dim=0)
        queries = queries.unsqueeze(0).expand(B, -1, -1)
        probe_ctx = torch.cat([t0, t1, motion, future], dim=1)
        probe_out = b.probe(queries, probe_ctx)

        n_cls = b._n_class_queries
        class_out = b.head_drop(probe_out[:, :n_cls])
        global_out = b.head_drop(probe_out[:, n_cls:].mean(dim=1))  # (B, d)

        class_feats = F.normalize(class_out, dim=-1)
        proto = F.normalize(b.class_prototypes, dim=-1)
        cos_diag = (class_feats * proto.unsqueeze(0)).sum(dim=-1)
        temperature = b.log_temperature.exp().clamp(min=0.01)
        class_logits = cos_diag / temperature
        global_logits = b.global_head(global_out)
        return class_logits + global_logits, global_out

    def forward(
        self, video: torch.Tensor, labels: Optional[torch.Tensor] = None
    ):
        """video: (B, T, C, H, W). Optional labels needed for aux loss in training."""
        visible = video[:, : self.base._num_frames]
        logits, global_out = self._forward_pooled(visible)

        if not self.training or labels is None:
            return logits

        # ---------- aux: completion (pretend vs real) ----------
        targets = self._completion_targets(labels)        # (B,) in {-1, 0, 1}
        valid_mask = targets >= 0                          # (B,) bool
        completion_loss: Optional[torch.Tensor] = None
        if valid_mask.any():
            comp_logits = self.completion_head(global_out).squeeze(-1)  # (B,)
            comp_targets = targets.clamp(min=0).float()    # ignored entries set to 0; masked out below
            losses = self._bce(comp_logits, comp_targets)  # (B,)
            masked = losses[valid_mask]
            if torch.isfinite(masked).all():
                completion_loss = masked.mean()
            # else: leave as None — train.py guards against non-finite contribution.

        aux: Dict[str, Optional[torch.Tensor]] = {"completion": completion_loss}
        return logits, aux

    def ordered_layers(self):
        return self.base.ordered_layers()
