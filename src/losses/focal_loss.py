"""Focal Loss for multi-class classification.

Implements Focal Loss from Lin et al. 2017, *Focal Loss for Dense Object Detection*
(https://arxiv.org/abs/1708.02002):

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

where ``p_t`` is the model's predicted probability for the true class. The
``(1 - p_t)^gamma`` modulating factor downweights well-classified examples and
focuses learning on the hard ones — useful for long-tail / heavily-imbalanced
classification where standard CE lets the model "give up" on rare classes.

Numerical stability: we use ``log_softmax`` + ``gather`` rather than computing
softmax-then-log. The modulating factor ``(1 - p_t)^gamma`` is computed via
``log_pt.exp()`` and is **kept in the autograd graph** — this is what makes
focal loss actually shape gradients (not just the reported loss value). Do NOT
detach the modulating factor.

Label smoothing follows the PyTorch ``nn.CrossEntropyLoss`` convention: the
per-sample loss interpolates between the true-class CE and the uniform-CE,
weighted by ``(1 - label_smoothing)`` and ``label_smoothing`` respectively.
The focal modulating factor stays gated on the true-class probability (the
standard label-smoothed extension).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal cross-entropy loss.

    Args:
        gamma: focusing parameter; ``gamma=0`` reduces to standard CE.
        alpha: class weighting.

            - ``None``: uniform (no per-class weighting).
            - ``float``: scalar applied uniformly to every example (kept for
              API parity with the binary formulation; equivalent to ``None``
              for relative gradients).
            - 1-D ``torch.Tensor`` of length ``num_classes``: per-class weights,
              gathered by target. Buffered so ``.to(device)`` moves it.

        reduction: ``"mean"`` | ``"sum"`` | ``"none"``.
        label_smoothing: as in ``nn.CrossEntropyLoss``; must be in ``[0, 1)``.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[float, torch.Tensor]] = None,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be mean|sum|none, got {reduction!r}")
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(
                f"label_smoothing must be in [0, 1), got {label_smoothing}"
            )

        self.gamma = float(gamma)
        self.reduction = reduction
        self.label_smoothing = float(label_smoothing)

        # alpha plumbing: register as a buffer when it's a tensor so .to(device)
        # and state_dict serialisation work; keep ``None`` as a plain attribute.
        if alpha is None:
            self._alpha_buf: Optional[torch.Tensor] = None
        elif isinstance(alpha, torch.Tensor):
            if alpha.dim() != 1:
                raise ValueError(
                    f"alpha tensor must be 1-D per-class weights, got shape {tuple(alpha.shape)}"
                )
            self.register_buffer("_alpha_buf", alpha.detach().float())
        else:
            # scalar (int / float / 0-d tensor) — keep as 0-d buffer
            self.register_buffer(
                "_alpha_buf", torch.tensor(float(alpha))
            )

    def extra_repr(self) -> str:
        if self._alpha_buf is None:
            alpha_descr = "None"
        elif self._alpha_buf.dim() == 0:
            alpha_descr = f"scalar({self._alpha_buf.item():.3f})"
        else:
            alpha_descr = f"tensor[{self._alpha_buf.shape[0]}]"
        return (
            f"gamma={self.gamma}, alpha={alpha_descr}, "
            f"reduction={self.reduction!r}, label_smoothing={self.label_smoothing}"
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 2:
            raise ValueError(f"logits must be (B, C); got shape {tuple(logits.shape)}")
        if targets.dim() != 1 or targets.shape[0] != logits.shape[0]:
            raise ValueError(
                f"targets must be (B,) integer class indices matching logits batch; "
                f"got logits {tuple(logits.shape)}, targets {tuple(targets.shape)}"
            )

        # log p over classes — numerically stable, single primitive.
        log_probs = F.log_softmax(logits, dim=-1)                       # (B, C)
        # log p_t and p_t for the TRUE class — used by the modulating factor.
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)   # (B,)
        pt = log_pt.exp()                                                # (B,)

        # Modulating factor (1 - p_t)^gamma — kept in the graph, NOT detached.
        focal_weight = (1.0 - pt).pow(self.gamma)                       # (B,)

        # alpha_t per sample.
        if self._alpha_buf is None:
            alpha_t: Union[float, torch.Tensor] = 1.0
        elif self._alpha_buf.dim() == 0:
            alpha_t = self._alpha_buf
        else:
            alpha_t = self._alpha_buf.gather(0, targets)                # (B,)

        # Per-sample cross-entropy, optionally label-smoothed (PyTorch convention:
        # smoothed_loss = (1 - eps) * nll + eps * uniform_nll, with
        # uniform_nll = -(1/C) * sum_c log_softmax[c] = -mean(log_probs, dim=-1)).
        if self.label_smoothing == 0.0:
            per_sample_ce = -log_pt
        else:
            eps = self.label_smoothing
            uniform_nll = -log_probs.mean(dim=-1)                       # (B,)
            per_sample_ce = (1.0 - eps) * (-log_pt) + eps * uniform_nll

        loss = alpha_t * focal_weight * per_sample_ce                   # (B,)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
