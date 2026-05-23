"""Loss functions and a config-driven factory.

The factory ``build_loss(cfg, class_counts=..., device=...)`` returns the
classification loss specified by ``cfg.training.loss`` (one of ``ce``,
``balanced_ce``, ``focal``). ``class_counts`` is required only when the loss
needs per-class frequencies (``balanced_ce`` always; ``focal`` when
``focal_alpha=="balanced"``).

Used in ``src/train.py``:

    from losses import build_loss
    criterion = build_loss(cfg, class_counts=counts, device=device)

The training loop is unchanged — it calls ``criterion(logits, targets)`` and
mixup composition (``lam * crit(z, y_a) + (1-lam) * crit(z, y_b)``) works for
all three losses without per-loss special-casing.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from .focal_loss import FocalLoss

__all__ = ["FocalLoss", "build_loss"]


def _balanced_weights(
    class_counts: Sequence[float], num_classes: int
) -> torch.Tensor:
    """sklearn-style "balanced" per-class weights.

    weight[c] = total / (n_present_classes * count[c])  for classes with count > 0;
    weight[c] = 1.0                                     for classes with count == 0.
    """
    counts = torch.zeros(num_classes, dtype=torch.double)
    for c, n in enumerate(class_counts):
        if c < num_classes:
            counts[c] = float(n)
    present = counts > 0
    weights = torch.ones(num_classes, dtype=torch.double)
    if int(present.sum()) > 0:
        weights[present] = counts[present].sum() / (
            int(present.sum()) * counts[present]
        )
    return weights.float()


def build_loss(
    cfg,
    class_counts: Optional[Sequence[float]] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Build the classification loss from cfg.training.loss.

    Args:
        cfg: full Hydra config. Reads
            cfg.training.loss              (ce | balanced_ce | focal)
            cfg.training.label_smoothing   (default 0.0)
            cfg.training.focal_gamma       (default 2.0; focal only)
            cfg.training.focal_alpha       (default None; focal only —
                None: uniform; "balanced": inverse-frequency from class_counts;
                float: scalar; list/tuple of length num_classes: per-class)
            cfg.model.num_classes
        class_counts: per-class train sample counts (list of length num_classes).
            Required for ``balanced_ce`` and for ``focal_alpha == "balanced"``.
        device: if provided, moves any class-weight tensors to this device so
            the loss matches the model device on the first forward.

    Returns:
        nn.Module implementing ``loss(logits, targets) -> scalar``.
    """
    loss_name = str(cfg.training.get("loss", "ce")).lower()
    label_smoothing = float(cfg.training.get("label_smoothing", 0.0))
    num_classes = int(cfg.model.num_classes)

    if loss_name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if loss_name in ("balanced_ce", "balanced"):
        if class_counts is None:
            raise ValueError(
                "training.loss=balanced_ce needs class_counts "
                "(per-class train sample counts)."
            )
        weights = _balanced_weights(class_counts, num_classes)
        present_mask = torch.tensor(
            [
                (i < len(class_counts) and float(class_counts[i]) > 0)
                for i in range(num_classes)
            ],
            dtype=torch.bool,
        )
        wp = weights[present_mask] if int(present_mask.sum()) > 0 else weights
        print(
            f"[train] balanced CE: {int(present_mask.sum())} classes, "
            f"weight range [{wp.min():.3f}, {wp.max():.3f}]"
        )
        if device is not None:
            weights = weights.to(device)
        return nn.CrossEntropyLoss(
            weight=weights, label_smoothing=label_smoothing
        )

    if loss_name == "focal":
        gamma = float(cfg.training.get("focal_gamma", 2.0))
        alpha_cfg = cfg.training.get("focal_alpha", None)
        alpha = None
        alpha_descr = "uniform"
        if alpha_cfg is None:
            pass
        elif isinstance(alpha_cfg, str):
            if alpha_cfg.lower() == "balanced":
                if class_counts is None:
                    raise ValueError(
                        "focal_alpha='balanced' needs class_counts."
                    )
                alpha = _balanced_weights(class_counts, num_classes)
                alpha_descr = (
                    f"balanced(per-class), range "
                    f"[{alpha.min():.3f}, {alpha.max():.3f}]"
                )
            else:
                raise ValueError(
                    f"Unknown focal_alpha string {alpha_cfg!r}; "
                    "use null, a float, a list, or 'balanced'."
                )
        elif isinstance(alpha_cfg, (int, float)):
            alpha = float(alpha_cfg)
            alpha_descr = f"scalar({alpha:.3f})"
        else:
            # OmegaConf ListConfig / Python list / tuple of per-class weights
            try:
                values = [float(x) for x in alpha_cfg]
            except TypeError as exc:
                raise ValueError(
                    f"focal_alpha must be null, float, list, or 'balanced'; "
                    f"got type {type(alpha_cfg).__name__}"
                ) from exc
            if len(values) != num_classes:
                raise ValueError(
                    f"focal_alpha list length {len(values)} != "
                    f"num_classes {num_classes}"
                )
            alpha = torch.tensor(values, dtype=torch.float)
            alpha_descr = f"tensor[{num_classes}]"

        print(
            f"[train] focal loss: gamma={gamma}, alpha={alpha_descr}, "
            f"label_smoothing={label_smoothing}"
        )
        loss = FocalLoss(
            gamma=gamma,
            alpha=alpha,
            reduction="mean",
            label_smoothing=label_smoothing,
        )
        if device is not None:
            loss = loss.to(device)
        return loss

    raise ValueError(
        f"Unknown training.loss {loss_name!r}. Use ce | balanced_ce | focal."
    )
