"""
Compute a confusion matrix for a saved checkpoint on the **full** validation split.

Reuses evaluate.py's checkpoint loading and single-forward val pass. Writes the
raw 33x33 confusion matrix to CSV and prints per-class accuracy + top confusions.

Example (from repo root)::

    python src/confusion_matrix.py training.checkpoint_path=checkpoints/exp2m_st_perceiver.pt \
        confusion.out_csv=confusion_exp2m.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from evaluate import load_model_from_checkpoint
from utils import build_transforms, set_seed


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    raw: Dict[str, Any] = torch.load(checkpoint_path, map_location=device)
    model = load_model_from_checkpoint(raw, device)

    pretrained_used = bool(raw.get("pretrained", cfg.model.get("pretrained", False)))
    eval_transform = build_transforms(is_training=False, use_imagenet_norm=pretrained_used)

    val_dir = Path(cfg.dataset.val_dir).resolve()
    val_samples = collect_video_samples(val_dir)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        val_samples = val_samples[: int(max_samples)]

    num_frames = int(raw.get("num_frames", cfg.dataset.num_frames))
    num_classes = int(cfg.model.get("num_classes", 33))

    val_dataset = VideoFrameDataset(
        root_dir=val_dir,
        num_frames=num_frames,
        transform=eval_transform,
        sample_list=val_samples,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=False,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    # cm[true, pred]
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for video_batch, labels in val_loader:
            video_batch = video_batch.to(device)
            logits = model(video_batch)
            preds = logits.argmax(dim=1).cpu().numpy()
            labs = labels.numpy()
            for t, p in zip(labs, preds):
                cm[int(t), int(p)] += 1

    total = int(cm.sum())
    correct = int(np.trace(cm))
    print(f"Validation samples: {total}")
    print(f"Top-1 accuracy: {correct / max(total, 1):.4f}")

    out_csv = cfg.get("confusion", {}).get("out_csv", "confusion_matrix.csv") \
        if cfg.get("confusion") is not None else "confusion_matrix.csv"
    out_path = Path(out_csv).resolve()
    np.savetxt(out_path, cm, fmt="%d", delimiter=",")
    print(f"Confusion matrix written to {out_path}")

    # Per-class accuracy (recall), only for classes that appear in val.
    print("\nPer-class recall (true count > 0):")
    row_sums = cm.sum(axis=1)
    for c in range(num_classes):
        if row_sums[c] == 0:
            continue
        rec = cm[c, c] / row_sums[c]
        print(f"  class {c:2d}: recall {rec:.3f}  (n={int(row_sums[c])})")

    # Top off-diagonal confusions.
    print("\nTop 15 confusions (true -> pred, count):")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off.ravel())[::-1][:15]
    for idx in flat:
        t, p = divmod(int(idx), num_classes)
        if off[t, p] == 0:
            break
        print(f"  {t:2d} -> {p:2d} : {int(off[t, p])}")


if __name__ == "__main__":
    main()
