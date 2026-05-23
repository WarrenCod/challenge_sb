#!/usr/bin/env python3
"""
Per-class diagnostic for a trained checkpoint on the validation split.

Runs inference over ``dataset.val_dir`` and reports:
  - overall top-1 / top-5
  - per-class accuracy (recall), in class-index order AND sorted worst-first
  - the confusion matrix (saved as CSV + a row-normalised PNG heatmap)
  - the top confused (true -> predicted) class pairs

Why this exists: the val set is sorted by class (collect_video_samples walks
class folders in order), so a running-average accuracy bar that dips over a
contiguous index range is really one class the model can't predict. This
script makes that explicit.

Example (from src/)::

    python analyze_predictions.py training.checkpoint_path=best_vjepa2_l_256_probe.pt
    python analyze_predictions.py training.checkpoint_path=best_X.pt dataset.tta=true

Outputs land next to the checkpoint:
    <ckpt_stem>_confusion.csv
    <ckpt_stem>_confusion.png
    <ckpt_stem>_per_class.csv
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from train import build_model
from utils import build_transforms, set_seed

import matplotlib

matplotlib.use("Agg")  # headless: no display on the training box
import matplotlib.pyplot as plt  # noqa: E402


def class_names_from_dir(val_dir: Path) -> Dict[int, str]:
    """Map class index -> human-readable name from NNN_Some_Name folder prefixes."""
    names: Dict[int, str] = {}
    for p in sorted(val_dir.iterdir()):
        if not p.is_dir():
            continue
        m = re.match(r"^(\d+)_(.+)$", p.name)
        if m is None:
            continue
        names[int(m.group(1))] = m.group(2).replace("_", " ")
    return names


def load_model(checkpoint: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    if "config" not in checkpoint or checkpoint["config"] is None:
        raise ValueError("Checkpoint has no 'config'; retrain with current train.py.")
    cfg = OmegaConf.create(checkpoint["config"])
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (true_labels, pred_top1, pred_top5) as numpy arrays."""
    trues: List[int] = []
    top1: List[int] = []
    top5: List[np.ndarray] = []
    n_batches = len(loader)
    for bi, (video_batch, labels) in enumerate(loader, start=1):
        video_batch = video_batch.to(device)
        logits = model(video_batch)
        if isinstance(logits, tuple):  # aux-supervision models in eval still return logits
            logits = logits[0]
        trues.extend(labels.tolist())
        top1.extend(logits.argmax(dim=1).cpu().tolist())
        _, t5 = logits.topk(5, dim=1, largest=True, sorted=True)
        top5.extend(t5.cpu().numpy())
        if bi % max(1, n_batches // 10) == 0 or bi == n_batches:
            print(f"  inference {bi}/{n_batches} batches", flush=True)
    return np.array(trues), np.array(top1), np.array(top5)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    raw: Dict[str, Any] = torch.load(checkpoint_path, map_location=device)
    model = load_model(raw, device)

    pretrained_used = bool(raw.get("pretrained", cfg.model.pretrained))
    saved_cfg = raw.get("config") or {}
    image_size = int(saved_cfg.get("model", {}).get("image_size", 224))
    num_frames = int(raw.get("num_frames", cfg.dataset.num_frames))

    eval_transform = build_transforms(
        is_training=False, use_imagenet_norm=pretrained_used, image_size=image_size,
    )

    val_dir = Path(cfg.dataset.val_dir).resolve()
    val_samples = collect_video_samples(val_dir)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        val_samples = val_samples[: int(max_samples)]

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
    print(f"Validation samples: {len(val_dataset)}", flush=True)

    names = class_names_from_dir(val_dir)
    num_classes = int(cfg.model.get("num_classes", 33))

    trues, top1, top5 = collect_predictions(model, val_loader, device)

    overall_top1 = float((trues == top1).mean())
    top5_hit = np.array([t in row for t, row in zip(trues, top5)])
    overall_top5 = float(top5_hit.mean())

    # Confusion matrix: M[i, j] = #(true class i, predicted class j).
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(trues, top1):
        conf[t, p] += 1

    present = sorted(set(trues.tolist()))
    row_totals = conf.sum(axis=1)

    # ---- per-class accuracy (recall) -------------------------------------
    per_class = []
    for c in present:
        total = int(row_totals[c])
        correct = int(conf[c, c])
        acc = correct / total if total > 0 else 0.0
        per_class.append((c, names.get(c, f"class_{c}"), total, correct, acc))

    print(f"\n{'='*70}")
    print(f"Overall top-1: {overall_top1:.4f}   top-5: {overall_top5:.4f}")
    print(f"{'='*70}")

    print("\nPer-class accuracy — CLASS-INDEX ORDER (matches val-set bar position):")
    print(f"{'idx':>4} {'n':>5} {'acc':>7}  class")
    for c, name, total, correct, acc in per_class:
        bar = "#" * int(round(acc * 30))
        print(f"{c:>4} {total:>5} {acc:>7.3f}  {bar:<30} {name}")

    print("\nWorst 10 classes (sorted by accuracy):")
    for c, name, total, correct, acc in sorted(per_class, key=lambda x: x[4])[:10]:
        print(f"  [{c:>2}] {acc:.3f}  ({correct}/{total})  {name}")

    print("\nBest 10 classes:")
    for c, name, total, correct, acc in sorted(per_class, key=lambda x: -x[4])[:10]:
        print(f"  [{c:>2}] {acc:.3f}  ({correct}/{total})  {name}")

    # ---- top confused pairs ---------------------------------------------
    confusions: List[Tuple[int, int, int]] = []
    for i in present:
        for j in present:
            if i != j and conf[i, j] > 0:
                confusions.append((int(conf[i, j]), i, j))
    confusions.sort(reverse=True)
    print("\nTop 20 confused pairs (true -> predicted, count):")
    for count, i, j in confusions[:20]:
        frac = count / max(int(row_totals[i]), 1)
        print(
            f"  {count:>4} ({frac:5.1%} of class {i:>2})  "
            f"{names.get(i, str(i))}  ->  {names.get(j, str(j))}"
        )

    # ---- write outputs ---------------------------------------------------
    # If the checkpoint lives under a ``checkpoints/`` dir, write diagnostics
    # to the sibling ``analysis/`` dir (so outputs don't clutter the root).
    # Otherwise fall back to the checkpoint's parent (legacy behaviour).
    stem = checkpoint_path.stem
    ckpt_parent = checkpoint_path.parent
    if ckpt_parent.name == "checkpoints":
        out_dir = ckpt_parent.parent / "analysis"
        out_dir.mkdir(exist_ok=True)
    else:
        out_dir = ckpt_parent

    per_class_csv = out_dir / f"{stem}_per_class.csv"
    with per_class_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_idx", "class_name", "n_samples", "n_correct", "accuracy"])
        for c, name, total, correct, acc in per_class:
            w.writerow([c, name, total, correct, f"{acc:.4f}"])

    conf_csv = out_dir / f"{stem}_confusion.csv"
    with conf_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + [str(j) for j in present])
        for i in present:
            w.writerow([i] + [int(conf[i, j]) for j in present])

    # Row-normalised heatmap (recall view): each row sums to 1.
    sub = conf[np.ix_(present, present)].astype(np.float64)
    sub_norm = sub / np.clip(sub.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(sub_norm, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(present)))
    ax.set_yticks(range(len(present)))
    ax.set_xticklabels(present, rotation=90, fontsize=7)
    ax.set_yticklabels(present, fontsize=7)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(f"{stem}  row-normalised confusion  (top-1 {overall_top1:.4f})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    conf_png = out_dir / f"{stem}_confusion.png"
    fig.savefig(conf_png, dpi=120)
    plt.close(fig)

    print(f"\nWrote:\n  {per_class_csv}\n  {conf_csv}\n  {conf_png}")


if __name__ == "__main__":
    main()
