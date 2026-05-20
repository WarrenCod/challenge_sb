"""Train a video classifier on folders of frames.

Run from the repo root:
    python src/train.py experiment=baseline_from_scratch

Pick an experiment under configs/experiment/. Override anything on the CLI, e.g.:
    python src/train.py experiment=baseline_from_scratch training.epochs=20
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from models.cnn_baseline import CNNBaseline
from models.vit_classifier import ViTClassifier
from utils import (
    atomic_torch_save,
    build_transforms,
    capture_rng_state,
    make_resume_hash,
    restore_rng_state,
    set_seed,
)


def build_model(cfg: DictConfig) -> nn.Module:
    """Construct the model named by cfg.model.name. Add new branches here."""
    name = cfg.model.name
    num_classes = int(cfg.model.num_classes)
    if name == "cnn_baseline":
        return CNNBaseline(num_classes=num_classes, pretrained=bool(cfg.model.pretrained))
    if name == "vit_classifier":
        return ViTClassifier(
            num_classes=num_classes,
            embed_dim=int(cfg.model.get("embed_dim", 192)),
            depth=int(cfg.model.get("depth", 12)),
            num_heads=int(cfg.model.get("num_heads", 3)),
            patch_size=int(cfg.model.get("patch_size", 14)),
            img_size=int(cfg.model.get("img_size", 224)),
            drop_path_rate=float(cfg.model.get("drop_path_rate", 0.0)),
            use_projector=bool(cfg.model.get("use_projector", False)),
        )
    raise ValueError(f"Unknown model.name: {name}")


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device,
                    amp: bool, amp_dtype: torch.dtype, grad_clip: float, label: str
                    ) -> Tuple[float, float]:
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    nan_streak, MAX_NAN_STREAK = 0, 20

    for video, labels in tqdm(loader, desc=f"{label} train", leave=False, dynamic_ncols=True):
        video = video.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if amp:
            with autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(video)
                loss = loss_fn(logits, labels)
        else:
            logits = model(video)
            loss = loss_fn(logits, labels)

        if not torch.isfinite(loss):
            nan_streak += 1
            if nan_streak >= MAX_NAN_STREAK:
                raise RuntimeError(f"Training diverged: {nan_streak} consecutive non-finite losses.")
            continue
        nan_streak = 0

        stepped = True
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= prev_scale
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None and stepped:
            scheduler.step()

        bs = video.size(0)
        running_loss += float(loss.item()) * bs
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += bs

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_epoch(model, loader, loss_fn, device, amp: bool, amp_dtype: torch.dtype,
                   label: str) -> Tuple[float, float]:
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for video, labels in tqdm(loader, desc=f"{label} val", leave=False, dynamic_ncols=True):
        video = video.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if amp:
            with autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(video)
                loss = loss_fn(logits, labels)
        else:
            logits = model(video)
            loss = loss_fn(logits, labels)
        running_loss += float(loss.item()) * labels.size(0)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += labels.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    train_dir = Path(cfg.dataset.train_dir).resolve()
    val_dir = Path(cfg.dataset.val_dir).resolve()

    # train/ historically contains extra class folders absent from val/. Keep only
    # the canonical classes (set by val/) so the CE signal isn't poisoned.
    canonical = {p.name for p in val_dir.iterdir() if p.is_dir()}
    train_samples = [s for s in collect_video_samples(train_dir) if s[0].parent.name in canonical]
    val_samples = collect_video_samples(val_dir)

    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        train_samples = train_samples[: int(max_samples)]
        val_samples = val_samples[: int(max_samples)]
    print(f"[train] {len(train_samples)} train videos, {len(val_samples)} val videos", flush=True)

    use_imagenet_norm = bool(cfg.model.get("pretrained", False))
    train_tf = build_transforms(is_training=True, use_imagenet_norm=use_imagenet_norm)
    eval_tf = build_transforms(is_training=False, use_imagenet_norm=use_imagenet_norm)

    train_ds = VideoFrameDataset(train_dir, int(cfg.dataset.num_frames),
                                 transform=train_tf, sample_list=train_samples)
    val_ds = VideoFrameDataset(val_dir, int(cfg.dataset.num_frames),
                               transform=eval_tf, sample_list=val_samples)

    use_weighted = bool(cfg.training.get("weighted_sampler", False))
    if use_weighted:
        labels = [s[1] for s in train_samples]
        counts = Counter(labels)
        sample_weights = torch.tensor([1.0 / counts[l] for l in labels])
        sampler = torch.utils.data.WeightedRandomSampler(sample_weights, len(sample_weights))
        train_loader = DataLoader(train_ds, batch_size=int(cfg.training.batch_size),
                                  sampler=sampler, num_workers=int(cfg.training.num_workers),
                                  pin_memory=(device.type == "cuda"))
    else:
        train_loader = DataLoader(train_ds, batch_size=int(cfg.training.batch_size), shuffle=True,
                                  num_workers=int(cfg.training.num_workers),
                                  pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=int(cfg.training.batch_size), shuffle=False,
                            num_workers=int(cfg.training.num_workers),
                            pin_memory=(device.type == "cuda"))

    model = build_model(cfg).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(cfg.training.get("label_smoothing", 0.0)))

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=float(cfg.training.lr),
                                  weight_decay=float(cfg.training.get("weight_decay", 0.0)))

    total_steps = int(cfg.training.epochs) * len(train_loader)
    warmup_steps = int(cfg.training.get("warmup_epochs", 0)) * len(train_loader)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    amp = bool(cfg.training.get("amp", False)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg.training.get("amp_dtype", "fp16")).lower() in ("bf16", "bfloat16") else torch.float16
    scaler = GradScaler(device=device.type) if (amp and amp_dtype == torch.float16) else None

    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    last_path = checkpoint_path.with_name(checkpoint_path.stem + "_last" + checkpoint_path.suffix)

    # Resume from _last.pt if config hash matches.
    cfg_hash = make_resume_hash(cfg)
    start_epoch, best_val_acc = 0, 0.0
    if bool(cfg.training.get("resume", True)) and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state.get("cfg_hash") != cfg_hash:
            raise RuntimeError(
                f"Resume aborted: config hash mismatch.\n"
                f"  saved:   {state.get('cfg_hash')}\n  current: {cfg_hash}\n"
                f"Delete {last_path} or pass training.resume=false to start fresh."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"])
        best_val_acc = float(state.get("best_val_accuracy", 0.0))
        if "rng" in state:
            restore_rng_state(state["rng"])
        print(f"[train] resuming from epoch {start_epoch + 1}/{cfg.training.epochs} (best so far {best_val_acc:.4f})")

    for epoch in range(start_epoch, int(cfg.training.epochs)):
        label = f"[{epoch + 1}/{cfg.training.epochs}]"
        train_loss, train_acc = train_one_epoch(
            model, train_loader, loss_fn, optimizer, scheduler, scaler, device,
            amp=amp, amp_dtype=amp_dtype,
            grad_clip=float(cfg.training.get("grad_clip", 0.0)), label=label,
        )
        val_loss, val_acc = evaluate_epoch(model, val_loader, loss_fn, device,
                                           amp=amp, amp_dtype=amp_dtype, label=label)

        print(f"Epoch {epoch + 1}/{cfg.training.epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}", flush=True)

        # Divergence guard: don't overwrite _last with a poisoned state.
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            print(f"[train] non-finite loss at epoch {epoch + 1}; exiting 2 for watchdog respawn.", flush=True)
            raise SystemExit(2)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            atomic_torch_save({
                "model_state_dict": model.state_dict(),
                "model_name": cfg.model.name,
                "num_classes": int(cfg.model.num_classes),
                "num_frames": int(cfg.dataset.num_frames),
                "pretrained": use_imagenet_norm,
                "val_accuracy": val_acc,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }, checkpoint_path)
            print(f"  Saved new best to {checkpoint_path} (val acc={val_acc:.4f})", flush=True)

        atomic_torch_save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch + 1,
            "cfg_hash": cfg_hash,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "rng": capture_rng_state(),
            "best_val_accuracy": best_val_acc,
        }, last_path)

    print(f"Done. Best validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
