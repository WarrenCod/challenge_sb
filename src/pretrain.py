"""LeWM self-supervised pretraining on all available video frames.

Uses train + val + test splits (no labels used — pure predictive pretraining).
Saves an encoder-only checkpoint at lewm_pretrain.pt for use by probe.py.

Run from the repo root:
    python src/pretrain.py

Override on the CLI:
    python src/pretrain.py training.epochs=50 training.batch_size=64
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from models.lewm import LeWM
from utils import atomic_torch_save, build_transforms, capture_rng_state, restore_rng_state, set_seed


def _collect_all_splits(cfg: DictConfig) -> List[Tuple]:
    """Collect all videos from train, val, and test (no labels needed)."""
    samples: List[Tuple] = []
    for split_key in ("train_dir", "val_dir"):
        d = Path(cfg.dataset[split_key]).resolve()
        if d.exists():
            samples.extend(collect_video_samples(d))
    # Test has no class subfolders — collect video dirs directly with dummy label 0
    test_dir = Path(cfg.dataset.test_dir).resolve()
    if test_dir.exists():
        for video_dir in sorted(test_dir.iterdir()):
            if video_dir.is_dir():
                samples.append((video_dir, 0))
    return samples


def train_one_epoch(
    model: LeWM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: GradScaler | None,
    device: torch.device,
    amp: bool,
    amp_dtype: torch.dtype,
    grad_clip: float,
    label: str,
) -> dict:
    model.train()
    totals = {"loss": 0.0, "pred_loss": 0.0, "sigreg_loss": 0.0}
    n = 0
    nan_streak, MAX_NAN = 0, 20

    for video, _ in tqdm(loader, desc=f"{label} pretrain", leave=False, dynamic_ncols=True):
        video = video.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if amp:
            with autocast(device_type=device.type, dtype=amp_dtype):
                out = model(video)
        else:
            out = model(video)

        loss = out["loss"]
        if not torch.isfinite(loss):
            nan_streak += 1
            if nan_streak >= MAX_NAN:
                raise RuntimeError(f"Pretraining diverged: {nan_streak} consecutive non-finite losses.")
            continue
        nan_streak = 0

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= prev_scale
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            stepped = True

        if stepped:
            scheduler.step()

        bs = video.size(0)
        for k in totals:
            totals[k] += float(out[k].item()) * bs
        n += bs

    return {k: v / max(n, 1) for k, v in totals.items()}


@hydra.main(version_base=None, config_path="configs", config_name="pretrain_config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # --- Data (all splits, no label filtering) ---
    all_samples = _collect_all_splits(cfg)
    max_s = cfg.dataset.get("max_samples")
    if max_s is not None:
        all_samples = all_samples[: int(max_s)]
    print(f"[pretrain] {len(all_samples)} total video clips", flush=True)

    # Use val-only transform (no augmentations — faithful to LeWM paper)
    tf = build_transforms(is_training=False, use_imagenet_norm=False)

    # Dummy root — VideoFrameDataset uses the absolute paths in sample_list
    train_dir = Path(cfg.dataset.train_dir).resolve()
    ds = VideoFrameDataset(train_dir, int(cfg.dataset.num_frames),
                           transform=tf, sample_list=all_samples)
    loader = DataLoader(ds, batch_size=int(cfg.training.batch_size), shuffle=True,
                        num_workers=int(cfg.training.num_workers),
                        pin_memory=(device.type == "cuda"),
                        persistent_workers=int(cfg.training.num_workers) > 0,
                        prefetch_factor=3 if int(cfg.training.num_workers) > 0 else None)

    # --- Model ---
    model = LeWM(
        embed_dim=int(cfg.model.embed_dim),
        enc_depth=int(cfg.model.enc_depth),
        enc_heads=int(cfg.model.enc_heads),
        patch_size=int(cfg.model.patch_size),
        img_size=int(cfg.model.img_size),
        drop_path_rate=float(cfg.model.drop_path_rate),
        pred_depth=int(cfg.model.pred_depth),
        pred_heads=int(cfg.model.pred_heads),
        pred_ff_dim=int(cfg.model.pred_ff_dim),
        pred_dropout=float(cfg.model.pred_dropout),
        sigreg_lambda=float(cfg.model.sigreg_lambda),
        sigreg_num_proj=int(cfg.model.sigreg_num_proj),
        sigreg_num_knots=int(cfg.model.sigreg_num_knots),
        context_len=int(cfg.model.context_len),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[pretrain] model params: {total_params / 1e6:.1f}M", flush=True)

    # --- Optimizer & schedule ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
        betas=(0.9, 0.999),
    )

    total_steps = int(cfg.training.epochs) * len(loader)
    warmup_steps = int(cfg.training.warmup_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    amp = bool(cfg.training.amp) and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if str(cfg.training.get("amp_dtype", "bf16")).lower() in ("bf16", "bfloat16")
        else torch.float16
    )
    scaler = GradScaler(device=device.type) if (amp and amp_dtype == torch.float16) else None

    # --- Resume ---
    ckpt_path = Path(cfg.training.checkpoint_path).resolve()
    last_path = ckpt_path.with_name(ckpt_path.stem + "_last" + ckpt_path.suffix)
    start_epoch = 0

    if bool(cfg.training.resume) and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"])
        if "rng" in state:
            restore_rng_state(state["rng"])
        print(f"[pretrain] resuming from epoch {start_epoch + 1}/{cfg.training.epochs}")

    # --- Training loop ---
    best_pred_loss = float("inf")

    for epoch in range(start_epoch, int(cfg.training.epochs)):
        label = f"[{epoch + 1}/{cfg.training.epochs}]"
        metrics = train_one_epoch(
            model, loader, optimizer, scheduler, scaler, device,
            amp=amp, amp_dtype=amp_dtype,
            grad_clip=float(cfg.training.grad_clip), label=label,
        )
        lr_now = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else float(cfg.training.lr)

        print(
            f"Epoch {epoch + 1}/{cfg.training.epochs} | "
            f"loss {metrics['loss']:.4f} | "
            f"pred {metrics['pred_loss']:.4f} | "
            f"sigreg {metrics['sigreg_loss']:.4f} | "
            f"lr {lr_now:.2e}",
            flush=True,
        )

        if not math.isfinite(metrics["loss"]):
            print("[pretrain] non-finite loss; exiting 2 for watchdog.", flush=True)
            raise SystemExit(2)

        # Save best encoder checkpoint (lowest pred_loss as proxy for representation quality)
        if metrics["pred_loss"] < best_pred_loss:
            best_pred_loss = metrics["pred_loss"]
            atomic_torch_save(
                {
                    "encoder_state_dict": model.vit.state_dict(),
                    "projector_state_dict": model.projector.state_dict(),
                    "embed_dim": int(cfg.model.embed_dim),
                    "enc_depth": int(cfg.model.enc_depth),
                    "enc_heads": int(cfg.model.enc_heads),
                    "patch_size": int(cfg.model.patch_size),
                    "img_size": int(cfg.model.img_size),
                    "pred_loss": metrics["pred_loss"],
                    "epoch": epoch + 1,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                },
                ckpt_path,
            )
            print(f"  Saved best encoder to {ckpt_path} (pred_loss={metrics['pred_loss']:.4f})", flush=True)

        # Crash-safe resume checkpoint
        atomic_torch_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": epoch + 1,
                "rng": capture_rng_state(),
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            last_path,
        )

    print(f"Done. Best pred_loss: {best_pred_loss:.4f}. Encoder saved to {ckpt_path}")


if __name__ == "__main__":
    main()
