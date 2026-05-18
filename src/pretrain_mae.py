"""
Stage 1 — Masked Autoencoder pretraining on individual frames.

Usage (from repo root, after `uv sync`):

    python src/pretrain_mae.py experiment=mae_pretrain

No validation split: MAE reconstruction loss tracks training loss closely, and
the only meaningful transfer signal is the Stage-2 linear probe. Instead, we
log train recon loss per epoch and periodically snapshot the encoder.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Optional

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.frame_dataset import FrameDataset
from models.mae_vit import MaskedAutoencoderViT
from utils import (
    atomic_torch_save,
    build_transforms,
    capture_rng_state,
    finish_wandb,
    init_wandb,
    make_resume_hash,
    restore_rng_state,
    set_seed,
    wandb_log,
)


def build_mae_transforms(
    image_size: int = 224,
    rrc_scale_min: float = 0.5,
    color_jitter=(0.4, 0.4, 0.4),
) -> "object":
    """RandomResizedCrop [+ ColorJitter] + ToTensor + 0.5/0.5 norm. No hflip (SSv2 labels are direction-sensitive).

    Defaults preserve the original mae_pretrain recipe. The v2 recipe
    (He et al. 2022 Tab. 1e) passes ``rrc_scale_min=0.2`` and
    ``color_jitter=None`` to disable the jitter entirely.
    """
    from torchvision import transforms as T

    ops = [
        T.RandomResizedCrop(image_size, scale=(float(rrc_scale_min), 1.0), ratio=(3 / 4, 4 / 3)),
    ]
    if color_jitter is not None and any(float(v) > 0 for v in color_jitter):
        b, c, s = (float(color_jitter[0]), float(color_jitter[1]), float(color_jitter[2]))
        ops.append(T.ColorJitter(brightness=b, contrast=c, saturation=s))
    ops.extend([
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return T.Compose(ops)


def build_optimizer(model: nn.Module, base_lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW with no decay on 1-D params (bias, LayerNorm, CLS/mask tokens, pos-embeds)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "cls_token" in name or "mask_token" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=base_lr, betas=(0.9, 0.95))


def make_lr_lambda(total_steps: int, warmup_steps: int):
    def _fn(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return _fn


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        # Hard-fail rather than silently degrade to CPU. A pretraining run on CPU
        # is ~100× slower and produces useless wall-clock; the autonomous watchdog
        # will retry on exit≠0 until the driver is back. See incident on 2026-05-17
        # where an unnoticed CPU fallback burned ~24 h at epoch 458.
        raise RuntimeError(
            "training.device=cuda but torch.cuda.is_available() is False. "
            "Refusing to fall back to CPU. Check the NVIDIA driver / "
            "CUDA_VISIBLE_DEVICES, then relaunch."
        )
    device = torch.device(device_str)

    # --- data ---
    train_dir = Path(cfg.dataset.train_dir).resolve()
    aug_cfg = cfg.get("aug", {}) or {}
    cj = aug_cfg.get("color_jitter", (0.4, 0.4, 0.4))
    transform = build_mae_transforms(
        image_size=int(cfg.mae.image_size),
        rrc_scale_min=float(aug_cfg.get("rrc_scale_min", 0.5)),
        color_jitter=(None if cj is None else tuple(cj)),
    )
    dataset = FrameDataset(
        root_dir=train_dir,
        transform=transform,
        max_samples=cfg.dataset.get("max_samples"),
    )
    print(f"[mae] {len(dataset)} frames in {train_dir}")

    loader = DataLoader(
        dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(int(cfg.training.num_workers) > 0),
    )

    # --- model ---
    model = MaskedAutoencoderViT(
        img_size=int(cfg.mae.image_size),
        patch_size=int(cfg.mae.patch_size),
        embed_dim=int(cfg.mae.embed_dim),
        depth=int(cfg.mae.depth),
        num_heads=int(cfg.mae.num_heads),
        decoder_embed_dim=int(cfg.mae.decoder_embed_dim),
        decoder_depth=int(cfg.mae.decoder_depth),
        decoder_num_heads=int(cfg.mae.decoder_num_heads),
        mask_ratio=float(cfg.mae.mask_ratio),
        norm_pix_loss=bool(cfg.mae.norm_pix_loss),
        dec_keep_ratio=float(cfg.mae.get("dec_keep_ratio", 1.0)),
        drop_path=float(cfg.mae.get("drop_path", 0.0)),
        drop_path_schedule=str(cfg.mae.get("drop_path_schedule", "constant")),
        grad_checkpoint=bool(cfg.mae.get("grad_checkpoint", False)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[mae] model = {n_params:.1f}M params")

    # --- optim / sched / amp ---
    epochs = int(cfg.training.epochs)
    total_steps = epochs * len(loader)
    warmup_steps = int(cfg.training.get("warmup_epochs", 0)) * len(loader)

    batch_size = int(cfg.training.batch_size)
    base_lr = float(cfg.training.base_lr) * batch_size / 256.0
    optimizer = build_optimizer(model, base_lr=base_lr, weight_decay=float(cfg.training.weight_decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(total_steps, warmup_steps))

    amp_enabled = bool(cfg.training.get("amp", True)) and device.type == "cuda"
    amp_dtype_str = str(cfg.training.get("amp_dtype", "float16")).lower()
    amp_dtype = torch.bfloat16 if amp_dtype_str in ("bfloat16", "bf16") else torch.float16
    # bf16 has fp32-equivalent exponent range — no GradScaler needed (and not supported by it).
    scaler = GradScaler(device=device.type) if (amp_enabled and amp_dtype is torch.float16) else None
    grad_clip = float(cfg.training.get("grad_clip", 0.0))

    ckpt_path = Path(cfg.training.checkpoint_path).resolve()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_every = int(cfg.training.get("snapshot_every", 50))
    last_path = ckpt_path.with_name(ckpt_path.stem + "_last" + ckpt_path.suffix)

    init_wandb(cfg, default_run_name=ckpt_path.stem)

    # --- resume from last.pt if present and config matches ---
    cfg_hash = make_resume_hash(cfg)
    start_epoch = 0
    resume_enabled = bool(cfg.training.get("resume", True))
    if resume_enabled and last_path.exists():
        print(f"[mae] found resume file: {last_path}")
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state.get("cfg_hash") != cfg_hash:
            raise RuntimeError(
                f"Resume aborted: config hash mismatch.\n"
                f"  saved:   {state.get('cfg_hash')}\n"
                f"  current: {cfg_hash}\n"
                f"To start fresh, either delete {last_path} or pass training.resume=false."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"])
        if "rng" in state:
            restore_rng_state(state["rng"])
        print(f"[mae] resuming from epoch {start_epoch + 1}/{epochs}")
    elif not resume_enabled and last_path.exists():
        print(f"[mae] training.resume=false → ignoring {last_path}")

    # --- train ---
    avg: Optional[float] = None
    for epoch in range(start_epoch, epochs):
        model.train()
        running, seen = 0.0, 0
        t0 = time.time()
        bar = tqdm(loader, desc=f"[{epoch + 1}/{epochs}] mae", leave=False, dynamic_ncols=True)
        for imgs in bar:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            stepped = True
            if amp_enabled and scaler is not None:
                # fp16 + GradScaler path
                with autocast(device_type=device.type, dtype=amp_dtype):
                    loss, _, _ = model(imgs)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                prev = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= prev
            elif amp_enabled:
                # bf16 path: no scaler, no overflow handling
                with autocast(device_type=device.type, dtype=amp_dtype):
                    loss, _, _ = model(imgs)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            else:
                loss, _, _ = model(imgs)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            if stepped:
                scheduler.step()

            running += float(loss.item()) * imgs.size(0)
            seen += imgs.size(0)
            bar.set_postfix(loss=running / max(1, seen), lr=optimizer.param_groups[0]["lr"])

        dt = (time.time() - t0) / 60.0
        avg = running / max(1, seen)
        print(f"Epoch {epoch + 1}/{epochs} | mae loss {avg:.4f} | {dt:.2f} min")
        wandb_log(
            {
                "mae/train_loss": avg,
                "mae/lr": optimizer.param_groups[0]["lr"],
                "mae/epoch_minutes": dt,
                "epoch": epoch + 1,
            },
            step=epoch + 1,
        )

        # Per-epoch resumable snapshot (full state, atomic, overwritten).
        atomic_torch_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": epoch + 1,
                "cfg_hash": cfg_hash,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "rng": capture_rng_state(),
                "mae_train_loss": avg,
            },
            last_path,
        )

        # Periodic snapshot + always keep latest encoder-only file.
        if (epoch + 1) % snapshot_every == 0 or (epoch + 1) == epochs:
            atomic_torch_save(
                {
                    "encoder_state_dict": model.encoder_state_dict(),
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "epoch": epoch + 1,
                    "mae_train_loss": avg,
                },
                ckpt_path,
            )
            print(f"  Saved encoder to {ckpt_path} (epoch {epoch + 1})")

    if avg is None:
        print(f"Nothing to do: resume position ({start_epoch}) is already at epochs ({epochs}).")
    else:
        print(f"Done. Final MAE loss: {avg:.4f}")
    finish_wandb()


if __name__ == "__main__":
    main()
