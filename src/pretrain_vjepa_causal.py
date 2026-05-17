"""Stage 1 — Causal V-JEPA pretraining.

Predicts EMA-target features of a FUTURE clip from CONTEXT features of a PAST
clip, both sampled from the same video. SSL pretext is temporally causal,
which aligns with the "What Happens Next?" downstream task.

Saves the EMA target encoder under `encoder_state_dict` in the same key layout
as VJEPA / MAE / iBOT, so Stage 2 loads it via the existing ViTMAEEncoder.

Usage:
    python src/pretrain_vjepa_causal.py experiment=vjepa_pretrain_v9_causal
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.vjepa_causal_dataset import CausalVJEPADataset
from dataset.vjepa_dataset import VJEPAClipAug, VJEPAClipAugMild, VJEPAClipAugMinimal
from models.vjepa_causal import CausalVJEPA
from utils import (
    atomic_torch_save,
    capture_rng_state,
    finish_wandb,
    init_wandb,
    make_resume_hash,
    restore_rng_state,
    set_seed,
    wandb_log,
)


def build_optimizer(model: nn.Module, base_lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim <= 1
            or name.endswith(".bias")
            or "cls_token" in name
            or "mask_token" in name
            or "pos_embed" in name
            or "dt_embed" in name
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=base_lr, betas=(0.9, 0.95))


def cosine_schedule(
    base: float,
    final: float,
    n_epochs: int,
    niter_per_ep: int,
    warmup_epochs: int = 0,
    start_warmup: float = 0.0,
) -> np.ndarray:
    warmup_iters = warmup_epochs * niter_per_ep
    total_iters = n_epochs * niter_per_ep
    warmup = np.linspace(start_warmup, base, max(1, warmup_iters)) if warmup_iters > 0 else np.array([], dtype=float)
    cos_iters = total_iters - warmup_iters
    if cos_iters > 0:
        steps = np.arange(cos_iters)
        cosine = final + 0.5 * (base - final) * (1 + np.cos(np.pi * steps / cos_iters))
    else:
        cosine = np.array([], dtype=float)
    return np.concatenate([warmup, cosine])


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # --- data ---
    train_dir = Path(cfg.dataset.train_dir).resolve()
    aug_kind = str(cfg.vjepa.get("aug", "mild"))
    image_size = int(cfg.vjepa.image_size)
    if aug_kind == "minimal":
        aug = VJEPAClipAugMinimal(image_size=image_size)
    elif aug_kind == "mild":
        aug = VJEPAClipAugMild(image_size=image_size)
    elif aug_kind == "clip":
        aug = VJEPAClipAug(image_size=image_size)
    else:
        raise ValueError(f"vjepa.aug must be 'clip', 'mild' or 'minimal'; got {aug_kind!r}")

    dataset = CausalVJEPADataset(
        root_dir=train_dir,
        num_frames=int(cfg.vjepa.num_frames),
        clip_transform=aug,
        gap_min=int(cfg.vjepa.get("gap_min", 1)),
        gap_max=int(cfg.vjepa.get("gap_max", 8)),
    )
    if cfg.dataset.get("max_samples") is not None:
        dataset.samples = dataset.samples[: int(cfg.dataset.max_samples)]
    print(f"[causal] {len(dataset)} videos in {train_dir}")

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
    aux_weight = float(cfg.vjepa.get("aux_weight", 0.0))
    model = CausalVJEPA(
        variant=str(cfg.vjepa.variant),
        image_size=image_size,
        predictor_dim=int(cfg.vjepa.predictor_dim),
        predictor_depth=int(cfg.vjepa.predictor_depth),
        predictor_heads=int(cfg.vjepa.predictor_heads),
        num_frames=int(cfg.vjepa.num_frames),
        tubelet_size=int(cfg.vjepa.get("tubelet_size", 2)),
        patch_size=int(cfg.vjepa.get("patch_size", 16)),
        loss_beta=float(cfg.training.loss_beta),
        pixel_weight=float(cfg.vjepa.get("pixel_weight", 0.2)),
        aux_weight=aux_weight,
        aux_num_classes=int(cfg.get("num_classes", 33)),
    ).to(device)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    n_total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[causal] trainable = {n_train:.1f}M  | total = {n_total:.1f}M  | aux={aux_weight}")

    # --- optim / sched ---
    epochs = int(cfg.training.epochs)
    n_iter = len(loader)
    base_lr = float(cfg.training.base_lr) * int(cfg.training.batch_size) / 256.0
    optimizer = build_optimizer(model, base_lr=base_lr, weight_decay=float(cfg.training.weight_decay))

    lr_sched = cosine_schedule(
        base=base_lr,
        final=float(cfg.training.get("final_lr", 1.0e-6)),
        n_epochs=epochs,
        niter_per_ep=n_iter,
        warmup_epochs=int(cfg.training.warmup_epochs),
        start_warmup=0.0,
    )
    momentum_sched = cosine_schedule(
        base=float(cfg.training.ema_momentum_start),
        final=float(cfg.training.ema_momentum_end),
        n_epochs=epochs,
        niter_per_ep=n_iter,
    )

    amp_enabled = bool(cfg.training.get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16

    ckpt_path = Path(cfg.training.checkpoint_path).resolve()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_path.with_name(ckpt_path.stem + "_last" + ckpt_path.suffix)

    max_nonfinite_streak = int(cfg.training.get("max_nonfinite_streak", 50))
    es_patience = int(cfg.training.get("early_stop_patience", 25))
    es_min_delta = float(cfg.training.get("early_stop_min_delta", 1.0e-4))
    es_min_epochs = int(cfg.training.get("early_stop_min_epochs", 60))

    init_wandb(cfg, default_run_name=ckpt_path.stem)

    # --- resume ---
    cfg_hash = make_resume_hash(cfg, keys=("dataset", "training", "vjepa"))
    start_epoch = 0
    best_loss = float("inf")
    epochs_since_improve = 0
    resume_enabled = bool(cfg.training.get("resume", True))
    if resume_enabled and last_path.exists():
        print(f"[causal] found resume file: {last_path}")
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state.get("cfg_hash") != cfg_hash:
            raise RuntimeError(
                f"Resume aborted: config hash mismatch.\n"
                f"  saved:   {state.get('cfg_hash')}\n"
                f"  current: {cfg_hash}\n"
                f"To start fresh, delete {last_path} or pass training.resume=false."
            )
        model.context_encoder.load_state_dict(state["context_encoder"])
        model.target_encoder.load_state_dict(state["target_encoder"])
        model.predictor.load_state_dict(state["predictor"])
        optimizer.load_state_dict(state["optimizer"])
        if "aux_head" in state and model.aux_head is not None:
            model.aux_head.load_state_dict(state["aux_head"])
        start_epoch = int(state["epoch"])
        best_loss = float(state.get("best_loss", float("inf")))
        epochs_since_improve = int(state.get("epochs_since_improve", 0))
        if "rng" in state:
            restore_rng_state(state["rng"])
        print(
            f"[causal] resuming from epoch {start_epoch + 1}/{epochs} "
            f"(best_loss={best_loss:.4f}, no_improve={epochs_since_improve})"
        )
    elif not resume_enabled and last_path.exists():
        print(f"[causal] training.resume=false → ignoring {last_path}")

    grad_clip = float(cfg.training.get("grad_clip", 3.0))

    avg_loss: Optional[float] = None
    nonfinite_streak = 0
    for epoch in range(start_epoch, epochs):
        model.train()
        model.target_encoder.eval()
        running = {"loss": 0.0, "loss_jepa": 0.0, "loss_pix": 0.0, "loss_aux": 0.0,
                   "cos": 0.0, "tgt_std": 0.0}
        seen = 0
        nonfinite_this_epoch = 0
        t0 = time.time()
        bar = tqdm(loader, desc=f"[{epoch + 1}/{epochs}] causal", leave=False, dynamic_ncols=True)
        for it, batch in enumerate(bar):
            past, future, labels = batch
            past = past.to(device, non_blocking=True)
            future = future.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            global_step = epoch * n_iter + it
            for pg in optimizer.param_groups:
                pg["lr"] = lr_sched[global_step]

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(past, future, labels=labels)
                loss = out["loss"]

            if not torch.isfinite(loss):
                nonfinite_this_epoch += 1
                nonfinite_streak += 1
                if nonfinite_streak >= max_nonfinite_streak:
                    raise RuntimeError(
                        f"Causal V-JEPA aborted: {nonfinite_streak} non-finite steps in a row "
                        f"(epoch {epoch + 1}, iter {it})."
                    )
                continue
            nonfinite_streak = 0

            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            model.ema_step(float(momentum_sched[global_step]))

            b = past.shape[0]
            running["loss"] += float(loss.item()) * b
            running["loss_jepa"] += float(out["loss_jepa"].item()) * b
            running["loss_pix"] += float(out["loss_pix"].item()) * b
            running["loss_aux"] += float(out["loss_aux"].item()) * b
            running["cos"] += float(out["cos_sim"].item()) * b
            running["tgt_std"] += float(out["target_std"].item()) * b
            seen += b
            bar.set_postfix(
                loss=running["loss"] / max(1, seen),
                Lj=running["loss_jepa"] / max(1, seen),
                Lp=running["loss_pix"] / max(1, seen),
                La=running["loss_aux"] / max(1, seen),
                cos=running["cos"] / max(1, seen),
                lr=optimizer.param_groups[0]["lr"],
            )

        dt = (time.time() - t0) / 60.0
        avg_loss = running["loss"] / max(1, seen) if seen > 0 else float("nan")
        avg_loss_jepa = running["loss_jepa"] / max(1, seen) if seen > 0 else float("nan")
        avg_loss_pix = running["loss_pix"] / max(1, seen) if seen > 0 else float("nan")
        avg_loss_aux = running["loss_aux"] / max(1, seen) if seen > 0 else float("nan")
        avg_cos = running["cos"] / max(1, seen) if seen > 0 else float("nan")
        avg_tgt = running["tgt_std"] / max(1, seen) if seen > 0 else float("nan")
        loss_finite = bool(np.isfinite(avg_loss))

        improved = loss_finite and (avg_loss < best_loss - es_min_delta)
        if improved:
            best_loss = avg_loss
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        print(
            f"Epoch {epoch + 1}/{epochs} | loss {avg_loss:.4f} "
            f"(L_jepa {avg_loss_jepa:.4f}, L_pix {avg_loss_pix:.4f}, L_aux {avg_loss_aux:.4f}) "
            f"| cos {avg_cos:.4f} | tgt_std {avg_tgt:.4f} | {dt:.2f} min "
            f"| best {best_loss:.4f} (no_improve={epochs_since_improve}) "
            f"| nonfinite {nonfinite_this_epoch}"
        )
        wandb_log(
            {
                "causal/loss": avg_loss,
                "causal/loss_jepa": avg_loss_jepa,
                "causal/loss_pix": avg_loss_pix,
                "causal/loss_aux": avg_loss_aux,
                "causal/cos_sim": avg_cos,
                "causal/target_std": avg_tgt,
                "causal/lr": optimizer.param_groups[0]["lr"],
                "causal/ema_momentum": float(momentum_sched[(epoch + 1) * n_iter - 1]),
                "causal/epoch_minutes": dt,
                "causal/best_loss": best_loss,
                "causal/nonfinite_steps": nonfinite_this_epoch,
                "epoch": epoch + 1,
            },
            step=epoch + 1,
        )

        if loss_finite:
            snapshot = {
                "context_encoder": model.context_encoder.state_dict(),
                "target_encoder": model.target_encoder.state_dict(),
                "predictor": model.predictor.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "cfg_hash": cfg_hash,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "rng": capture_rng_state(),
                "vjepa_train_loss": avg_loss,
                "best_loss": best_loss,
                "epochs_since_improve": epochs_since_improve,
            }
            if model.aux_head is not None:
                snapshot["aux_head"] = model.aux_head.state_dict()
            atomic_torch_save(snapshot, last_path)
        else:
            print(f"  Skipping {last_path.name} update (non-finite epoch loss).")

        if improved:
            atomic_torch_save(
                {
                    "encoder_state_dict": model.target_encoder.encoder_state_dict(),
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "epoch": epoch + 1,
                    "vjepa_train_loss": avg_loss,
                },
                ckpt_path,
            )
            print(f"  New best loss {avg_loss:.4f} → saved target encoder to {ckpt_path}")

        if (epoch + 1) >= es_min_epochs and epochs_since_improve >= es_patience:
            print(
                f"Early stop at epoch {epoch + 1}: no improvement > {es_min_delta:g} "
                f"for {epochs_since_improve} epochs (best={best_loss:.4f})."
            )
            break

    if avg_loss is None:
        print(f"Nothing to do: resume position ({start_epoch}) is already at epochs ({epochs}).")
    else:
        print(f"Done. Best causal V-JEPA loss: {best_loss:.4f} | last epoch loss: {avg_loss:.4f}")
    finish_wandb()


if __name__ == "__main__":
    main()
