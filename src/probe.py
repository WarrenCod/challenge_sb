"""Train a classification head on top of a frozen LeWM-pretrained encoder.

Loads encoder weights from a lewm_pretrain.pt checkpoint, attaches the same
ViTClassifier head (AttentivePool + Linear), and trains only the head.
Saves a standard checkpoint compatible with evaluate.py and create_submission.py.

Run from the repo root:
    python src/probe.py pretrain_checkpoint=lewm_pretrain.pt

Optional: unfreeze encoder after head warmup:
    python src/probe.py pretrain_checkpoint=lewm_pretrain.pt training.finetune_epochs=20
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from models.vit_classifier import ViTClassifier
from utils import atomic_torch_save, build_transforms, set_seed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_loaders(cfg: DictConfig, device: torch.device):
    train_dir = Path(cfg.dataset.train_dir).resolve()
    val_dir = Path(cfg.dataset.val_dir).resolve()

    canonical = {p.name for p in val_dir.iterdir() if p.is_dir()}
    train_samples = [s for s in collect_video_samples(train_dir) if s[0].parent.name in canonical]
    val_samples = collect_video_samples(val_dir)

    max_s = cfg.dataset.get("max_samples")
    if max_s is not None:
        train_samples = train_samples[: int(max_s)]
        val_samples = val_samples[: int(max_s)]
    print(f"[probe] {len(train_samples)} train / {len(val_samples)} val videos", flush=True)

    tf = build_transforms(is_training=False, use_imagenet_norm=False)

    train_ds = VideoFrameDataset(train_dir, int(cfg.dataset.num_frames),
                                 transform=tf, sample_list=train_samples)
    val_ds = VideoFrameDataset(val_dir, int(cfg.dataset.num_frames),
                               transform=tf, sample_list=val_samples)

    labels = [s[1] for s in train_samples]
    counts = Counter(labels)
    sample_weights = torch.tensor([1.0 / counts[l] for l in labels])
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    bs = int(cfg.training.batch_size)
    nw = int(cfg.training.num_workers)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler,
                              num_workers=nw, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=nw, pin_memory=pin)
    return train_loader, val_loader


def _make_optimizer_and_scheduler(
    model: ViTClassifier,
    cfg: DictConfig,
    total_steps: int,
    warmup_steps: int,
    frozen: bool,
):
    if frozen:
        params = list(model.pool.parameters()) + list(model.head.parameters())
    else:
        params = [
            {"params": model.encoder.parameters(), "lr": float(cfg.training.finetune_encoder_lr)},
            {"params": list(model.pool.parameters()) + list(model.head.parameters()),
             "lr": float(cfg.training.lr)},
        ]
    optimizer = torch.optim.AdamW(params, lr=float(cfg.training.lr),
                                  weight_decay=float(cfg.training.weight_decay))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def run_epoch(model, loader, loss_fn, optimizer, scheduler, scaler,
              device, amp, amp_dtype, grad_clip, train: bool, label: str):
    model.train(train)
    running_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for video, labels in tqdm(loader, desc=label, leave=False, dynamic_ncols=True):
            video = video.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            if amp:
                with autocast(device_type=device.type, dtype=amp_dtype):
                    logits = model(video)
                    loss = loss_fn(logits, labels)
            else:
                logits = model(video)
                loss = loss_fn(logits, labels)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    prev = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev:
                        scheduler.step()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    scheduler.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += bs

    return running_loss / max(total, 1), correct / max(total, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    # --- Load pretrained encoder checkpoint ---
    pretrain_ckpt_path = cfg.get("pretrain_checkpoint", "lewm_pretrain.pt")
    pretrain_ckpt = torch.load(
        Path(pretrain_ckpt_path).resolve(), map_location=device, weights_only=False
    )
    enc_cfg = pretrain_ckpt.get("config", {}).get("model", {})
    embed_dim = int(pretrain_ckpt.get("embed_dim", enc_cfg.get("embed_dim", 192)))
    enc_depth = int(pretrain_ckpt.get("enc_depth", enc_cfg.get("enc_depth", 12)))
    enc_heads = int(pretrain_ckpt.get("enc_heads", enc_cfg.get("enc_heads", 3)))
    patch_size = int(pretrain_ckpt.get("patch_size", enc_cfg.get("patch_size", 14)))
    img_size = int(pretrain_ckpt.get("img_size", enc_cfg.get("img_size", 224)))

    num_classes = int(cfg.get("num_classes", 33))
    model = ViTClassifier(
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=enc_depth,
        num_heads=enc_heads,
        patch_size=patch_size,
        img_size=img_size,
        use_projector=True,  # probe on post-projector embedding z_t (paper §3 + eval code)
    ).to(device)

    # Load encoder + projector weights from pretrain checkpoint.
    # The paper probes z_t = projector(CLS_token), not the raw CLS token.
    model.encoder.load_state_dict(pretrain_ckpt["encoder_state_dict"], strict=True)
    model.projector.load_state_dict(pretrain_ckpt["projector_state_dict"], strict=True)
    print(f"[probe] loaded encoder + projector from {pretrain_ckpt_path} "
          f"(epoch {pretrain_ckpt.get('epoch', '?')}, "
          f"pred_loss {pretrain_ckpt.get('pred_loss', float('nan')):.4f})", flush=True)

    # --- Data ---
    train_loader, val_loader = _build_loaders(cfg, device)

    amp = bool(cfg.training.get("amp", False)) and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if str(cfg.training.get("amp_dtype", "bf16")).lower() in ("bf16", "bfloat16")
        else torch.float16
    )
    scaler = GradScaler(device=device.type) if (amp and amp_dtype == torch.float16) else None
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(cfg.training.get("label_smoothing", 0.0)))
    grad_clip = float(cfg.training.get("grad_clip", 1.0))

    ckpt_path = Path(cfg.training.checkpoint_path).resolve()
    # Embed a minimal config so evaluate.py / create_submission.py can rebuild the model
    probe_cfg_for_ckpt = {
        "model": {
            "name": "vit_classifier",
            "num_classes": num_classes,
            "embed_dim": embed_dim,
            "depth": enc_depth,
            "num_heads": enc_heads,
            "patch_size": patch_size,
            "img_size": img_size,
            "drop_path_rate": 0.0,
            "use_projector": True,  # must match model at load time
        },
        "dataset": OmegaConf.to_container(cfg.dataset, resolve=True),
        "training": OmegaConf.to_container(cfg.training, resolve=True),
    }

    # ===== Phase 1: frozen probe =====
    probe_epochs = int(cfg.training.get("probe_epochs", 30))
    # Freeze encoder AND projector. Keep projector.eval() at all times so BN uses
    # its running statistics rather than batch statistics (representation must be
    # deterministic and independent of what else is in the batch).
    for module in [model.encoder, model.projector]:
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)

    warmup = int(cfg.training.get("warmup_epochs", 2)) * len(train_loader)
    total_steps = probe_epochs * len(train_loader)
    optimizer, scheduler = _make_optimizer_and_scheduler(
        model, cfg, total_steps, warmup, frozen=True
    )

    best_val_acc = 0.0
    for epoch in range(probe_epochs):
        label = f"probe [{epoch + 1}/{probe_epochs}]"
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, optimizer, scheduler,
                                    scaler, device, amp, amp_dtype, grad_clip, True, label)
        # Restore eval on frozen modules after run_epoch called model.train()
        model.encoder.eval()
        model.projector.eval()
        vl_loss, vl_acc = run_epoch(model, val_loader, loss_fn, optimizer, scheduler,
                                    scaler, device, amp, amp_dtype, grad_clip, False, f"{label} val")
        print(f"  {label} | train {tr_acc:.4f} | val {vl_acc:.4f}", flush=True)

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            atomic_torch_save({
                "model_state_dict": model.state_dict(),
                "model_name": "vit_classifier",
                "num_classes": num_classes,
                "num_frames": int(cfg.dataset.num_frames),
                "pretrained": False,
                "val_accuracy": vl_acc,
                "config": probe_cfg_for_ckpt,
            }, ckpt_path)
            print(f"  → saved probe best to {ckpt_path} (val acc={vl_acc:.4f})", flush=True)

    # ===== Phase 2: optional finetune (unfreeze encoder) =====
    finetune_epochs = int(cfg.training.get("finetune_epochs", 0))
    if finetune_epochs > 0:
        print("[probe] starting finetune phase (encoder unfrozen)", flush=True)
        for param in model.encoder.parameters():
            param.requires_grad_(True)

        ft_warmup = max(1, len(train_loader))  # 1-epoch warmup
        ft_total = finetune_epochs * len(train_loader)
        ft_opt, ft_sched = _make_optimizer_and_scheduler(
            model, cfg, ft_total, ft_warmup, frozen=False
        )

        for epoch in range(finetune_epochs):
            label = f"finetune [{epoch + 1}/{finetune_epochs}]"
            tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, ft_opt, ft_sched,
                                        scaler, device, amp, amp_dtype, grad_clip, True, label)
            vl_loss, vl_acc = run_epoch(model, val_loader, loss_fn, ft_opt, ft_sched,
                                        scaler, device, amp, amp_dtype, grad_clip, False, f"{label} val")
            print(f"  {label} | train {tr_acc:.4f} | val {vl_acc:.4f}", flush=True)

            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                ft_ckpt = ckpt_path.with_name(ckpt_path.stem + "_ft" + ckpt_path.suffix)
                atomic_torch_save({
                    "model_state_dict": model.state_dict(),
                    "model_name": "vit_classifier",
                    "num_classes": num_classes,
                    "num_frames": int(cfg.dataset.num_frames),
                    "pretrained": False,
                    "val_accuracy": vl_acc,
                    "config": probe_cfg_for_ckpt,
                }, ft_ckpt)
                print(f"  → saved finetune best to {ft_ckpt} (val acc={vl_acc:.4f})", flush=True)

    print(f"Done. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
