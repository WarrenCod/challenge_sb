"""One-shot: build a resumable _last.pt with encoders warm-started from epoch-75
best (vjepa_stage1_v8.pt) and fresh predictor/optimizer at epoch 0. Run from repo root.
"""
from __future__ import annotations

import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from models.vjepa import VJEPA  # noqa: E402
from utils import make_resume_hash  # noqa: E402


def build_model(cfg):
    return VJEPA(
        variant=str(cfg.vjepa.variant),
        image_size=int(cfg.vjepa.image_size),
        predictor_dim=int(cfg.vjepa.predictor_dim),
        predictor_depth=int(cfg.vjepa.predictor_depth),
        predictor_heads=int(cfg.vjepa.predictor_heads),
        num_frames=int(cfg.vjepa.num_frames),
        loss_beta=float(cfg.training.loss_beta),
        mask_ratio=float(cfg.vjepa.get("mask_ratio", 0.75)),
        mask_n_blocks=int(cfg.vjepa.get("mask_n_blocks", 3)),
        tubelet_size=int(cfg.vjepa.get("tubelet_size", 1)),
        n_masks=int(cfg.vjepa.get("n_masks", 1)),
        mask_sampler=str(cfg.vjepa.get("mask_sampler", "block3d")),
        loss_type=str(cfg.vjepa.get("loss_type", "smooth_l1_lnboth")),
        n_long_blocks=int(cfg.vjepa.get("n_long_blocks", 2)),
        long_scale=float(cfg.vjepa.get("long_scale", 0.85)),
        n_short_blocks=int(cfg.vjepa.get("n_short_blocks", 8)),
        short_scale=float(cfg.vjepa.get("short_scale", 0.15)),
        aspect_min=float(cfg.vjepa.get("aspect_min", 1.0)),
        aspect_max=float(cfg.vjepa.get("aspect_max", 1.5)),
        temporal_tube_fraction=float(cfg.vjepa.get("temporal_tube_fraction", 0.0)),
        pixel_weight=float(cfg.vjepa.get("pixel_weight", 0.5)),
        patch_size=int(cfg.vjepa.get("patch_size", 16)),
        predictor_type=str(cfg.vjepa.get("predictor_type", "self")),
        predictor_n_cross=int(cfg.vjepa.get("predictor_n_cross", 3)),
        predictor_n_self=int(cfg.vjepa.get("predictor_n_self", 2)),
    )


def build_optimizer(model, base_lr, weight_decay):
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


@hydra.main(config_path=str(REPO / "src/configs"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    model = build_model(cfg)

    src_ckpt = REPO / "checkpoints/vjepa_stage1_v8.bak_20260517_161616.pt"
    print(f"Loading epoch-75 encoder from {src_ckpt}")
    src = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    enc_sd = src["encoder_state_dict"]
    print(f"  saved epoch={src['epoch']}, loss={src['vjepa_train_loss']:.4f}")

    miss_c, unex_c = model.context_encoder.load_state_dict(enc_sd, strict=False)
    miss_t, unex_t = model.target_encoder.load_state_dict(enc_sd, strict=False)
    print(f"context_encoder: missing={len(miss_c)} unexpected={len(unex_c)}")
    print(f"target_encoder : missing={len(miss_t)} unexpected={len(unex_t)}")
    if miss_c:
        print(f"  ctx missing examples: {miss_c[:5]}")
    if unex_c:
        print(f"  ctx unexpected examples: {unex_c[:5]}")

    base_lr = float(cfg.training.base_lr) * int(cfg.training.batch_size) / 256.0
    optimizer = build_optimizer(model, base_lr=base_lr, weight_decay=float(cfg.training.weight_decay))

    cfg_hash = make_resume_hash(cfg, keys=("dataset", "training", "vjepa"))
    print(f"cfg_hash: {cfg_hash}")

    state = {
        "context_encoder": model.context_encoder.state_dict(),
        "target_encoder": model.target_encoder.state_dict(),
        "predictor": model.predictor.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": 0,
        "cfg_hash": cfg_hash,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "vjepa_train_loss": float("inf"),
        "best_loss": float("inf"),
        "epochs_since_improve": 0,
    }
    out = REPO / "checkpoints/vjepa_stage1_v8_last.pt"
    torch.save(state, out)
    print(f"saved warm-start to {out}")


if __name__ == "__main__":
    main()
