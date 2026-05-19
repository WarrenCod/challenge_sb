"""Patch a resumable _last.pt's cfg_hash to match a (possibly overridden) config.

Use ONLY when the config change is resume-SAFE — i.e. it does not alter tensor
shapes, optimizer structure, or model architecture. Loop-control knobs like
training.epochs and training.early_stop_* qualify: they change when the loop
ends, not what a resumed step computes.

Usage (run from repo root, pass the SAME overrides the training run will use):
    uv run python scripts/patch_resume_hash.py \
        experiment=vjepa_pretrain_v8 \
        training.epochs=160 training.early_stop_patience=9999 \
        +ckpt=checkpoints/vjepa_stage1_v8_last.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from utils import make_resume_hash  # noqa: E402


@hydra.main(config_path=str(REPO / "src/configs"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    ckpt_path = Path(cfg.get("ckpt", "checkpoints/vjepa_stage1_v8_last.pt"))
    if not ckpt_path.is_absolute():
        ckpt_path = REPO / ckpt_path

    new_hash = make_resume_hash(cfg, keys=("dataset", "training", "vjepa"))
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    old_hash = state.get("cfg_hash")
    print(f"[patch] {ckpt_path}")
    print(f"[patch]   epoch        = {state.get('epoch')}")
    print(f"[patch]   old cfg_hash = {old_hash}")
    print(f"[patch]   new cfg_hash = {new_hash}")
    if old_hash == new_hash:
        print("[patch] hashes already match — nothing to do.")
        return
    state["cfg_hash"] = new_hash
    torch.save(state, ckpt_path)
    print("[patch] cfg_hash updated.")


if __name__ == "__main__":
    main()
