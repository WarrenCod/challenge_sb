"""Shared helpers: reproducibility, transforms, atomic save, resume state."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int = 224, is_training: bool = True,
                     use_imagenet_norm: bool = False) -> T.Compose:
    """Single-frame PIL -> tensor. No hflip: SSv2 labels are direction-sensitive."""
    if use_imagenet_norm:
        normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    else:
        normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    return T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), normalize])


def atomic_torch_save(obj: Any, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def capture_rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def restore_rng_state(state: dict) -> None:
    t = state.get("torch")
    if t is not None:
        if not (isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.uint8):
            t = t.cpu().to(torch.uint8)
        torch.set_rng_state(t)
    if torch.cuda.is_available() and state.get("cuda") is not None:
        cuda_states = [s.cpu().to(torch.uint8) if s.device.type != "cpu" else s for s in state["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "python" in state:
        random.setstate(state["python"])


# Config keys that may safely differ between resume sessions.
_RESUME_HASH_HARMLESS = {("training", "num_workers"), ("training", "device"),
                        ("training", "checkpoint_path"), ("training", "resume")}


def make_resume_hash(cfg) -> str:
    """Short hash over model/dataset/training so we don't resume with mismatched config."""
    from omegaconf import OmegaConf
    raw = OmegaConf.to_container(cfg, resolve=True)
    snapshot = {}
    for top in ("model", "dataset", "training"):
        if top not in raw:
            continue
        sub = raw[top]
        if isinstance(sub, dict):
            sub = {k: v for k, v in sub.items() if (top, k) not in _RESUME_HASH_HARMLESS}
        snapshot[top] = sub
    blob = json.dumps(snapshot, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
