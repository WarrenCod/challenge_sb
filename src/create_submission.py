"""Run a checkpoint on the test split, write `video_name,predicted_class` CSV.

    python src/create_submission.py training.checkpoint_path=best_model.pt
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.video_dataset import VideoFrameDataset
from train import build_model
from utils import build_transforms, set_seed


def discover_test_videos(test_root: Path) -> Tuple[List[str], List[Path]]:
    """Walk test_root once, return (names, paths) for all video_* folders, sorted by name."""
    test_root = test_root.resolve()
    index: Dict[str, Path] = {}
    for dirpath, dirs, _files in os.walk(test_root, topdown=True):
        base = Path(dirpath)
        for name in list(dirs):
            if not name.startswith("video_"):
                continue
            p = (base / name).resolve()
            if name in index:
                raise FileNotFoundError(f"Duplicate video folder name {name!r}: {index[name]} and {p}")
            index[name] = p
            dirs.remove(name)
    names = sorted(index.keys())
    return names, [index[n] for n in names]


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    ckpt_path = Path(cfg.training.checkpoint_path).resolve()
    if not ckpt_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "config" not in ckpt or ckpt["config"] is None:
        raise ValueError(f"Checkpoint {ckpt_path} has no embedded 'config'.")
    ckpt_cfg = OmegaConf.create(ckpt["config"])

    model = build_model(ckpt_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pretrained = bool(ckpt.get("pretrained", False))
    eval_tf = build_transforms(is_training=False, use_imagenet_norm=pretrained)
    num_frames = int(ckpt.get("num_frames", cfg.dataset.num_frames))

    test_root = Path(cfg.dataset.test_dir).resolve()
    names, dirs = discover_test_videos(test_root)
    print(f"[submission] {len(names)} test videos under {test_root}", flush=True)

    sample_list = [(p, 0) for p in dirs]
    ds = VideoFrameDataset(test_root, num_frames, transform=eval_tf, sample_list=sample_list)
    loader = DataLoader(ds, batch_size=int(cfg.training.batch_size), shuffle=False,
                        num_workers=int(cfg.training.num_workers),
                        pin_memory=(device.type == "cuda"))

    preds: List[int] = []
    with torch.no_grad():
        for video, _ in tqdm(loader, desc="infer", dynamic_ncols=True):
            video = video.to(device)
            preds.extend(model(video).argmax(dim=1).cpu().tolist())

    output_path = Path(cfg.dataset.submission_output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        w.writerows(zip(names, preds))
    print(f"[submission] wrote {len(preds)} rows to {output_path}", flush=True)


if __name__ == "__main__":
    main()
