"""Evaluate a checkpoint on the full validation split.

    python src/evaluate.py training.checkpoint_path=best_model.pt
"""

from __future__ import annotations

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from train import build_model
from utils import build_transforms, set_seed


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
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "config" not in ckpt or ckpt["config"] is None:
        raise ValueError(f"Checkpoint {ckpt_path} has no embedded 'config'.")
    ckpt_cfg = OmegaConf.create(ckpt["config"])

    model = build_model(ckpt_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pretrained = bool(ckpt.get("pretrained", False))
    eval_tf = build_transforms(is_training=False, use_imagenet_norm=pretrained)
    num_frames = int(ckpt.get("num_frames", cfg.dataset.num_frames))

    val_dir = Path(cfg.dataset.val_dir).resolve()
    val_samples = collect_video_samples(val_dir)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        val_samples = val_samples[: int(max_samples)]

    val_ds = VideoFrameDataset(val_dir, num_frames, transform=eval_tf, sample_list=val_samples)
    val_loader = DataLoader(val_ds, batch_size=int(cfg.training.batch_size), shuffle=False,
                            num_workers=int(cfg.training.num_workers),
                            pin_memory=(device.type == "cuda"))

    correct_top1, correct_top5, total = 0, 0, 0
    with torch.no_grad():
        for video, labels in tqdm(val_loader, desc="eval", dynamic_ncols=True):
            video, labels = video.to(device), labels.to(device)
            logits = model(video)
            correct_top1 += int((logits.argmax(dim=1) == labels).sum().item())
            top5 = logits.topk(5, dim=1).indices
            correct_top5 += int(top5.eq(labels.view(-1, 1)).any(dim=1).sum().item())
            total += labels.size(0)

    print(f"Validation samples: {total}")
    print(f"Top-1 accuracy: {correct_top1 / total:.4f}")
    print(f"Top-5 accuracy: {correct_top5 / total:.4f}")


if __name__ == "__main__":
    main()
