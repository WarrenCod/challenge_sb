#!/usr/bin/env python3
"""
Run a trained checkpoint on the test split and write a submission CSV::

    video_name,predicted_class

Uses the same Hydra layout as ``train.py`` / ``evaluate.py``. Paths and checkpoint
come from the composed config (see ``configs/data/default.yaml`` and
``configs/train/default.yaml``).

Example (from ``src/``)::

    python create_submission.py
    python create_submission.py training.checkpoint_path=/path/to/best_model.pt
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import torch
import torchvision.transforms as T
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.utils.data import DataLoader

from dataset.video_dataset import VideoFrameDataset
from train import build_model
from utils import build_transforms, set_seed


def _build_crop_transform(image_size: int, use_imagenet_norm: bool, position: str) -> T.Compose:
    """Aspect-preserving resize + L/C/R square crop.

    ``position`` in ``{"left", "center", "right"}``. Used for 3-crop spatial TTA.
    No horizontal flips: SSv2 labels are direction-sensitive (CLAUDE.md).
    """
    if use_imagenet_norm:
        normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
    else:
        normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    def _crop(img: Image.Image) -> Image.Image:
        w, h = img.size
        # Resize so the SHORTER side equals image_size (preserves aspect ratio).
        if w >= h:
            new_h, new_w = image_size, int(round(w * image_size / h))
        else:
            new_h, new_w = int(round(h * image_size / w)), image_size
        img = img.resize((new_w, new_h), Image.BILINEAR)
        # Square crop at the requested position along the LONGER axis.
        if new_w >= new_h:
            extra = new_w - image_size
            x = {"left": 0, "center": extra // 2, "right": extra}[position]
            y = 0
        else:
            extra = new_h - image_size
            x = 0
            y = {"left": 0, "center": extra // 2, "right": extra}[position]
        return img.crop((x, y, x + image_size, y + image_size))

    return T.Compose([T.Lambda(_crop), T.ToTensor(), normalize])


def load_manifest_video_names(manifest_path: Path) -> List[str]:
    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "video_name" not in reader.fieldnames:
            raise ValueError(f"{manifest_path} must contain a 'video_name' column.")
        return [row["video_name"].strip() for row in reader]


def _index_video_folders(test_root: Path) -> Dict[str, Path]:
    """
    Walk ``test_root`` **once** and map each ``video_<id>`` folder name -> path.

    Prunes search at each ``video_*`` directory (frames live there; no need to
    descend), so we avoid scanning every JPEG.

    This replaces ``glob(f'**/{name}')`` per manifest row, which re-walked the
    full tree thousands of times.
    """
    test_root = test_root.resolve()
    index: Dict[str, Path] = {}
    for dirpath, dirs, _files in os.walk(test_root, topdown=True):
        base = Path(dirpath)
        for name in list(dirs):
            if not name.startswith("video_"):
                continue
            p = (base / name).resolve()
            if name in index:
                raise FileNotFoundError(
                    f"Duplicate video folder name {name!r}: {index[name]} and {p}"
                )
            index[name] = p
            dirs.remove(name)
    return index


def resolve_video_dirs(test_root: Path, video_names: List[str]) -> List[Path]:
    """Map each ``video_<id>`` folder name to a path using a pre-built index."""
    index = _index_video_folders(test_root)
    out: List[Path] = []
    missing: List[str] = []
    for name in video_names:
        p = index.get(name)
        if p is None:
            missing.append(name)
        else:
            out.append(p)
    if missing:
        sample = ", ".join(repr(m) for m in missing[:5])
        extra = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"{len(missing)} manifest video(s) not found under {test_root}: {sample}{extra}"
        )
    return out


def discover_all_test_videos(test_root: Path) -> Tuple[List[str], List[Path]]:
    """
    Discover all ``video_*`` folders under ``test_root`` and return them sorted.

    Returns:
        (video_names, video_dirs) sorted by video folder name.
    """
    index = _index_video_folders(test_root)
    video_names = sorted(index.keys())
    video_dirs = [index[name] for name in video_names]
    return video_names, video_dirs


def build_model_from_checkpoint(ckpt: Dict[str, Any]) -> torch.nn.Module:
    """Rebuild the model using the saved Hydra config when available."""
    if "config" in ckpt and ckpt["config"] is not None:
        cfg = OmegaConf.create(ckpt["config"])
        return build_model(cfg)

    cfg = OmegaConf.create(
        {
            "model": {
                "name": ckpt.get("model_name", "vjepa2_probe"),
                "num_classes": int(ckpt["num_classes"]),
                "pretrained": bool(ckpt.get("pretrained", True)),
                "lstm_hidden_size": int(ckpt.get("lstm_hidden_size", 512)),
            }
        }
    )
    return build_model(cfg)


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    total_videos: int,
    tag: str = "",
) -> torch.Tensor:
    """Run a single forward pass over the loader; return softmax probs (N, K)."""
    model.eval()
    n_batches = len(loader)
    log_interval = max(1, n_batches // 10)
    processed = 0
    chunks: List[torch.Tensor] = []
    for batch_idx, (video_batch, _labels) in enumerate(loader, start=1):
        video_batch = video_batch.to(device)
        logits = model(video_batch)
        chunks.append(logits.softmax(dim=1).cpu())
        processed += video_batch.size(0)
        if batch_idx % log_interval == 0 or batch_idx == n_batches:
            print(
                f"  {tag}batch {batch_idx}/{n_batches} ({processed}/{total_videos} clips)",
                flush=True,
            )
    return torch.cat(chunks, dim=0)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    ckpt: Dict[str, Any] = torch.load(checkpoint_path, map_location="cpu")
    model = build_model_from_checkpoint(ckpt)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    print(f"Model on device: {device}", flush=True)

    num_frames = int(ckpt.get("num_frames", cfg.dataset.num_frames))
    pretrained = bool(ckpt.get("pretrained", cfg.model.pretrained))
    saved_cfg = ckpt.get("config") or {}
    image_size = int(saved_cfg.get("model", {}).get("image_size", 224))

    # 3-crop spatial TTA (L/C/R) when dataset.tta is true. No flips: SSv2 labels
    # are direction-sensitive (CLAUDE.md). Multiplies with temporal tta_offsets.
    tta_enabled = bool(cfg.dataset.get("tta", False))
    if tta_enabled:
        crop_positions = ["left", "center", "right"]
        spatial_transforms = [
            _build_crop_transform(image_size, pretrained, pos) for pos in crop_positions
        ]
    else:
        crop_positions = ["stretch"]
        spatial_transforms = [
            build_transforms(
                is_training=False, use_imagenet_norm=pretrained, image_size=image_size,
            )
        ]

    test_root = Path(cfg.dataset.test_dir).resolve()
    output_path = Path(cfg.dataset.submission_output).resolve()
    manifest_cfg = cfg.dataset.get("test_manifest")

    print(f"Indexing video folders under: {test_root}", flush=True)
    if manifest_cfg:
        manifest_path = Path(str(manifest_cfg)).resolve()
        print(f"Reading manifest: {manifest_path}", flush=True)
        video_names = load_manifest_video_names(manifest_path)
        video_dirs = resolve_video_dirs(test_root, video_names)
        print(
            f"Resolved {len(video_dirs)} video folders from manifest for inference.",
            flush=True,
        )
    else:
        print(
            "No dataset.test_manifest provided; using all video_* folders found in test_dir.",
            flush=True,
        )
        video_names, video_dirs = discover_all_test_videos(test_root)
        print(
            f"Discovered {len(video_dirs)} video folders (sorted by video name).",
            flush=True,
        )
    sample_list: List[Tuple[Path, int]] = [(p, 0) for p in video_dirs]

    # Multi-clip TTA: average softmax probs across N temporally-jittered samplings.
    tta_offsets_cfg = cfg.dataset.get("tta_offsets")
    if tta_offsets_cfg is None or len(list(tta_offsets_cfg)) == 0:
        tta_offsets = [0.0]
    else:
        tta_offsets = [float(x) for x in tta_offsets_cfg]
    print(f"TTA temporal offsets: {tta_offsets}", flush=True)

    batch_size = int(cfg.training.batch_size)
    n_views = len(tta_offsets) * len(spatial_transforms)
    print(
        f"TTA: {n_views} view(s) = {len(tta_offsets)} temporal offset(s) "
        f"x {len(spatial_transforms)} spatial crop(s) ({crop_positions})",
        flush=True,
    )
    accumulated: torch.Tensor | None = None
    view_idx = 0
    for off in tta_offsets:
        for pos, spatial_t in zip(crop_positions, spatial_transforms):
            view_idx += 1
            dataset = VideoFrameDataset(
                root_dir=test_root,
                num_frames=num_frames,
                transform=spatial_t,
                sample_list=sample_list,
                frame_offset=off,
            )
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=int(cfg.training.num_workers),
                pin_memory=(device.type == "cuda"),
            )
            print(
                f"[TTA {view_idx}/{n_views}, offset={off:+.2f}, crop={pos}] "
                f"{len(dataset)} clips, batch_size={batch_size}, {len(loader)} batches",
                flush=True,
            )
            probs = run_inference(
                model,
                loader,
                device,
                total_videos=len(dataset),
                tag=f"[off={off:+.2f},{pos}] ",
            )
            accumulated = probs if accumulated is None else accumulated + probs
    assert accumulated is not None
    accumulated /= float(n_views)
    predictions = accumulated.argmax(dim=1).tolist()
    print("Inference finished.", flush=True)

    if len(predictions) != len(video_names):
        raise RuntimeError(
            f"Prediction count {len(predictions)} != manifest length {len(video_names)}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing submission CSV: {output_path}", flush=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        for name, pred in zip(video_names, predictions):
            w.writerow([name, pred])

    print(f"Done. Wrote {len(predictions)} rows to {output_path}", flush=True)


if __name__ == "__main__":
    main()
