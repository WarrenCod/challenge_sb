"""Cache one checkpoint's per-clip softmax outputs on a split, for stacking.

Loads a checkpoint, runs inference on dataset.val_dir (split=val) or
dataset.test_dir (split=test), and writes <ckpt_stem>_<split>.npz containing
post-TTA softmax probs, video_ids, optional labels, class_order, config_hash.

Run from the repo root::

    python src/stacking/cache_predictions.py \
        training.checkpoint_path=checkpoints/best_vjepa2_l_256_probe.pt \
        stacking.split=val training.batch_size=4

Re-use without retraining: pass stacking.force=true to overwrite the cache.

Cache files are sorted by video_id before writing so two runs produce
byte-identical files. The class_order array documents the model's output
index space (always np.arange(num_classes) for the V-JEPA family here).

Reuses existing helpers from create_submission.py (video-folder discovery,
crop transforms, model loading) — the only locally-defined piece is a tiny
inference loop that honours training.amp via autocast, which the existing
run_inference helper does not.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable: this file is src/stacking/cache_predictions.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import List, Optional, Tuple

import hydra
import numpy as np
import torch
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from create_submission import (
    _build_crop_transform,
    build_model_from_checkpoint,
    discover_all_test_videos,
    load_manifest_video_names,
    resolve_video_dirs,
)
from utils import build_transforms, make_resume_hash, set_seed


def _resolve_under_launch_dir(cfg_path: str) -> Path:
    """Resolve a path string against the user's original launch dir (Hydra
    changes cwd to outputs/<ts>/, which is not where caches should live)."""
    p = Path(cfg_path)
    if not p.is_absolute():
        p = Path(get_original_cwd()) / p
    return p


@torch.no_grad()
def _amp_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    total_videos: int,
    tag: str,
) -> torch.Tensor:
    """Eval-mode inference with optional autocast. Returns softmax probs (N, C).
    Handles models whose forward may return (logits, aux_loss) in some setups."""
    model.eval()
    chunks: List[torch.Tensor] = []
    n_batches = len(loader)
    log_interval = max(1, n_batches // 10)
    processed = 0
    use_amp = amp_enabled and device.type == "cuda"
    for bi, (video_batch, _lbl) in enumerate(loader, start=1):
        video_batch = video_batch.to(device, non_blocking=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(video_batch)
        else:
            out = model(video_batch)
        logits = out[0] if isinstance(out, tuple) else out
        chunks.append(logits.float().softmax(dim=1).cpu())
        processed += video_batch.size(0)
        if bi % log_interval == 0 or bi == n_batches:
            print(
                f"  {tag}batch {bi}/{n_batches} ({processed}/{total_videos} clips)",
                flush=True,
            )
    return torch.cat(chunks, dim=0)


def _gather_val_samples(
    cfg: DictConfig,
) -> Tuple[Path, List[Tuple[Path, int]], List[str], np.ndarray]:
    val_dir = Path(cfg.dataset.val_dir).resolve()
    samples = collect_video_samples(val_dir)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        samples = samples[: int(max_samples)]
    # Deterministic order by folder name.
    samples = sorted(samples, key=lambda x: x[0].name)
    video_ids = [s[0].name for s in samples]
    labels = np.array([int(s[1]) for s in samples], dtype=np.int64)
    return val_dir, samples, video_ids, labels


def _gather_test_samples(
    cfg: DictConfig,
) -> Tuple[Path, List[Tuple[Path, int]], List[str]]:
    test_root = Path(cfg.dataset.test_dir).resolve()
    manifest_cfg = cfg.dataset.get("test_manifest")
    if manifest_cfg:
        manifest_path = Path(str(manifest_cfg)).resolve()
        names = load_manifest_video_names(manifest_path)
        dirs = resolve_video_dirs(test_root, names)
    else:
        names, dirs = discover_all_test_videos(test_root)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        names = names[: int(max_samples)]
        dirs = dirs[: int(max_samples)]
    # Re-sort to guarantee determinism even if a manifest is supplied unsorted.
    paired = sorted(zip(names, dirs), key=lambda x: x[0])
    names = [n for n, _ in paired]
    dirs = [d for _, d in paired]
    samples = [(d, 0) for d in dirs]  # label 0 placeholder (unused for test)
    return test_root, samples, names


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(int(cfg.dataset.seed))

    split = str(cfg.stacking.split).lower()
    if split not in ("val", "test"):
        raise SystemExit(f"stacking.split must be 'val' or 'test', got {split!r}")

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    checkpoint_path = _resolve_under_launch_dir(str(cfg.training.checkpoint_path))
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    cache_dir = _resolve_under_launch_dir(str(cfg.stacking.cache_dir))
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{checkpoint_path.stem}_{split}.npz"
    force = bool(cfg.stacking.get("force", False))
    if out_path.is_file() and not force:
        print(f"cached: {out_path} already exists (pass stacking.force=true to recompute)")
        return

    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(ckpt)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    num_classes = int(ckpt.get("num_classes", cfg.model.num_classes))
    num_frames = int(ckpt.get("num_frames", cfg.dataset.num_frames))
    pretrained_used = bool(ckpt.get("pretrained", cfg.model.pretrained))
    saved_cfg = ckpt.get("config") or {}
    image_size = int(saved_cfg.get("model", {}).get("image_size", 224))
    try:
        cfg_hash = make_resume_hash(OmegaConf.create(saved_cfg)) if saved_cfg else ""
    except Exception:
        cfg_hash = ""
    cfg_hash = (cfg_hash or "unknown")[:16]

    # TTA setup mirrors create_submission.py: 3 spatial crops (L/C/R) when
    # dataset.tta=true; temporal-offset multi-clip when tta_offsets is set.
    # No horizontal flips — SSv2 labels are direction-sensitive.
    tta_enabled = bool(cfg.dataset.get("tta", False))
    if tta_enabled:
        crop_positions = ["left", "center", "right"]
        spatial_transforms = [
            _build_crop_transform(image_size, pretrained_used, p)
            for p in crop_positions
        ]
    else:
        crop_positions = ["stretch"]
        spatial_transforms = [
            build_transforms(
                is_training=False,
                use_imagenet_norm=pretrained_used,
                image_size=image_size,
            )
        ]
    tta_offsets_cfg = cfg.dataset.get("tta_offsets")
    if tta_offsets_cfg is None or len(list(tta_offsets_cfg)) == 0:
        tta_offsets = [0.0]
    else:
        tta_offsets = [float(x) for x in tta_offsets_cfg]

    if split == "val":
        root_dir, samples, video_ids, labels = _gather_val_samples(cfg)
    else:
        root_dir, samples, video_ids = _gather_test_samples(cfg)
        labels = None

    amp_enabled = bool(cfg.training.get("amp", False))
    batch_size = int(cfg.training.batch_size)
    n_views = len(tta_offsets) * len(spatial_transforms)
    print(
        f"Caching {split}: {len(samples)} clips | "
        f"TTA views = {n_views} ({len(tta_offsets)} temporal x {len(spatial_transforms)} spatial) | "
        f"amp={amp_enabled} | num_frames={num_frames} | image_size={image_size}",
        flush=True,
    )

    accumulated: Optional[torch.Tensor] = None
    view_idx = 0
    for off in tta_offsets:
        for pos, spatial_t in zip(crop_positions, spatial_transforms):
            view_idx += 1
            ds = VideoFrameDataset(
                root_dir=root_dir,
                num_frames=num_frames,
                transform=spatial_t,
                sample_list=samples,
                frame_offset=off,
            )
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=int(cfg.training.num_workers),
                pin_memory=(device.type == "cuda"),
            )
            print(
                f"  view {view_idx}/{n_views}: offset={off:+.2f} crop={pos} "
                f"({len(ds)} clips, {len(loader)} batches)",
                flush=True,
            )
            probs = _amp_inference(
                model, loader, device, amp_enabled,
                total_videos=len(ds),
                tag=f"[off={off:+.2f},{pos}] ",
            )
            accumulated = probs if accumulated is None else accumulated + probs
    assert accumulated is not None
    accumulated_arr = (accumulated / float(n_views)).numpy().astype(np.float32)
    if accumulated_arr.shape != (len(video_ids), num_classes):
        raise SystemExit(
            f"Sanity check failed: got probs shape {accumulated_arr.shape}, "
            f"expected {(len(video_ids), num_classes)}."
        )

    class_order = np.arange(num_classes, dtype=np.int64)
    save_kwargs = dict(
        probs=accumulated_arr,
        video_ids=np.array(video_ids, dtype="U64"),
        class_order=class_order,
        config_hash=np.array(cfg_hash, dtype="U16"),
    )
    if labels is not None:
        save_kwargs["labels"] = labels

    # Atomic write so a partial cache never appears on disk. We open the file
    # ourselves and hand a file object to savez_compressed — passing a path
    # ending in ".tmp" would trigger numpy's auto-".npz" suffix and break the
    # atomic rename. (Bug burned a 5-minute probe cache once; never again.)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **save_kwargs)
    tmp.replace(out_path)
    print(
        f"Wrote: {out_path}  shape={accumulated_arr.shape}  "
        f"labels={'yes' if labels is not None else 'no'}  cfg_hash={cfg_hash}",
        flush=True,
    )


if __name__ == "__main__":
    main()
