#!/usr/bin/env python3
"""
Ensemble inference across multiple checkpoints. Writes a submission CSV whose
predictions are the argmax of softmax probabilities averaged over checkpoints
(and over TTA views when ``dataset.tta=true``).

Each checkpoint is loaded with its embedded Hydra config, so heterogeneous
architectures can be ensembled freely (probe + anticipator + forecast, etc.)
as long as they output the same ``num_classes`` head.

Hydra layout matches ``create_submission.py`` and ``evaluate.py``; the
``+checkpoints=[a.pt,b.pt]`` list (or ``checkpoints: [a.pt, b.pt]`` in a
config override) is the one new field.

Example (from ``src/``)::

    python ensemble_predict.py \
        +checkpoints='[best_vjepa2_l_256_probe.pt,best_vjepa2_anticipator.pt]' \
        dataset.tta=true dataset.submission_output=/tmp/submission_ensemble.csv

Notes:
- Per-checkpoint TTA settings come from ``dataset.tta`` / ``dataset.tta_offsets``
  (applied identically to every model).
- The submission output path defaults to ``dataset.submission_output``; pick
  a distinct name to avoid overwriting single-model submissions.
- No flips: SSv2 labels are direction-sensitive (CLAUDE.md). The 3-crop
  spatial TTA in ``create_submission._build_crop_transform`` is reused here.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from create_submission import (
    _build_crop_transform,
    build_model_from_checkpoint,
    discover_all_test_videos,
    load_manifest_video_names,
    resolve_video_dirs,
    run_inference,
)
from dataset.video_dataset import VideoFrameDataset
from utils import build_transforms, set_seed


def _checkpoint_probs(
    ckpt_path: Path,
    cfg: DictConfig,
    test_root: Path,
    sample_list: List[Tuple[Path, int]],
    video_names: List[str],
    device: torch.device,
) -> torch.Tensor:
    """Load one checkpoint, run inference (with TTA if enabled), return mean
    softmax over its TTA views — shape ``(N_videos, num_classes)``.
    """
    print(f"\n=== Checkpoint: {ckpt_path} ===", flush=True)
    ckpt: Dict[str, Any] = torch.load(ckpt_path, map_location="cpu")
    model = build_model_from_checkpoint(ckpt)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    num_frames = int(ckpt.get("num_frames", cfg.dataset.num_frames))
    pretrained = bool(ckpt.get("pretrained", cfg.model.pretrained))
    saved_cfg = ckpt.get("config") or {}
    image_size = int(saved_cfg.get("model", {}).get("image_size", 224))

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

    tta_offsets_cfg = cfg.dataset.get("tta_offsets")
    if tta_offsets_cfg is None or len(list(tta_offsets_cfg)) == 0:
        tta_offsets = [0.0]
    else:
        tta_offsets = [float(x) for x in tta_offsets_cfg]

    batch_size = int(cfg.training.batch_size)
    n_views = len(tta_offsets) * len(spatial_transforms)
    print(
        f"TTA: {n_views} view(s) = {len(tta_offsets)} temporal x "
        f"{len(spatial_transforms)} spatial ({crop_positions})",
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
                f"  [TTA {view_idx}/{n_views}, offset={off:+.2f}, crop={pos}] "
                f"{len(dataset)} clips, {len(loader)} batches",
                flush=True,
            )
            probs = run_inference(
                model,
                loader,
                device,
                total_videos=len(dataset),
                tag=f"  [off={off:+.2f},{pos}] ",
            )
            accumulated = probs if accumulated is None else accumulated + probs
    assert accumulated is not None
    accumulated /= float(n_views)
    if accumulated.shape[0] != len(video_names):
        raise RuntimeError(
            f"Checkpoint {ckpt_path} produced {accumulated.shape[0]} predictions, "
            f"expected {len(video_names)}."
        )
    # Free GPU memory before loading the next checkpoint.
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return accumulated


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.dataset.seed))

    ckpts_cfg = cfg.get("checkpoints")
    if ckpts_cfg is None or len(list(ckpts_cfg)) == 0:
        raise SystemExit(
            "ensemble_predict needs +checkpoints=[a.pt,b.pt]. None provided."
        )
    checkpoint_paths = [Path(str(p)).resolve() for p in ckpts_cfg]
    for p in checkpoint_paths:
        if not p.is_file():
            raise SystemExit(f"Checkpoint not found: {p}")
    print(f"Ensemble over {len(checkpoint_paths)} checkpoint(s):", flush=True)
    for p in checkpoint_paths:
        print(f"  - {p}", flush=True)

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    test_root = Path(cfg.dataset.test_dir).resolve()
    output_path = Path(cfg.dataset.submission_output).resolve()
    manifest_cfg = cfg.dataset.get("test_manifest")

    print(f"Indexing video folders under: {test_root}", flush=True)
    if manifest_cfg:
        manifest_path = Path(str(manifest_cfg)).resolve()
        print(f"Reading manifest: {manifest_path}", flush=True)
        video_names = load_manifest_video_names(manifest_path)
        video_dirs = resolve_video_dirs(test_root, video_names)
    else:
        video_names, video_dirs = discover_all_test_videos(test_root)
    print(f"{len(video_dirs)} test videos.", flush=True)
    sample_list: List[Tuple[Path, int]] = [(p, 0) for p in video_dirs]

    summed: torch.Tensor | None = None
    for ckpt_path in checkpoint_paths:
        probs = _checkpoint_probs(
            ckpt_path=ckpt_path,
            cfg=cfg,
            test_root=test_root,
            sample_list=sample_list,
            video_names=video_names,
            device=device,
        )
        summed = probs if summed is None else summed + probs
    assert summed is not None
    summed /= float(len(checkpoint_paths))

    predictions = summed.argmax(dim=1).tolist()
    if len(predictions) != len(video_names):
        raise RuntimeError(
            f"Prediction count {len(predictions)} != video count {len(video_names)}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting submission CSV: {output_path}", flush=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        for name, pred in zip(video_names, predictions):
            w.writerow([name, pred])
    print(f"Done. Wrote {len(predictions)} rows to {output_path}", flush=True)


if __name__ == "__main__":
    main()
