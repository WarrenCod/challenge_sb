"""Dump TTA=1 (single-pass) val + test softmax probs for one or more checkpoints.

For each ckpt we load the model once and run a single inference pass over:
  - the val split (root = /Data/challenge_sb/processed_data/val)
  - the test split (root = /Data/challenge_sb/processed_data/test)

Per-ckpt outputs (in submissions/):
    <run>_val_tta1.probs.npy    (N_val,  K) float32
    <run>_test_tta1.probs.npy   (N_test, K) float32

Once globally (only written on first ckpt that needs them):
    val_tta1.labels.npy        (N_val,) int64
    val_tta1.names.txt         absolute video_dir per val sample, one per line
    test_tta1.names.txt        "video_<id>" name per test sample, sorted

TTA=1 = frame_offset_frac=0.0, i.e. the canonical [0..T-1] linspace.
Per project memory the dataset has exactly 4 frames on disk and num_frames=4,
so multi-offset TTA is structurally degenerate (always picks [0,1,2,3] modulo
the clamp artifact at the largest offset) — single-pass is the clean reference.

Usage (from /Data/challenge_sb):
    uv run python src/dump_probs_tta1.py \
        checkpoints/exp3a_vivit_pairwise_multiclip.pt \
        checkpoints/exp3c_kbig_2cross_recipe.pt \
        checkpoints/exp4a_vitb_st_perceiver.pt \
        checkpoints/exp4b_vitb_st_antioverfit.pt
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from create_submission import discover_all_test_videos  # noqa: E402
from dataset.video_dataset import VideoFrameDataset, collect_video_samples  # noqa: E402
from train import build_model  # noqa: E402
from utils import build_transforms  # noqa: E402

VAL_DIR = Path("/Data/challenge_sb/processed_data/val")
TEST_DIR = Path("/Data/challenge_sb/processed_data/test")
OUT_DIR = Path("/Data/challenge_sb/submissions")
BATCH_SIZE = 32
NUM_WORKERS = 8


def _load_model(ckpt_path: Path, device: torch.device):
    raw: Dict[str, Any] = torch.load(ckpt_path, map_location=device)
    cfg = OmegaConf.create(raw["config"])
    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(raw["model_state_dict"], strict=False)
    if missing:
        print(f"  WARNING: {len(missing)} missing keys (e.g. {missing[:3]})", flush=True)
    if unexpected:
        print(f"  dropped {len(unexpected)} unexpected (aux) keys (e.g. {unexpected[:3]})", flush=True)
    model.to(device).eval()
    num_frames = int(raw.get("num_frames", cfg.dataset.num_frames))
    pretrained = bool(raw.get("pretrained", cfg.model.get("pretrained", False)))
    return model, num_frames, pretrained


@torch.no_grad()
def _single_pass(model, samples, num_frames, root_dir, eval_transform, device, tag: str):
    """One full inference pass over `samples` at frame_offset_frac=0.0."""
    ds = VideoFrameDataset(
        root_dir=root_dir,
        num_frames=num_frames,
        transform=eval_transform,
        sample_list=samples,
        frame_offset_frac=0.0,
    )
    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
    )
    n_batches = len(loader)
    log_every = max(1, n_batches // 10)
    probs_parts: List[torch.Tensor] = []
    labels_parts: List[torch.Tensor] = []
    for bidx, (video_batch, labels) in enumerate(loader, start=1):
        video_batch = video_batch.to(device)
        logits = model(video_batch)
        probs = torch.softmax(logits, dim=-1).float().cpu()
        probs_parts.append(probs)
        labels_parts.append(labels.cpu())
        if bidx % log_every == 0 or bidx == n_batches:
            print(f"  [{tag}] batch {bidx}/{n_batches}", flush=True)
    return (
        torch.cat(probs_parts, dim=0).numpy().astype(np.float32),
        torch.cat(labels_parts, dim=0).numpy(),
    )


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: dump_probs_tta1.py <ckpt1.pt> <ckpt2.pt> ...", file=sys.stderr)
        sys.exit(1)

    ckpt_paths = [Path(p).resolve() for p in sys.argv[1:]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    val_samples = collect_video_samples(VAL_DIR)
    test_names, test_dirs = discover_all_test_videos(TEST_DIR)
    test_samples = [(p, 0) for p in test_dirs]
    print(f"val samples: {len(val_samples)} from {VAL_DIR}", flush=True)
    print(f"test samples: {len(test_samples)} from {TEST_DIR}", flush=True)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"device: {device}", flush=True)

    val_labels_path = OUT_DIR / "val_tta1.labels.npy"
    val_names_path = OUT_DIR / "val_tta1.names.txt"
    test_names_path = OUT_DIR / "test_tta1.names.txt"

    # Write the shared test names file once up-front so downstream alignment
    # checks don't depend on which ckpt happened to run first.
    if not test_names_path.is_file():
        with test_names_path.open("w", encoding="utf-8") as f:
            for name in test_names:
                f.write(name + "\n")
        print(f"wrote {test_names_path} ({len(test_names)} names)", flush=True)

    for i, ckpt_path in enumerate(ckpt_paths, start=1):
        run_name = ckpt_path.stem
        val_out = OUT_DIR / f"{run_name}_val_tta1.probs.npy"
        test_out = OUT_DIR / f"{run_name}_test_tta1.probs.npy"
        print(f"\n[{i}/{len(ckpt_paths)}] {run_name}", flush=True)
        need_val = not val_out.is_file()
        need_test = not test_out.is_file()
        if not (need_val or need_test):
            print(f"  skip (val+test exist): {val_out.name}, {test_out.name}", flush=True)
            continue
        model, num_frames, pretrained = _load_model(ckpt_path, device)
        eval_transform = build_transforms(is_training=False, use_imagenet_norm=pretrained)
        print(f"  num_frames={num_frames}  pretrained={pretrained}", flush=True)

        if need_val:
            val_probs, val_labels = _single_pass(
                model, val_samples, num_frames, VAL_DIR, eval_transform, device, tag="val"
            )
            np.save(val_out, val_probs)
            print(f"  wrote {val_out} shape={val_probs.shape}", flush=True)
            if not val_labels_path.is_file():
                np.save(val_labels_path, val_labels)
                with val_names_path.open("w", encoding="utf-8") as f:
                    for p, _lbl in val_samples:
                        f.write(str(p) + "\n")
                print(f"  wrote {val_labels_path} shape={val_labels.shape}", flush=True)
            top1 = float((val_probs.argmax(axis=1) == val_labels).mean())
            print(f"  TTA=1 val top-1 = {top1:.4f}", flush=True)
        else:
            print(f"  skip val (exists): {val_out.name}", flush=True)

        if need_test:
            test_probs, _ = _single_pass(
                model, test_samples, num_frames, TEST_DIR, eval_transform, device, tag="test"
            )
            np.save(test_out, test_probs)
            print(f"  wrote {test_out} shape={test_probs.shape}", flush=True)
        else:
            print(f"  skip test (exists): {test_out.name}", flush=True)

        del model
        torch.cuda.empty_cache()

    print("\nDONE_DUMP_PROBS_TTA1", flush=True)


if __name__ == "__main__":
    main()
