"""
Stochastic-aug TTA study: measure the lift from clip-consistent random
augmentation at test time on a single trained checkpoint.

Four conditions, identical model + identical val set:
    none    K=1   deterministic Resize(224,224) + ImageNet norm
    rrc     K=N   ConsistentClipAug with RandomResizedCrop only
    cj      K=N   deterministic resize + clip-consistent ColorJitter
    rrc_cj  K=N   both, matching the exp4b training distribution

Per video, K independent aug draws -> K forwards -> mean of softmax.
Temporal frame indices are FROZEN across passes (deterministic uniform)
so spatial/photometric is the only varying axis.

Per-pass softmax dumps cached to .npz so post-hoc K-sweep and reduction
changes are free (no re-inference).

Run from the repo root (Hydra not used here; we read the merged config
straight out of the checkpoint):

    python src/eval_tta_compare.py \\
        --ckpt checkpoints/exp4b_vitb_st_antioverfit.pt \\
        --out_dir eval_dumps/exp4b_tta

Smoke:

    python src/eval_tta_compare.py --ckpt <ckpt> --smoke
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision.transforms import ColorJitter, RandomResizedCrop

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from dataset.video_dataset import VideoFrameDataset, collect_video_samples  # noqa: E402
from train import build_model  # noqa: E402
from utils import build_transforms  # noqa: E402


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
HALF_MEAN = [0.5, 0.5, 0.5]
HALF_STD = [0.5, 0.5, 0.5]


class TTAClipTransform:
    """One set of random aug params per CLIP, applied identically to every frame.

    Clip-consistent params preserve the spatio-temporal correspondence that
    TimeSformer / Perceiver-style heads rely on. The exp4b training pipeline
    (ConsistentClipAug in utils.py) does the same; this is the inference-time
    counterpart, pared down to RRC and/or ColorJitter (no RandAugment, no
    erasing, no hflip).
    """

    def __init__(
        self,
        image_size: int = 224,
        use_rrc: bool = False,
        use_cj: bool = False,
        scale=(0.5, 1.0),
        ratio=(3.0 / 4.0, 4.0 / 3.0),
        brightness: float = 0.4,
        contrast: float = 0.4,
        saturation: float = 0.4,
        hue: float = 0.1,
        use_imagenet_norm: bool = True,
    ) -> None:
        self.image_size = image_size
        self.use_rrc = use_rrc
        self.use_cj = use_cj
        self.scale = scale
        self.ratio = ratio
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.mean = IMAGENET_MEAN if use_imagenet_norm else HALF_MEAN
        self.std = IMAGENET_STD if use_imagenet_norm else HALF_STD

    def __call__(self, frames):
        if self.use_rrc:
            i, j, h, w = RandomResizedCrop.get_params(
                frames[0], scale=self.scale, ratio=self.ratio
            )
            frames = [
                TF.resized_crop(f, i, j, h, w, [self.image_size, self.image_size])
                for f in frames
            ]
        else:
            frames = [TF.resize(f, [self.image_size, self.image_size]) for f in frames]

        if self.use_cj:
            b_r = (max(0.0, 1 - self.brightness), 1 + self.brightness) if self.brightness > 0 else None
            c_r = (max(0.0, 1 - self.contrast), 1 + self.contrast) if self.contrast > 0 else None
            s_r = (max(0.0, 1 - self.saturation), 1 + self.saturation) if self.saturation > 0 else None
            h_r = (-self.hue, self.hue) if self.hue > 0 else None
            fn_idx, bv, cv, sv, hv = ColorJitter.get_params(b_r, c_r, s_r, h_r)
            jittered = []
            for img in frames:
                for fid in fn_idx:
                    if fid == 0 and bv is not None:
                        img = TF.adjust_brightness(img, bv)
                    elif fid == 1 and cv is not None:
                        img = TF.adjust_contrast(img, cv)
                    elif fid == 2 and sv is not None:
                        img = TF.adjust_saturation(img, sv)
                    elif fid == 3 and hv is not None:
                        img = TF.adjust_hue(img, hv)
                jittered.append(img)
            frames = jittered

        tensors = [
            TF.normalize(TF.to_tensor(img), mean=self.mean, std=self.std)
            for img in frames
        ]
        return torch.stack(tensors, dim=0)  # (T, C, H, W)


def make_dataset(cfg, mode: str, num_frames: int, use_imagenet_norm: bool) -> VideoFrameDataset:
    val_dir = Path(cfg.dataset.val_dir).resolve()
    val_samples = collect_video_samples(val_dir)

    if mode == "none":
        transform = build_transforms(is_training=False, use_imagenet_norm=use_imagenet_norm)
        return VideoFrameDataset(
            root_dir=val_dir,
            num_frames=num_frames,
            transform=transform,
            sample_list=val_samples,
            frame_offset_frac=0.0,
            random_offset_frac=False,
        )

    clip_transform = TTAClipTransform(
        image_size=224,
        use_rrc=("rrc" in mode),
        use_cj=("cj" in mode),
        use_imagenet_norm=use_imagenet_norm,
    )
    return VideoFrameDataset(
        root_dir=val_dir,
        num_frames=num_frames,
        clip_transform=clip_transform,
        sample_list=val_samples,
        frame_offset_frac=0.0,
        random_offset_frac=False,
    )


def run_pass(model, dataset, device, batch_size, num_workers, base_seed):
    """One forward pass over the val set; returns (probs (N,C), labels (N,))."""
    torch.manual_seed(base_seed)
    random.seed(base_seed)
    np.random.seed(base_seed % (2**31 - 1))

    def worker_init(worker_id: int) -> None:
        s = (base_seed * 10_000 + worker_id) % (2**31 - 1)
        torch.manual_seed(s)
        random.seed(s)
        np.random.seed(s)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=worker_init,
    )
    probs_chunks = []
    labels_chunks = []
    with torch.no_grad():
        for video_batch, labels in loader:
            video_batch = video_batch.to(device, non_blocking=True)
            logits = model(video_batch)
            probs_chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
            labels_chunks.append(labels.numpy())
    return (
        np.concatenate(probs_chunks, axis=0),
        np.concatenate(labels_chunks, axis=0),
    )


def topk_from_probs(probs: np.ndarray, labels: np.ndarray, topk=(1, 5)) -> dict:
    pred = np.argsort(-probs, axis=1)
    return {k: float((pred[:, :k] == labels[:, None]).any(axis=1).mean()) for k in topk}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="eval_dumps/exp4b_tta")
    ap.add_argument("--K", type=int, default=10, help="passes per TTA condition")
    ap.add_argument("--K_sweep_max", type=int, default=20, help="extra K for rrc_cj seed[0]")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1337, 42])
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.max_samples = 64
        args.K = 2
        args.K_sweep_max = 2
        args.seeds = [1337]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    ckpt_path = Path(args.ckpt).resolve()
    raw = torch.load(ckpt_path, map_location=device)
    if "config" not in raw or raw["config"] is None:
        raise RuntimeError(f"Checkpoint {ckpt_path} has no 'config' entry.")
    cfg = OmegaConf.create(raw["config"])
    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(raw["model_state_dict"], strict=False)
    if missing:
        print(f"[load] missing {len(missing)} keys, e.g. {missing[:3]}")
    if unexpected:
        print(f"[load] dropped {len(unexpected)} aux keys, e.g. {unexpected[:3]}")
    model.to(device).eval()

    num_frames = int(raw.get("num_frames", cfg.dataset.num_frames))

    # Mirror evaluate.py: the ckpt's top-level `pretrained` flag picks the
    # normalization the model was trained with. Hardcoding ImageNet stats on
    # an MAE-from-scratch backbone silently degrades top-1 by ~8 pp.
    if cfg.model.name == "modular":
        cfg_pretrained = cfg.model.spatial.get("pretrained", False)
    else:
        cfg_pretrained = cfg.model.get("pretrained", False)
    use_imagenet_norm = bool(raw.get("pretrained", cfg_pretrained))
    print(f"[ckpt] {ckpt_path.name}  num_frames={num_frames}  imagenet_norm={use_imagenet_norm}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_cache = out_dir / "labels.npy"

    # Build the schedule of (condition, seed, K) work units.
    schedule = [("none", args.seeds[0], 1)]
    for cond in ("rrc", "cj", "rrc_cj"):
        for s_idx, seed in enumerate(args.seeds):
            K = args.K_sweep_max if (cond == "rrc_cj" and s_idx == 0) else args.K
            schedule.append((cond, seed, K))

    for cond, seed, K in schedule:
        ds = make_dataset(cfg, cond, num_frames, use_imagenet_norm)
        if args.max_samples > 0:
            ds.samples = ds.samples[: args.max_samples]
        print(f"\n=== {cond}  seed={seed}  K={K}  N={len(ds.samples)} ===", flush=True)
        for k in range(K):
            tag = f"{cond}_seed{seed}_pass{k:02d}"
            cache_path = out_dir / f"{tag}.npz"
            if cache_path.exists():
                cached = np.load(cache_path)
                probs = cached["probs"]
                if labels_cache.exists():
                    labels = np.load(labels_cache)
                    accs = topk_from_probs(probs, labels)
                    print(f"  pass {k:02d} (cached)  top1={accs[1]:.4f}  top5={accs[5]:.4f}")
                else:
                    print(f"  pass {k:02d} (cached, no labels yet)")
                continue
            pass_seed = (seed * 10_000 + k) % (2**31 - 1)
            probs, labels = run_pass(
                model, ds, device, args.batch_size, args.num_workers, pass_seed
            )
            np.savez_compressed(cache_path, probs=probs.astype(np.float32))
            if not labels_cache.exists():
                np.save(labels_cache, labels.astype(np.int64))
            accs = topk_from_probs(probs, labels)
            print(f"  pass {k:02d}            top1={accs[1]:.4f}  top5={accs[5]:.4f}", flush=True)

    # Post-hoc summary: mean-of-softmax over the first K passes, with a K-sweep.
    print("\n=== Summary (mean-of-softmax over first K passes) ===")
    if not labels_cache.exists():
        print("[summary] no labels cache; skipping")
        return
    labels = np.load(labels_cache)

    header = f"{'condition':10s} {'seed':>6s} {'K':>3s}  {'top1':>7s}  {'top5':>7s}"
    print(header)
    print("-" * len(header))

    for cond in ("none", "rrc", "cj", "rrc_cj"):
        seeds = [args.seeds[0]] if cond == "none" else args.seeds
        for seed in seeds:
            files = sorted(out_dir.glob(f"{cond}_seed{seed}_pass*.npz"))
            if not files:
                continue
            K_avail = len(files)
            stacked = np.stack([np.load(f)["probs"] for f in files], axis=0)
            # Anchor K-sweep at {1, 3, 5, 10, K_avail}, dedup + sort.
            K_grid = sorted({1, 3, 5, 10, K_avail})
            for k in K_grid:
                if k > K_avail:
                    continue
                mean_p = stacked[:k].mean(axis=0)
                a = topk_from_probs(mean_p, labels)
                print(f"{cond:10s} {seed:>6d} {k:>3d}  {a[1]:>7.4f}  {a[5]:>7.4f}")


if __name__ == "__main__":
    main()
