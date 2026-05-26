"""Cache VideoMAE-derived 'future' tokens per clip to a Parquet file.

V-JEPA 2's input window is 4 frames. The actual clips are 8-32+ frames long,
so most of the clip — the 'future' relative to V-JEPA's window — is unused at
train time. This script runs a frozen VideoMAE encoder over a longer window
(16 frames, the VideoMAE-native length), pools the per-tubelet tokens to a
small bag of tokens, and writes one bag per clip.

The training model (``vjepa2_vmae_future``) then concatenates those bags as
additional cross-attention keys for the V-JEPA AttnProbe — no live VideoMAE
forward at training time, so the GPU stays unchanged in cost and memory.

Cache schema (Parquet, one row per clip):

    video_id : utf8
    tokens   : list<float32>[n_tokens * token_dim]   (flattened, reshape at load)

The flat layout sidesteps pyarrow nested-list quirks at large fan-out.

Defaults assume MCG-NJU/videomae-large:
  - 16 frames @ 224×224
  - tubelet (2, 16, 16) -> (8 temporal) * (14 * 14 spatial) = 1568 tokens
  - adaptive_avg_pool over the spatial 14×14 -> 4×4 (16 spatial)
  - keep the LAST 6 temporal positions = future relative to V-JEPA's 4 frames
  - 6 * 16 = 96 tokens per clip, hidden 1024

All knobs are config-driven so the user can swap to videomae-base / videomae-v2
without touching code.

Run from repo root::

    python src/preprocessing/vmae_future_cache.py dataset.split=val
    python src/preprocessing/vmae_future_cache.py dataset.split=test
    python src/preprocessing/vmae_future_cache.py dataset.split=train  # slow

Options::

    dataset.force_recompute=true   # ignore existing cache
    dataset.max_samples=64         # smoke testing
    vmae_cache.hf_id=MCG-NJU/videomae-base    # smaller backbone
    vmae_cache.num_frames=16
    vmae_cache.image_size=224
    vmae_cache.spatial_pool=4      # NxN target spatial after adaptive avg pool
    vmae_cache.n_future_temporal=6 # keep last K temporal slices
    vmae_cache.batch_size=4
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
import numpy as np
import torch
from hydra.utils import get_original_cwd
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def _resolve_under_launch_dir(p_str: str) -> Path:
    p = Path(p_str)
    if not p.is_absolute():
        p = Path(get_original_cwd()) / p
    return p


def _gather_video_dirs(split_root: Path) -> List[Tuple[str, Path]]:
    """List (video_id, dir_path) for all videos under split_root, sorted by video_id."""
    out: List[Tuple[str, Path]] = []
    if not split_root.is_dir():
        raise FileNotFoundError(f"split root not found: {split_root}")
    for class_dir in sorted(split_root.iterdir()):
        if not class_dir.is_dir():
            continue
        for v in sorted(class_dir.iterdir()):
            if not v.is_dir():
                continue
            out.append((v.name, v))
    if not out:  # test split has no class subfolders
        for v in sorted(split_root.iterdir()):
            if not v.is_dir():
                continue
            out.append((v.name, v))
    out.sort(key=lambda x: x[0])
    return out


def _pick_n_frame_paths(video_dir: Path, n: int) -> Optional[List[Path]]:
    frames: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        frames.extend(sorted(video_dir.glob(ext)))
    frames = sorted(frames, key=lambda p: p.name)
    if not frames:
        return None
    if len(frames) == 1:
        return frames * n
    positions = np.linspace(0, len(frames) - 1, num=n)
    return [frames[int(round(float(x)))] for x in positions]


class _ClipDataset(Dataset):
    """Returns (video_id, video_tensor (T, C, H, W) float32 in ImageNet norm)."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, samples: List[Tuple[str, Path]], num_frames: int, image_size: int) -> None:
        self.samples = samples
        self.num_frames = num_frames
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        vid, d = self.samples[idx]
        paths = _pick_n_frame_paths(d, self.num_frames)
        if paths is None:
            # Empty dir — return zeros so the batch still forms.
            t = torch.zeros(self.num_frames, 3, self.image_size, self.image_size)
            return vid, t
        frames = []
        for p in paths:
            with Image.open(p) as im:
                im = im.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            arr = (arr - self.IMAGENET_MEAN) / self.IMAGENET_STD
            frames.append(arr.transpose(2, 0, 1))  # (C, H, W)
        clip = np.stack(frames, axis=0).astype(np.float32)  # (T, C, H, W)
        return vid, torch.from_numpy(clip)


def _load_videomae_encoder(hf_id: str, num_frames: int, image_size: int):
    """Return a frozen VideoMAE encoder in eval mode."""
    from transformers import VideoMAEConfig, VideoMAEModel

    cfg = VideoMAEConfig.from_pretrained(
        hf_id, num_frames=num_frames, image_size=image_size, drop_path_rate=0.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VideoMAEModel.from_pretrained(hf_id, config=cfg)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _pool_to_future_tokens(
    tokens: torch.Tensor,
    n_temporal: int,
    n_spatial_side: int,
    spatial_pool: int,
    n_future_temporal: int,
) -> torch.Tensor:
    """(B, N=n_temporal*S*S, d) -> (B, n_future_temporal * spatial_pool^2, d).

    1. reshape to (B, T, S, S, d)
    2. permute to (B*T, d, S, S) for adaptive_avg_pool2d
    3. pool to (B*T, d, P, P)
    4. reshape to (B, T, P*P, d)
    5. keep last n_future_temporal temporal positions, flatten over time+space
    """
    B, N, D = tokens.shape
    S = n_spatial_side
    assert N == n_temporal * S * S, f"unexpected token shape: N={N} vs T*S*S={n_temporal * S * S}"
    x = tokens.reshape(B, n_temporal, S, S, D).permute(0, 1, 4, 2, 3).contiguous()
    x = x.reshape(B * n_temporal, D, S, S)
    x = torch.nn.functional.adaptive_avg_pool2d(x, output_size=spatial_pool)
    x = x.reshape(B, n_temporal, D, spatial_pool, spatial_pool)
    x = x.permute(0, 1, 3, 4, 2).reshape(B, n_temporal, spatial_pool * spatial_pool, D)
    x = x[:, -n_future_temporal:, :, :]
    return x.reshape(B, n_future_temporal * spatial_pool * spatial_pool, D)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    split = str(cfg.dataset.get("split", "val")).lower()
    if split not in ("train", "val", "test"):
        raise SystemExit(f"dataset.split must be train|val|test, got {split!r}")

    vc = cfg.get("vmae_cache", {})
    hf_id = str(vc.get("hf_id", "MCG-NJU/videomae-large"))
    num_frames = int(vc.get("num_frames", 16))
    image_size = int(vc.get("image_size", 224))
    spatial_pool = int(vc.get("spatial_pool", 4))
    n_future_temporal = int(vc.get("n_future_temporal", 6))
    batch_size = int(vc.get("batch_size", 4))
    num_workers = int(vc.get("num_workers", 4))

    # Tubelet (2, 16, 16) -> temporal=num_frames//2, spatial=image_size//16.
    n_temporal = num_frames // 2
    n_spatial_side = image_size // 16
    n_tokens_out = n_future_temporal * spatial_pool * spatial_pool

    split_root = Path(
        cfg.dataset.train_dir if split == "train"
        else cfg.dataset.val_dir if split == "val"
        else cfg.dataset.test_dir
    ).resolve()

    cache_dir = _resolve_under_launch_dir(
        str(vc.get("cache_dir", "cache/vmae_future"))
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{split}.parquet"
    force = bool(cfg.dataset.get("force_recompute", False))
    if out_path.is_file() and not force:
        print(f"[vmae_future_cache] cache exists: {out_path}  "
              "(pass dataset.force_recompute=true to redo)")
        return

    samples = _gather_video_dirs(split_root)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        samples = samples[: int(max_samples)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[vmae_future_cache] split={split} n_videos={len(samples)} hf_id={hf_id} "
        f"num_frames={num_frames} image_size={image_size} "
        f"n_tokens_out={n_tokens_out} device={device}",
        flush=True,
    )

    model = _load_videomae_encoder(hf_id, num_frames=num_frames, image_size=image_size).to(device)
    token_dim = int(model.config.hidden_size)

    ds = _ClipDataset(samples, num_frames=num_frames, image_size=image_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as e:
        raise SystemExit(f"pyarrow not installed ({e}); add 'pyarrow>=14' to pyproject.toml deps.")

    # Stream RecordBatches via ParquetWriter to bound peak RAM. The earlier
    # accumulate-then-stack-then-write pattern hit ~50 GB peak on the train
    # split (45k clips × 96 × 1024 × 4 B = 17 GB held twice during np.stack +
    # once more inside pyarrow), and got OOM-killed at 99%. Downstream reader
    # (video_dataset_with_vmae_cache) uses video_id dict lookup so row order
    # in the file is irrelevant.
    flat_dim = n_tokens_out * token_dim
    schema = pa.schema(
        [
            ("video_id", pa.string()),
            ("tokens", pa.list_(pa.float32(), flat_dim)),
        ],
        metadata={
            b"n_tokens": str(n_tokens_out).encode(),
            b"token_dim": str(token_dim).encode(),
            b"hf_id": hf_id.encode(),
            b"num_frames": str(num_frames).encode(),
            b"image_size": str(image_size).encode(),
            b"spatial_pool": str(spatial_pool).encode(),
            b"n_future_temporal": str(n_future_temporal).encode(),
        },
    )
    chunk_rows = int(vc.get("write_chunk_rows", 256))  # ~100 MB at 393 KB/row
    tmp = out_path.with_suffix(".parquet.tmp")
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    rows_written = 0
    buf_ids: List[str] = []
    buf_flats: List[np.ndarray] = []

    def _flush() -> None:
        nonlocal rows_written, buf_ids, buf_flats
        if not buf_ids:
            return
        batch = pa.record_batch(
            {
                "video_id": pa.array(buf_ids, type=pa.string()),
                "tokens": pa.array(buf_flats, type=pa.list_(pa.float32(), flat_dim)),
            },
            schema=schema,
        )
        writer.write_batch(batch)
        rows_written += len(buf_ids)
        buf_ids = []
        buf_flats = []

    t0 = time.time()
    with torch.no_grad():
        for i, (vids, videos) in enumerate(loader, start=1):
            videos = videos.to(device, non_blocking=True)
            out = model(videos).last_hidden_state  # (B, T*S*S, d)
            pooled = _pool_to_future_tokens(
                out, n_temporal=n_temporal, n_spatial_side=n_spatial_side,
                spatial_pool=spatial_pool, n_future_temporal=n_future_temporal,
            )  # (B, n_tokens_out, d)
            flat = pooled.reshape(pooled.size(0), -1).float().cpu().numpy().astype(np.float32)
            buf_ids.extend(list(vids))
            buf_flats.extend(list(flat))
            if len(buf_ids) >= chunk_rows:
                _flush()
            if i % 25 == 0:
                done = rows_written + len(buf_ids)
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(samples) - done) / max(rate, 1e-6)
                print(f"  {done}/{len(samples)} ({rate:.1f}/s, eta {eta / 60:.1f}m)", flush=True)

    _flush()
    writer.close()
    tmp.replace(out_path)

    elapsed = time.time() - t0
    print(
        f"[vmae_future_cache] wrote {out_path}  rows={rows_written}  "
        f"n_tokens={n_tokens_out}  token_dim={token_dim}  elapsed={elapsed / 60:.1f}m"
    )


if __name__ == "__main__":
    main()
