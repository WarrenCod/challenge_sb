"""Extract per-clip MediaPipe Hands features and cache to a single Parquet file.

Per clip (4 frames), the feature vector is:

  Per-frame block (×4):
    21 keypoints × (x, y, z)  = 63 floats   (image-normalised coords [0..1])
    hand_present              = 1 float    (1.0 if hand detected, else 0.0)
    bbox (x, y, w, h)         = 4 floats   (image-normalised)
  → 68 floats per frame, 272 floats for the 4-frame block

  Aggregate features (computed across the 4 frames):
    trajectory_norm       = ||(x_f3, y_f3) - (x_f0, y_f0)|| of wrist (keypoint 0)
    motion_direction      = atan2(dy, dx) of the wrist
    velocity_per_step     = 3 floats (norm of wrist delta between f0-f1, f1-f2, f2-f3)
    n_frames_with_hand    = 1 float (0..4)
  → 6 floats

  Total: 278 floats per clip.

When MediaPipe detects 0 hands on a frame, all 68 numbers for that frame are
zero AND hand_present=0. When 2 hands are detected, we keep the highest-score
one. Multi-hand interaction is out of scope for v1.

The output is a single Parquet file (one row per clip) keyed by video_id,
loadable in O(1) at training time. Pyarrow handles the dense numpy column.

Run from the repo root::

    python src/preprocessing/hand_features.py dataset.split=val
    python src/preprocessing/hand_features.py dataset.split=test
    python src/preprocessing/hand_features.py dataset.split=train  # ~3 hours

Options::

    dataset.force_recompute=true   # ignore existing cache
    dataset.num_workers=8          # multiprocessing pool size for parallel extraction
    dataset.max_samples=64         # limit for smoke testing
"""

from __future__ import annotations

import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Any, Dict, List, Optional, Sequence, Tuple

import hydra
import numpy as np
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

# Per-clip feature contract.
N_KEYPOINTS = 21
PER_KEYPOINT_DIMS = 3
PER_FRAME_DIM = N_KEYPOINTS * PER_KEYPOINT_DIMS + 1 + 4  # 63 + 1 + 4 = 68
N_AGGREGATE = 6
NUM_FRAMES = 4
FEATURE_DIM = PER_FRAME_DIM * NUM_FRAMES + N_AGGREGATE  # 272 + 6 = 278


def _resolve_under_launch_dir(p_str: str) -> Path:
    p = Path(p_str)
    if not p.is_absolute():
        p = Path(get_original_cwd()) / p
    return p


def _pick_4_frame_paths(video_dir: Path) -> Optional[List[Path]]:
    """Same logic as VideoFrameDataset._pick_frame_indices for num_frames=4."""
    frames: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        frames.extend(sorted(video_dir.glob(ext)))
    frames = sorted(frames, key=lambda p: p.name)
    if not frames:
        return None
    n = len(frames)
    if n == 1:
        return frames * NUM_FRAMES
    positions = np.linspace(0, n - 1, num=NUM_FRAMES)
    return [frames[int(round(float(x)))] for x in positions]


def _extract_one_frame(
    img_path: Path,
    detector,
) -> np.ndarray:
    """Return a (PER_FRAME_DIM,) float32 vector."""
    from PIL import Image
    import mediapipe as mp

    out = np.zeros(PER_FRAME_DIM, dtype=np.float32)
    try:
        with Image.open(img_path) as im:
            rgb = np.array(im.convert("RGB"))
        results = detector.process(rgb)
    except Exception:
        return out

    if not results.multi_hand_landmarks:
        return out

    # Pick the highest-confidence hand if multiple.
    best_idx = 0
    if results.multi_handedness:
        scores = [hh.classification[0].score for hh in results.multi_handedness]
        best_idx = int(np.argmax(scores))
    landmarks = results.multi_hand_landmarks[best_idx].landmark
    kp = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32
    )  # (21, 3) in normalized [0..1] (z is approx depth, also normalized)
    out[: N_KEYPOINTS * PER_KEYPOINT_DIMS] = kp.reshape(-1)
    out[N_KEYPOINTS * PER_KEYPOINT_DIMS] = 1.0  # hand_present
    # Bounding box from keypoints (normalized coords).
    xs = kp[:, 0]
    ys = kp[:, 1]
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    out[N_KEYPOINTS * PER_KEYPOINT_DIMS + 1 : N_KEYPOINTS * PER_KEYPOINT_DIMS + 5] = (
        x_min,
        y_min,
        x_max - x_min,
        y_max - y_min,
    )
    return out


def _aggregate(per_frame: np.ndarray) -> np.ndarray:
    """per_frame: (4, PER_FRAME_DIM). Returns (N_AGGREGATE,)."""
    # Wrist is keypoint 0; xy at indices [0, 1].
    wrist_xy = per_frame[:, :2]  # (4, 2)
    present = per_frame[:, N_KEYPOINTS * PER_KEYPOINT_DIMS]  # (4,)
    dx = wrist_xy[3, 0] - wrist_xy[0, 0]
    dy = wrist_xy[3, 1] - wrist_xy[0, 1]
    traj_norm = float(math.hypot(dx, dy))
    motion_dir = float(math.atan2(dy, dx))
    deltas = np.diff(wrist_xy, axis=0)  # (3, 2)
    vel = np.linalg.norm(deltas, axis=1).astype(np.float32)  # (3,)
    n_present = float(present.sum())
    return np.array(
        [traj_norm, motion_dir, vel[0], vel[1], vel[2], n_present], dtype=np.float32
    )


def _extract_clip(args: Tuple[str, str]) -> Tuple[str, Optional[np.ndarray]]:
    """Top-level for multiprocessing.Pool: takes (video_id, video_dir_str)."""
    video_id, video_dir_str = args
    try:
        # mediapipe must be re-imported per worker (it isn't fork-safe).
        import mediapipe as mp

        detector = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.4,
        )
    except Exception as e:
        print(f"[hand_features] worker init failed: {e}", flush=True)
        return video_id, None

    video_dir = Path(video_dir_str)
    paths = _pick_4_frame_paths(video_dir)
    if paths is None:
        return video_id, None
    per_frame = np.stack([_extract_one_frame(p, detector) for p in paths], axis=0)
    agg = _aggregate(per_frame)
    feat = np.concatenate([per_frame.reshape(-1), agg], axis=0).astype(np.float32)
    assert feat.shape == (FEATURE_DIM,), feat.shape
    detector.close()
    return video_id, feat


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
    # Test split has no class subfolders.
    if not out:
        for v in sorted(split_root.iterdir()):
            if not v.is_dir():
                continue
            out.append((v.name, v))
    out.sort(key=lambda x: x[0])  # deterministic key order
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    split = str(cfg.dataset.get("split", "val")).lower()
    if split not in ("train", "val", "test"):
        raise SystemExit(f"dataset.split must be train|val|test, got {split!r}")

    split_root = Path(
        cfg.dataset.train_dir if split == "train"
        else cfg.dataset.val_dir if split == "val"
        else cfg.dataset.test_dir
    ).resolve()

    cache_dir = _resolve_under_launch_dir(str(cfg.dataset.get("hand_cache_dir", "cache/hand_features")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{split}.parquet"
    force = bool(cfg.dataset.get("force_recompute", False))
    if out_path.is_file() and not force:
        print(f"[hand_features] cache exists: {out_path}  (pass dataset.force_recompute=true to redo)")
        return

    samples = _gather_video_dirs(split_root)
    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        samples = samples[: int(max_samples)]

    n_workers = int(cfg.dataset.get("num_workers", os.cpu_count() or 4))
    print(
        f"[hand_features] split={split} root={split_root} "
        f"n_videos={len(samples)} workers={n_workers} -> {out_path}",
        flush=True,
    )

    t0 = time.time()
    video_ids: List[str] = []
    feats: List[np.ndarray] = []
    failed: List[str] = []
    args = [(vid, str(d)) for vid, d in samples]
    with Pool(processes=n_workers) as pool:
        for i, (vid, feat) in enumerate(pool.imap_unordered(_extract_clip, args, chunksize=8), start=1):
            if feat is None:
                failed.append(vid)
                # Insert a zero row so every video has a feature; flag via aggregate n_present == 0.
                feat = np.zeros(FEATURE_DIM, dtype=np.float32)
            video_ids.append(vid)
            feats.append(feat)
            if i % 500 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (len(samples) - i) / rate if rate > 0 else 0
                print(f"  {i}/{len(samples)} ({rate:.1f}/s, eta {eta / 60:.1f}m)", flush=True)

    # Re-sort by video_id for determinism (Pool returns in arbitrary order).
    order = np.argsort(video_ids)
    video_ids = [video_ids[i] for i in order]
    feats_arr = np.stack([feats[i] for i in order], axis=0).astype(np.float32)

    # ---------- write Parquet ----------
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as e:
        raise SystemExit(
            f"pyarrow not installed ({e}); add 'pyarrow>=14' to pyproject.toml deps."
        )
    table = pa.table(
        {
            "video_id": pa.array(video_ids, type=pa.string()),
            # Fixed-size list column — 1 numpy array per cell.
            "feat": pa.array(list(feats_arr), type=pa.list_(pa.float32(), FEATURE_DIM)),
        }
    )
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)

    elapsed = time.time() - t0
    print(
        f"[hand_features] wrote {out_path}  rows={len(video_ids)}  feature_dim={FEATURE_DIM}  "
        f"elapsed={elapsed / 60:.1f}m  failed={len(failed)}"
    )


if __name__ == "__main__":
    main()
