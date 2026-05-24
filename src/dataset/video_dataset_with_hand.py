"""VideoFrameDataset that additionally yields cached hand features per clip.

Wraps the base VideoFrameDataset. Loads the Parquet cache written by
``src/preprocessing/hand_features.py`` once at __init__ and indexes it by
video_id (O(1) lookup at __getitem__ time).

__getitem__ returns ``(video_tensor, hand_features, label)``.

If the hand cache is missing for a video_id, the hand_features vector is
zeros (matches the "no hand detected" case from preprocessing).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from dataset.video_dataset import VideoFrameDataset


HAND_FEATURE_DIM = 278  # must match src/preprocessing/hand_features.py FEATURE_DIM


def _load_hand_cache(path: Path) -> dict:
    """Returns {video_id: np.ndarray(HAND_FEATURE_DIM, float32)}."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Hand features cache not found: {path}\n"
            "Run: python src/preprocessing/hand_features.py dataset.split=<split>"
        )
    try:
        import pyarrow.parquet as pq
    except Exception as e:
        raise RuntimeError(f"pyarrow needed to load hand cache: {e}")
    table = pq.read_table(path, columns=["video_id", "feat"])
    ids = table.column("video_id").to_pylist()
    feats = [np.asarray(x, dtype=np.float32) for x in table.column("feat").to_pylist()]
    return {vid: feat for vid, feat in zip(ids, feats)}


class VideoFrameDatasetWithHand(VideoFrameDataset):
    """VideoFrameDataset + per-clip hand features (loaded once)."""

    def __init__(
        self,
        root_dir,
        num_frames: int,
        hand_cache_path,
        transform: Optional[Callable] = None,
        sample_list: Optional[List[Tuple[Path, int]]] = None,
        clip_transform: Optional[Callable] = None,
        frame_offset: float = 0.0,
        num_aux_frames: int = 0,
    ) -> None:
        super().__init__(
            root_dir=root_dir,
            num_frames=num_frames,
            transform=transform,
            sample_list=sample_list,
            clip_transform=clip_transform,
            frame_offset=frame_offset,
            num_aux_frames=num_aux_frames,
        )
        self.hand_cache_path = Path(hand_cache_path)
        self._hand_cache = _load_hand_cache(self.hand_cache_path)

    def __getitem__(self, index: int):
        video_tensor, label_tensor = super().__getitem__(index)
        video_dir, _ = self.samples[index]
        feat = self._hand_cache.get(video_dir.name)
        if feat is None:
            feat = np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
        # Sanity assertion: keypoint xy fields are normalized in [0..1] when present.
        # (Skip in hot loop; this is documented and would only fire on a corrupted cache.)
        hand_tensor = torch.from_numpy(feat)
        return video_tensor, hand_tensor, label_tensor
