"""VideoFrameDataset that additionally yields cached VideoMAE future-token bags.

Wraps the base ``VideoFrameDataset``. Loads the Parquet cache written by
``src/preprocessing/vmae_future_cache.py`` once at __init__ and indexes it by
video_id (O(1) lookup at __getitem__ time).

__getitem__ returns ``(video_tensor, vmae_future, label)`` — a 3-tuple.

If a video_id is missing from the cache, the vmae_future tensor is filled with
zeros (matches the "no future tokens" case; the model can learn to ignore them).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from dataset.video_dataset import VideoFrameDataset


def _load_vmae_cache(path: Path):
    """Returns (id_to_tokens dict, n_tokens, token_dim)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"VMAE future cache not found: {path}\n"
            "Run: python src/preprocessing/vmae_future_cache.py dataset.split=<split>"
        )
    try:
        import pyarrow.parquet as pq
    except Exception as e:
        raise RuntimeError(f"pyarrow needed to load vmae cache: {e}")
    table = pq.read_table(path, columns=["video_id", "tokens"])
    meta = table.schema.metadata or {}
    n_tokens = int(meta.get(b"n_tokens", b"0"))
    token_dim = int(meta.get(b"token_dim", b"0"))
    if n_tokens == 0 or token_dim == 0:
        raise RuntimeError(
            f"vmae cache at {path} missing schema metadata (n_tokens/token_dim)"
        )
    ids = table.column("video_id").to_pylist()
    # Tokens column is FixedSizeListArray<float32, n_tokens*token_dim>. Pull the
    # underlying contiguous float32 buffer in one shot — avoids round-tripping
    # through Python floats (28 B each) which would 7x-inflate the cache
    # (e.g. train: 17 GB float32 -> 124 GB Python floats, host-RAM OOM-kill).
    tokens_col = table.column("tokens").combine_chunks()
    values = tokens_col.flatten().to_numpy(zero_copy_only=False).astype(
        np.float32, copy=False
    )
    values = values.reshape(len(ids), n_tokens, token_dim)
    # Per-row views into the single backing buffer; dict overhead is trivial.
    out = {vid: values[i] for i, vid in enumerate(ids)}
    return out, n_tokens, token_dim


class VideoFrameDatasetWithVmaeCache(VideoFrameDataset):
    """VideoFrameDataset + per-clip VideoMAE future token bag (loaded once)."""

    def __init__(
        self,
        root_dir,
        num_frames: int,
        vmae_cache_path,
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
        self.vmae_cache_path = Path(vmae_cache_path)
        self._cache, self.n_tokens, self.token_dim = _load_vmae_cache(self.vmae_cache_path)
        self._zero = np.zeros((self.n_tokens, self.token_dim), dtype=np.float32)

    def __getitem__(self, index: int):
        video_tensor, label_tensor = super().__getitem__(index)
        video_dir, _ = self.samples[index]
        arr = self._cache.get(video_dir.name, self._zero)
        vmae_tensor = torch.from_numpy(arr)
        return video_tensor, vmae_tensor, label_tensor
