"""Causal V-JEPA dataset.

Each __getitem__ returns TWO disjoint clips from the same video:
  - past clip:   T contiguous-at-stride frames starting at p0
  - future clip: T contiguous-at-stride frames starting at f0,
                 with f0 >= p0 + T*stride + gap

Both clips pass through the SAME clip-consistent augmentation (RandomResizedCrop
coords, color jitter, etc. shared across all 2T frames). This is critical: if
past and future have different crops, the model is forced to predict both the
temporal dynamics AND the random spatial shift, which is impossible.

The gap is sampled uniformly from [gap_min, gap_max] each call — a curriculum
knob. Small gap = very predictable next-clip; large gap = harder. Default
[1, 8] frames keeps it manageable at the start.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from dataset.video_dataset import _list_frame_paths, collect_video_samples


def _pick_two_clip_indices(
    num_available: int,
    num_frames: int,
    gap_min: int,
    gap_max: int,
) -> Tuple[List[int], List[int]]:
    """Pick (past_indices, future_indices) for one video.

    Chooses a stride from {1, 2, 4} (largest that fits both clips + gap), then
    a random past start and a random future start. Falls back to the deterministic
    linspace path for very short videos.
    """
    if num_available <= 0 or num_frames <= 0:
        raise ValueError("bad shapes")

    # Need at least 2*T frames + gap_min in the video, at any stride.
    candidates = []
    for s in (1, 2, 4):
        needed = 2 * (s * (num_frames - 1) + 1) + gap_min
        if needed <= num_available:
            candidates.append(s)

    if not candidates:
        # Tiny video — just split linspace in half (both clips overlap; degenerate but safe).
        half = max(1, num_available // 2)
        past = [int(i * (half - 1) / max(1, num_frames - 1)) for i in range(num_frames)]
        future = [half + int(i * (max(1, num_available - half) - 1) / max(1, num_frames - 1))
                  for i in range(num_frames)]
        return past, future

    stride = random.choice(candidates)
    clip_span = stride * (num_frames - 1) + 1            # frames covered by one clip
    # Budget: past_start in [0, A]; gap in [gap_min, min(gap_max, slack)]; future_start = past_start + clip_span + gap.
    # Total frames consumed: past_start + 2*clip_span + gap <= num_available - 1
    # → past_start + gap <= num_available - 1 - 2*clip_span
    budget = num_available - 1 - 2 * clip_span
    # Pick gap first (clamp gap_max by what fits even at past_start=0)
    gmax = min(gap_max, max(gap_min, budget))
    gap = random.randint(gap_min, gmax)
    max_past_start = budget - gap
    past_start = random.randint(0, max(0, max_past_start))
    future_start = past_start + clip_span + gap

    past = [past_start + i * stride for i in range(num_frames)]
    future = [future_start + i * stride for i in range(num_frames)]
    return past, future


class CausalVJEPADataset(Dataset):
    """Returns (past_clip, future_clip, label) tuples for causal V-JEPA pretraining.

    past_clip and future_clip are each (T, C, H, W) tensors that have been
    augmented with the SAME parameters (single RandomResizedCrop, color jitter,
    etc.). The 2T frames are concatenated, augmented as one clip, then split.
    """

    def __init__(
        self,
        root_dir: str | Path,
        num_frames: int,
        clip_transform: Callable[[List[Image.Image]], torch.Tensor],
        gap_min: int = 1,
        gap_max: int = 8,
        sample_list: Optional[List[Tuple[Path, int]]] = None,
    ) -> None:
        if num_frames <= 0:
            raise ValueError("num_frames must be positive")
        if gap_min < 1 or gap_max < gap_min:
            raise ValueError("require 1 <= gap_min <= gap_max")

        self.root_dir = Path(root_dir)
        self.num_frames = num_frames
        self.clip_transform = clip_transform
        self.gap_min = gap_min
        self.gap_max = gap_max

        if sample_list is None:
            self.samples = collect_video_samples(self.root_dir)
        else:
            self.samples = list(sample_list)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        video_dir, label = self.samples[index]
        frame_paths = _list_frame_paths(video_dir)
        n = len(frame_paths)
        past_idx, future_idx = _pick_two_clip_indices(
            n, self.num_frames, self.gap_min, self.gap_max
        )

        # Load 2T frames and augment with SHARED params, then split.
        all_idx = past_idx + future_idx
        pil_frames: List[Image.Image] = []
        for i in all_idx:
            with Image.open(frame_paths[i]) as img:
                pil_frames.append(img.convert("RGB"))

        all_tensor = self.clip_transform(pil_frames)        # (2T, C, H, W)
        past = all_tensor[: self.num_frames]                # (T, C, H, W)
        future = all_tensor[self.num_frames:]               # (T, C, H, W)

        return past, future, torch.tensor(label, dtype=torch.long)
