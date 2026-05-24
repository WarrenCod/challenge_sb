"""VideoFrameDataset variant that feeds the label into a label-aware clip pipeline.

The standard ``VideoFrameDataset`` has a ``clip_transform`` callable with
signature ``(List[Image]) -> Tensor`` — the label is added at the end. That's
fine for pixel-only augmentations, but the project's *one* permitted horizontal
flip (ConditionalHFlipWithLabelSwap, class pair {(18,19)}) needs to swap the
label as a function of the flip outcome.

This class accepts a ``LabelAwareClipPipeline`` (from
``src.dataset.augmentations``) whose signature is
``(List[Image], int) -> (Tensor, int)`` and exposes the swapped label.

For models that also use cached extras (hand features, vmae future tokens),
build a separate composed subclass that delegates to this class for the video
+ label path. The two paths are orthogonal so we don't pre-combine them here.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image

from dataset.augmentations import LabelAwareClipPipeline
from dataset.video_dataset import VideoFrameDataset, _list_frame_paths, _pick_frame_indices


class LabelAwareVideoFrameDataset(VideoFrameDataset):
    """VideoFrameDataset that feeds the label into a LabelAwareClipPipeline.

    Constructor accepts the SAME args as the base class, but the
    ``clip_transform`` MUST be a ``LabelAwareClipPipeline``. We override
    ``__getitem__`` to thread the label through.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.clip_transform, LabelAwareClipPipeline):
            raise ValueError(
                "LabelAwareVideoFrameDataset requires clip_transform to be a "
                "LabelAwareClipPipeline; got "
                f"{type(self.clip_transform).__name__}"
            )

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        video_dir, label = self.samples[index]
        frame_paths = _list_frame_paths(video_dir)
        total_frames = self.num_frames + self.num_aux_frames
        indices = _pick_frame_indices(
            len(frame_paths), total_frames, offset=self.frame_offset
        )
        pil_frames: List[Image.Image] = []
        for frame_index in indices:
            path = frame_paths[frame_index]
            with Image.open(path) as image:
                pil_frames.append(image.convert("RGB"))
        video_tensor, swapped_label = self.clip_transform(pil_frames, int(label))
        return video_tensor, torch.tensor(swapped_label, dtype=torch.long)
