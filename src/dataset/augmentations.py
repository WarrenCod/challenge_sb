"""Video clip augmentations, tiered for risk and project-specific constraints.

Three tiers, each strictly additive:

  Tier 1 (safe, always on with the 'heavy' preset):
    - ConsistentResizedCrop:  per-clip RandomResizedCrop with consistent params
    - ConsistentColorJitter:  per-clip ColorJitter with consistent params
    - ConsistentNormalize:    ToTensor + Normalize

  Tier 2 (regularising, on by default with 'heavy'):
    - ConsistentRandomErasing:  same rectangle erased on every frame
    - ConsistentRandAugment:    re-seeded per clip so each frame gets the same op

  Tier 3 (label-aware / risk-bearing, opt-in):
    - ConditionalHFlipWithLabelSwap:  the ONLY horizontal-flip path allowed in
      this project. The flip is gated on the clip's label belonging to a
      symmetric pair (default {(18, 19)}, "Putting something next to ..."
      vs "Putting something behind ..."); when applied, the label is swapped
      to its partner. Outside this class, no horizontal flip is permitted —
      a project-wide test enforces that (tests/test_augmentations.py).

All transforms take and return a list of PIL frames except the final
ConsistentNormalize, which converts to a single (T, C, H, W) tensor.

Compose these into a ClipPipeline at module construction time and pass that
into ``VideoFrameDataset(clip_transform=...)``. The pipeline never reaches
into the dataset's internal RNG — it draws from the global random state
inside __call__, which is fine because each clip is sampled once.

For label-aware augmentations, the pipeline needs the label; we wire that in
through a small dataset hook (see ``LabelAwareClipPipeline``) instead of
breaking the existing clip_transform signature.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Set, Tuple

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import ColorJitter, RandAugment, RandomErasing, RandomResizedCrop


# ---------------------------------------------------------------------------
# Tier 1
# ---------------------------------------------------------------------------


@dataclass
class ConsistentResize:
    """Deterministic resize to (image_size, image_size). Used as the no-op stage
    for the 'none' preset and for val/eval pipelines."""

    image_size: int = 224

    def __call__(self, frames: List[Image.Image]) -> List[Image.Image]:
        return [f.resize((self.image_size, self.image_size), Image.BILINEAR) for f in frames]


@dataclass
class ConsistentResizedCrop:
    image_size: int = 224
    scale: Tuple[float, float] = (0.6, 1.0)
    ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0)

    def __call__(self, frames: List[Image.Image]) -> List[Image.Image]:
        i, j, h, w = RandomResizedCrop.get_params(frames[0], scale=self.scale, ratio=self.ratio)
        return [
            TF.resized_crop(f, i, j, h, w, [self.image_size, self.image_size]) for f in frames
        ]


@dataclass
class ConsistentColorJitter:
    brightness: float = 0.3
    contrast: float = 0.3
    saturation: float = 0.3
    hue: float = 0.1

    def __call__(self, frames: List[Image.Image]) -> List[Image.Image]:
        b_range = (max(0.0, 1 - self.brightness), 1 + self.brightness) if self.brightness > 0 else None
        c_range = (max(0.0, 1 - self.contrast), 1 + self.contrast) if self.contrast > 0 else None
        s_range = (max(0.0, 1 - self.saturation), 1 + self.saturation) if self.saturation > 0 else None
        h_range = (-self.hue, self.hue) if self.hue > 0 else None
        fn_idx, b, c, s, h_factor = ColorJitter.get_params(b_range, c_range, s_range, h_range)
        out = []
        for img in frames:
            for fid in fn_idx:
                if fid == 0 and b is not None:
                    img = TF.adjust_brightness(img, b)
                elif fid == 1 and c is not None:
                    img = TF.adjust_contrast(img, c)
                elif fid == 2 and s is not None:
                    img = TF.adjust_saturation(img, s)
                elif fid == 3 and h_factor is not None:
                    img = TF.adjust_hue(img, h_factor)
            out.append(img)
        return out


# ---------------------------------------------------------------------------
# Tier 2
# ---------------------------------------------------------------------------


@dataclass
class ConsistentRandAugment:
    num_ops: int = 2
    magnitude: int = 9

    def __post_init__(self) -> None:
        self._aug = RandAugment(num_ops=self.num_ops, magnitude=self.magnitude)

    def __call__(self, frames: List[Image.Image]) -> List[Image.Image]:
        # Replay the same RNG seed across frames so each gets the same op chain.
        seed = random.randint(0, 2**32 - 1)
        out = []
        for img in frames:
            random.seed(seed)
            torch.manual_seed(seed)
            out.append(self._aug(img))
        return out


@dataclass
class ConsistentNormalize:
    image_size: int = 224
    use_imagenet_norm: bool = True

    def __post_init__(self) -> None:
        if self.use_imagenet_norm:
            self.mean = [0.485, 0.456, 0.406]
            self.std = [0.229, 0.224, 0.225]
        else:
            self.mean = [0.5, 0.5, 0.5]
            self.std = [0.5, 0.5, 0.5]

    def __call__(self, frames: List[Image.Image]) -> torch.Tensor:
        tensors = [
            TF.normalize(TF.to_tensor(img), mean=self.mean, std=self.std) for img in frames
        ]
        return torch.stack(tensors, dim=0)  # (T, C, H, W)


@dataclass
class ConsistentRandomErasing:
    """Same rectangle erased on every frame. Applied after Normalize (operates on a tensor)."""

    p: float = 0.25
    scale: Tuple[float, float] = (0.02, 0.33)
    ratio: Tuple[float, float] = (0.3, 3.3)
    value: float = 0.0

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or random.random() >= self.p:
            return clip
        i, j, h, w, v = RandomErasing.get_params(
            clip[0], scale=self.scale, ratio=self.ratio, value=[self.value]
        )
        clip = clip.clone()
        clip[:, :, i : i + h, j : j + w] = v
        return clip


# ---------------------------------------------------------------------------
# Tier 3 — label-aware HFlip with symmetric-pair label swap
# ---------------------------------------------------------------------------


@dataclass
class ConditionalHFlipWithLabelSwap:
    """The ONE horizontal-flip path allowed in this project.

    Flips only when the clip's label is part of a configured symmetric pair.
    When the flip is applied, the label is swapped to its partner.

    Default class_pairs={(18, 19)} matches SSv2:
        18 = "Putting something next to something"
        19 = "Putting something behind something"
    (Other plausible left/right pairs like 14↔15 are out-of-scope for v1 —
    they look symmetric but the dataset labels them directionally.)

    Project guard: any usage of horizontal flip OUTSIDE this class is a bug.
    See tests/test_augmentations.py for the enforcement test.
    """

    p: float = 0.5
    class_pairs: Set[Tuple[int, int]] = field(default_factory=lambda: {(18, 19)})

    def __post_init__(self) -> None:
        # Build a label -> partner-label map for O(1) swap.
        m = {}
        for a, b in self.class_pairs:
            m[int(a)] = int(b)
            m[int(b)] = int(a)
        self._swap = m

    def __call__(
        self, frames: List[Image.Image], label: int
    ) -> Tuple[List[Image.Image], int]:
        if label not in self._swap:
            return frames, label
        if random.random() >= self.p:
            return frames, label
        flipped = [TF.hflip(f) for f in frames]
        return flipped, self._swap[label]


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


@dataclass
class ClipPipeline:
    """Compose a list of PIL-list-in/PIL-list-out transforms, then Normalize,
    then optional ConsistentRandomErasing (tensor-in/tensor-out).

    Signature matches ``VideoFrameDataset.clip_transform``: PIL list -> Tensor.
    """

    pil_stages: List[Callable[[List[Image.Image]], List[Image.Image]]]
    normalize: ConsistentNormalize
    tensor_stages: List[Callable[[torch.Tensor], torch.Tensor]] = field(default_factory=list)

    def __call__(self, frames: List[Image.Image]) -> torch.Tensor:
        for stage in self.pil_stages:
            frames = stage(frames)
        clip = self.normalize(frames)
        for stage in self.tensor_stages:
            clip = stage(clip)
        return clip


@dataclass
class LabelAwareClipPipeline:
    """Like ClipPipeline but the label-aware HFlip runs first and can change
    the label. Callable signature: (frames, label) -> (tensor, label).

    Datasets that wrap this pipeline must pass the label in and accept a
    possibly-different label back; ``LabelAwareVideoFrameDataset`` (see
    ``src/dataset/video_dataset.py`` integration in this branch) is the
    canonical wrapper.
    """

    hflip: ConditionalHFlipWithLabelSwap
    pil_stages: List[Callable[[List[Image.Image]], List[Image.Image]]]
    normalize: ConsistentNormalize
    tensor_stages: List[Callable[[torch.Tensor], torch.Tensor]] = field(default_factory=list)

    def __call__(
        self, frames: List[Image.Image], label: int
    ) -> Tuple[torch.Tensor, int]:
        frames, label = self.hflip(frames, label)
        for stage in self.pil_stages:
            frames = stage(frames)
        clip = self.normalize(frames)
        for stage in self.tensor_stages:
            clip = stage(clip)
        return clip, label


# ---------------------------------------------------------------------------
# Preset builders (used by configs/augmentation/{heavy,light,none}.yaml)
# ---------------------------------------------------------------------------


def build_pipeline(
    preset: str,
    image_size: int,
    use_imagenet_norm: bool,
    hflip_pairs: Optional[Iterable[Tuple[int, int]]] = None,
    hflip_prob: float = 0.0,
    aug_strength: float = 1.0,
):
    """Construct a clip-augmentation pipeline by preset name.

    aug_strength in [0, 1] scales Tier-1/2 magnitudes linearly. Used by the
    epoch-level schedule (warmup then anneal back down).

    Returns a ``LabelAwareClipPipeline`` if hflip_prob > 0 and hflip_pairs is
    non-empty, otherwise a plain ``ClipPipeline``.
    """
    preset = preset.lower()
    s = max(0.0, min(1.0, float(aug_strength)))

    normalize = ConsistentNormalize(image_size=image_size, use_imagenet_norm=use_imagenet_norm)

    if preset == "none":
        return ClipPipeline(
            pil_stages=[ConsistentResize(image_size=image_size)],
            normalize=normalize,
            tensor_stages=[],
        )

    if preset == "light":
        pil_stages = [
            ConsistentResizedCrop(
                image_size=image_size,
                scale=(0.85 - 0.1 * s, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
            ),
            ConsistentColorJitter(
                brightness=0.2 * s, contrast=0.2 * s, saturation=0.2 * s, hue=0.05 * s
            ),
        ]
        tensor_stages = []
    elif preset == "heavy":
        pil_stages = [
            ConsistentResizedCrop(
                image_size=image_size,
                scale=(0.6 - 0.2 * s, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
            ),
            ConsistentColorJitter(
                brightness=0.4 * s, contrast=0.4 * s, saturation=0.4 * s, hue=0.1 * s
            ),
            ConsistentRandAugment(num_ops=2, magnitude=int(round(9 * s))),
        ]
        tensor_stages = [ConsistentRandomErasing(p=0.25 * s)]
    else:
        raise ValueError(f"Unknown augmentation preset: {preset!r}")

    if hflip_prob > 0 and hflip_pairs:
        pairs = {tuple(map(int, p)) for p in hflip_pairs}
        hflip = ConditionalHFlipWithLabelSwap(p=hflip_prob, class_pairs=pairs)
        return LabelAwareClipPipeline(
            hflip=hflip, pil_stages=pil_stages, normalize=normalize, tensor_stages=tensor_stages
        )
    return ClipPipeline(pil_stages=pil_stages, normalize=normalize, tensor_stages=tensor_stages)


# ---------------------------------------------------------------------------
# Mixup / CutMix sampler
# ---------------------------------------------------------------------------


def cutmix_batch(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """Cutmix on (B, T, C, H, W) clips: same rectangular cut applied across all frames.

    Returns ``(x_mixed, (y_a, y_b, lam))`` matching the mixup signature so the
    training loop can route either through ``loss = lam * ce(y_a) + (1-lam) * ce(y_b)``.
    """
    if alpha <= 0:
        return x, (y, y, 1.0)
    import numpy as np

    lam = float(np.random.beta(alpha, alpha))
    B, _T, _C, H, W = x.shape
    perm = torch.randperm(B, device=x.device)

    # cut size from lam (the standard CutMix recipe)
    cut_ratio = (1.0 - lam) ** 0.5
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)
    cy = int(torch.randint(0, H, (1,)).item())
    cx = int(torch.randint(0, W, (1,)).item())
    y1 = max(0, cy - cut_h // 2)
    y2 = min(H, cy + cut_h // 2)
    x1 = max(0, cx - cut_w // 2)
    x2 = min(W, cx + cut_w // 2)

    x_mixed = x.clone()
    x_mixed[:, :, :, y1:y2, x1:x2] = x[perm][:, :, :, y1:y2, x1:x2]
    # Adjust lam to the actual cut area (the original sample-based lam can drift).
    lam = 1.0 - ((y2 - y1) * (x2 - x1)) / float(H * W)
    return x_mixed, (y, y[perm], lam)


def select_mixed_batch(x: torch.Tensor, y: torch.Tensor, *, mixup_alpha: float, cutmix_alpha: float, p_cutmix: float = 0.5):
    """Per-batch dispatch: with probability p_cutmix use cutmix, otherwise mixup.

    Either alpha can be zero to disable that branch (if both zero, the result
    is the input unchanged with a trivial (y, y, 1.0) tuple).
    """
    import numpy as np

    use_cutmix = (cutmix_alpha > 0) and (mixup_alpha == 0 or np.random.rand() < p_cutmix)
    if use_cutmix:
        return cutmix_batch(x, y, cutmix_alpha)
    if mixup_alpha > 0:
        from utils import mixup_batch  # avoid circular import at module load
        return mixup_batch(x, y, mixup_alpha)
    return x, (y, y, 1.0)
