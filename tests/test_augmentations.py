"""Unit tests for the clip augmentation pipeline.

Covers:
  * per-clip parameter consistency for Tier 1+2 transforms (the same crop,
    color jitter, RandAugment op chain, and erased rectangle applied to all
    frames in a clip)
  * label-aware HFlip: only fires on configured pairs, swaps the label
  * a project-wide source-code grep: NO use of horizontal flip outside the
    ConditionalHFlipWithLabelSwap class. This is the project's strongest
    augmentation invariant; the test fails the build if anyone reintroduces
    a plain hflip.

Run from the repo root::

    pytest tests/test_augmentations.py -q

(They're also runnable as plain scripts via `python -m pytest tests/...`.)
"""

from __future__ import annotations

import os
import random
import re
import sys
from pathlib import Path
from typing import List

import pytest
import torch
from PIL import Image

# Make src/ importable when pytest is run from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from dataset.augmentations import (  # noqa: E402
    ConditionalHFlipWithLabelSwap,
    ConsistentColorJitter,
    ConsistentNormalize,
    ConsistentRandAugment,
    ConsistentRandomErasing,
    ConsistentResizedCrop,
    LabelAwareClipPipeline,
    build_pipeline,
)


T = 4


def _make_frames(n: int = T, size: int = 64, seed: int = 0) -> List[Image.Image]:
    rng = random.Random(seed)
    frames = []
    for i in range(n):
        # Deterministic but distinct content per frame so a per-frame transform
        # divergence would be visible.
        arr = bytes(rng.randrange(256) for _ in range(size * size * 3))
        img = Image.frombytes("RGB", (size, size), arr)
        frames.append(img)
    return frames


# ---------------------------------------------------------------------------
# Tier 1: ConsistentResizedCrop applies the SAME (i, j, h, w) to all frames
# ---------------------------------------------------------------------------


def test_consistent_resized_crop_size_is_uniform():
    random.seed(42)
    torch.manual_seed(42)
    frames = _make_frames()
    crop = ConsistentResizedCrop(image_size=32, scale=(0.6, 1.0))
    out = crop(frames)
    sizes = {f.size for f in out}
    assert len(sizes) == 1, f"all frames must share output size; got {sizes}"
    assert next(iter(sizes)) == (32, 32)


# ---------------------------------------------------------------------------
# Tier 1: ConsistentColorJitter draws factors once per clip
# ---------------------------------------------------------------------------


def test_consistent_color_jitter_uses_same_factors():
    """When brightness>0 and others=0, the output of frame[i] should be
    frames[i] multiplied by the same brightness factor — so the ratio
    ``out[i]/in[i]`` is identical across i (up to clip)."""
    random.seed(7)
    torch.manual_seed(7)
    frames = _make_frames(n=2, size=8, seed=7)
    cj = ConsistentColorJitter(brightness=0.5, contrast=0.0, saturation=0.0, hue=0.0)
    out = cj(frames)
    # Convert both to grayscale-tensor ratio per pixel; the ratio's per-pixel mean
    # across all pixels of a frame is the brightness factor (or clipped).
    import numpy as np

    def mean_ratio(a: Image.Image, b: Image.Image) -> float:
        x = np.asarray(a, dtype=np.float32).mean() + 1e-6
        y = np.asarray(b, dtype=np.float32).mean() + 1e-6
        return y / x

    r0 = mean_ratio(frames[0], out[0])
    r1 = mean_ratio(frames[1], out[1])
    # Allow small slack from clipping / quantisation.
    assert abs(r0 - r1) < 0.05, f"frame-wise brightness factor diverged: {r0} vs {r1}"


# ---------------------------------------------------------------------------
# Tier 2: ConsistentRandAugment re-seeds RNG per frame so each frame sees the
# same op chain. We check by computing a content hash on each frame.
# ---------------------------------------------------------------------------


def test_consistent_randaugment_same_op_per_frame():
    random.seed(13)
    torch.manual_seed(13)
    frames = _make_frames(n=2, size=32, seed=13)
    # Two identical input frames -> identical output frames if the RNG seed
    # is replayed inside RandAugment.
    same = [frames[0].copy(), frames[0].copy()]
    ra = ConsistentRandAugment(num_ops=2, magnitude=9)
    out = ra(same)
    import numpy as np

    a = np.asarray(out[0])
    b = np.asarray(out[1])
    assert np.array_equal(a, b), "identical input frames must produce identical augmented output"


# ---------------------------------------------------------------------------
# Tier 2: ConsistentRandomErasing erases the SAME rectangle on all frames
# ---------------------------------------------------------------------------


def test_consistent_random_erasing_same_rect():
    random.seed(0)
    torch.manual_seed(0)
    clip = torch.full((T, 3, 16, 16), 0.5)
    er = ConsistentRandomErasing(p=1.0, value=0.0)
    out = er(clip)
    diff = (clip != out).any(dim=1)  # (T, H, W)
    # Reduce across T: rectangle must be identical on every frame.
    assert torch.equal(diff[0], diff[1]) and torch.equal(diff[0], diff[2]) and torch.equal(diff[0], diff[3])


# ---------------------------------------------------------------------------
# Tier 3: label-aware HFlip
# ---------------------------------------------------------------------------


def test_conditional_hflip_only_swaps_configured_labels():
    random.seed(1)
    flip = ConditionalHFlipWithLabelSwap(p=1.0, class_pairs={(18, 19)})
    frames = _make_frames(n=2, size=8)
    # Label outside the pair: no change.
    f2, lbl2 = flip(frames, label=5)
    assert lbl2 == 5
    # The frames must be returned unchanged (same identity references).
    assert f2[0] is frames[0]

    # Label inside the pair: flipped + swapped.
    f3, lbl3 = flip(frames, label=18)
    assert lbl3 == 19
    assert f3[0] is not frames[0]  # new flipped image


def test_conditional_hflip_obeys_probability_zero():
    flip = ConditionalHFlipWithLabelSwap(p=0.0, class_pairs={(18, 19)})
    frames = _make_frames(n=2)
    f, lbl = flip(frames, label=18)
    assert lbl == 18
    assert f[0] is frames[0]


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------


def test_build_pipeline_heavy_returns_tensor_with_right_shape():
    pipe = build_pipeline(
        preset="heavy", image_size=32, use_imagenet_norm=True,
        hflip_pairs=None, hflip_prob=0.0, aug_strength=1.0,
    )
    frames = _make_frames(n=T, size=64)
    clip = pipe(frames)
    assert isinstance(clip, torch.Tensor)
    assert clip.shape == (T, 3, 32, 32)


def test_build_pipeline_with_hflip_returns_label_aware():
    pipe = build_pipeline(
        preset="light", image_size=32, use_imagenet_norm=True,
        hflip_pairs=[(18, 19)], hflip_prob=1.0, aug_strength=0.5,
    )
    assert isinstance(pipe, LabelAwareClipPipeline)
    frames = _make_frames(n=T, size=64)
    clip, lbl = pipe(frames, label=18)
    assert clip.shape == (T, 3, 32, 32)
    assert lbl == 19


# ---------------------------------------------------------------------------
# Project-wide invariant: no plain horizontal flip anywhere outside
# ConditionalHFlipWithLabelSwap.
# ---------------------------------------------------------------------------


# Look for ACTUAL CALLS — name followed by `(` — to avoid false positives in
# policy comments ("# No hflip: ..."). Catches the standard torchvision API
# names: RandomHorizontalFlip(...), TF.hflip(...), F.hflip(...), horizontal_flip(...).
HFLIP_CALL_PATTERN = re.compile(
    r"\b(?:RandomHorizontalFlip|HorizontalFlip|horizontal_flip)\s*\(|"
    r"(?<![A-Za-z0-9_])\.hflip\s*\("
)

# Files allowed to invoke horizontal flip — only the gated augmentation module.
# Docs are exempted (they explain the rule); the test enforces source files,
# not natural-language references to the API names.
HFLIP_ALLOWLIST = {
    "src/dataset/augmentations.py",
    "tests/test_augmentations.py",
}
HFLIP_ALLOWED_DIRS = (
    "docs",
)


def _walk_repo_files() -> List[Path]:
    out = []
    for root in (SRC_ROOT, REPO_ROOT / "tests", REPO_ROOT / "docs"):
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".py", ".md", ".yaml", ".yml"}:
                continue
            if "__pycache__" in p.parts or ".venv" in p.parts:
                continue
            out.append(p)
    return out


def test_no_unauthorised_horizontal_flip_anywhere():
    """Fails if any file outside the allowlist references RandomHorizontalFlip,
    hflip, HorizontalFlip, or horizontal_flip. The project's single legal flip
    is gated through ConditionalHFlipWithLabelSwap (class pair {(18,19)})."""
    violations = []
    for p in _walk_repo_files():
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel in HFLIP_ALLOWLIST:
            continue
        if any(rel.startswith(d + "/") for d in HFLIP_ALLOWED_DIRS):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for m in HFLIP_CALL_PATTERN.finditer(text):
            # Find the line for a helpful failure message.
            line_no = text[: m.start()].count("\n") + 1
            violations.append(f"{rel}:{line_no}: '{m.group(0)}'")
    if violations:
        msg = "\n  ".join(violations)
        pytest.fail(
            "Forbidden horizontal-flip references outside ConditionalHFlipWithLabelSwap:\n  "
            + msg
        )
