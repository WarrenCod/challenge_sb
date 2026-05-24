# Augmentation pipeline

A unified, project-aware clip-augmentation stack with three tiers and a
single-source-of-truth for the *only* horizontal flip allowed in this repo.

## Tiers

| Tier  | Components                                            | Project status                                              |
|-------|-------------------------------------------------------|-------------------------------------------------------------|
| 1     | ConsistentResize, ConsistentResizedCrop, ColorJitter  | Safe; always on with `heavy` and `light` presets            |
| 2     | ConsistentRandAugment, ConsistentRandomErasing        | Regularising; on with `heavy` (off with `light`)            |
| 3     | ConditionalHFlipWithLabelSwap                         | Label-aware; opt-in (`augmentation.hflip_prob > 0`)         |

All Tier 1+2 transforms apply **identical parameters across the frames of a
clip** so motion stays coherent. Tier 3 (the HFlip) flips only clips whose
label belongs to a configured symmetric pair, and the label is swapped to its
partner. **No other use of horizontal flip is permitted** — enforced by
`tests/test_augmentations.py::test_no_unauthorised_horizontal_flip_anywhere`.

## Presets

* `augmentation=heavy` — Tier 1 + Tier 2 (RandomResizedCrop wider range, full
  RandAugment, RandomErasing). Use for from-scratch and small-pretrained runs.
* `augmentation=light` — Tier 1 only, mild ranges. Use for V-JEPA / large
  pretrained backbones where strong augmentation can damage features.
* `augmentation=none` — ToTensor + Normalize only. Use for ablations and val.

Each preset has a per-epoch **strength schedule** (linear warmup → peak →
cool-down). Strength scales Tier-1/2 magnitudes linearly; Tier-3 is gated by
`hflip_prob` only.

## Configuring Tier 3 (HFlip + label swap)

```yaml
augmentation:
  hflip_prob: 0.5        # >0 enables the gated flip
  hflip_pairs:           # only flips clips with these labels; swaps to partner
    - [18, 19]           # "putting next to" <-> "putting behind"
```

When `hflip_prob > 0`, the training dataset switches to
`LabelAwareVideoFrameDataset` (which threads the label through the pipeline);
otherwise we use the standard `VideoFrameDataset`.

## Mixup vs. CutMix

`training.mixup_alpha` and `training.cutmix_alpha` can be set independently.
At batch time, the trainer picks cutmix with `training.p_cutmix` (default 0.5)
when both are enabled; otherwise it uses whichever is non-zero.

## Symmetric-pair auxiliary loss

Optional `training.sym_pair_aux_weight` (capped at **0.15** — project hard rule)
adds a term that drives `|log p(a|x) - log p(b|x)|` toward zero on clips whose
label is in a configured pair (`augmentation.hflip_pairs`). Use this together
with `hflip_prob > 0` for consistent flip-and-swap behaviour.

## EMA contract

EMA shadow weights are tracked every step. **EMA is never used for checkpoint
selection** — every val acc reported as the selection signal comes from the raw
model. The trainer evaluates the EMA weights separately for diagnostics and
persists them to `best_<exp>_ema.pt`, keyed to the same epoch the raw model
was selected on. Inference / TTA code can choose which checkpoint to load.

## Stochastic depth

Most ViT-based models in this repo already accept a `drop_path` hyperparameter
that is wired to the encoder. To increase it, override at the model layer:
`model.drop_path=0.3`. We don't add a separate flag at the trainer level — it's
backbone-specific.

## Running

```bash
# Smoke
python src/train.py experiment=vjepa2_l_256_probe augmentation=heavy \
       dataset.max_samples=64 training.epochs=1 training.batch_size=4

# Enable Tier-3 HFlip + symmetric-pair aux
python src/train.py experiment=vjepa2_l_256_probe augmentation=heavy \
       augmentation.hflip_prob=0.5 \
       training.sym_pair_aux_weight=0.1

# Tests
pytest tests/test_augmentations.py -q
```

## Code map

| File                                            | Purpose                                                                |
|-------------------------------------------------|------------------------------------------------------------------------|
| `src/dataset/augmentations.py`                  | All clip-aug transforms, `build_pipeline`, mixup/cutmix selector       |
| `src/dataset/video_dataset_label_aware.py`      | Wrapper that threads label through `LabelAwareClipPipeline`            |
| `src/configs/augmentation/{heavy,light,none}.yaml` | Hydra preset configs                                                |
| `src/train.py` (additive)                       | Schedule, EMA fix (separate ema.pt, never for selection), sym-pair aux |
| `tests/test_augmentations.py`                   | Per-clip consistency tests + project-wide HFlip enforcement            |
