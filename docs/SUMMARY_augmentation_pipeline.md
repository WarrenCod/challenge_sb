# Branch SUMMARY — `feat/augmentation-pipeline`

**Goal.** A coherent clip-augmentation stack with project-aware safeguards:
direction-sensitive SSv2 labels mean we cannot use a plain horizontal flip
anywhere. This branch ships the only-flip-that-is-allowed (gated, label-swapping
HFlip on symmetric class pairs), Tier 1+2 SSv2-safe augs, mixup+cutmix selector,
per-epoch strength schedule, and a small symmetric-pair auxiliary loss term.
EMA is also corrected to never participate in checkpoint selection.

## What this branch adds

1. **`src/dataset/augmentations.py`** — three tiers of clip-aware transforms
   plus `ClipPipeline` / `LabelAwareClipPipeline` composers and a
   `build_pipeline(preset, image_size, ..., hflip_prob, hflip_pairs)` factory.
   The label-aware HFlip is the single class permitted to call `TF.hflip`
   anywhere in the codebase; the project-wide invariant is enforced by a test.
2. **`src/dataset/video_dataset_label_aware.py`** — `LabelAwareVideoFrameDataset`
   wraps the base dataset and threads the label through the label-aware
   pipeline so the flipped label can be swapped to its partner before
   reaching the loss.
3. **`src/configs/augmentation/{heavy,light,none}.yaml`** — preset configs,
   composed into `config.yaml`'s defaults list. Each preset has a per-epoch
   strength schedule (warmup → peak → cool-down) and surface `hflip_prob`
   / `hflip_pairs` knobs.
4. **`tests/test_augmentations.py`** — unit tests for per-clip parameter
   consistency (Tier 1+2) and the label-aware HFlip, plus a project-wide
   source grep that fails the build if `RandomHorizontalFlip(`, `.hflip(`,
   `HorizontalFlip(`, or `horizontal_flip(` is called outside the gated class.
5. **`src/train.py` (additive)**:
   * Composes `augmentation:` from cfg, builds the train pipeline once per
     epoch via the strength schedule.
   * Picks `LabelAwareVideoFrameDataset` when the pipeline is label-aware,
     otherwise standard `VideoFrameDataset`.
   * `select_mixed_batch(...)` toggles between mixup and cutmix per batch.
   * **EMA fix**: selection signal is the *raw* model's val acc; EMA is
     evaluated only for logging and saved to a separate
     `best_<exp>_ema.pt`. EMA is **never** used for `best_val_accuracy`.
   * `_symmetric_pair_aux_loss(logits, labels, pairs)` adds a soft consistency
     term across pretend/real and direction-pair classes; weight is **capped
     at 0.15** (project hard rule).
6. **Docs** — `docs/augmentation_pipeline.md` (full reference) + this SUMMARY.

## Constraints honoured

* **No unauthorised HFlip** — Tier 3 is the only allowed path; enforced by a
  test that fails CI if any other file calls a flip primitive.
* **External val only** — train wiring unchanged; the EMA-fix doesn't affect
  which validation set is consulted.
* **EMA never for selection** — selection signal is raw model val acc only.
* **All new aux losses capped at 0.15** — `sym_pair_aux_weight` is clamped to
  this cap in `train_one_epoch` regardless of what the user sets.
* **Preprocessing not used in this branch** — no caches added.
* **Class 27 absent** — `_symmetric_pair_aux_loss` skips pairs with no
  in-batch samples, so an absent class never explodes the loss.
* **No checkpoint breakage** — the saved payload schema is unchanged; the only
  difference is `model_state_dict` now always holds the raw model.

## How to run

```bash
pytest tests/test_augmentations.py -q   # < 5 sec

python src/train.py experiment=vjepa2_l_256_probe augmentation=heavy \
       dataset.max_samples=64 training.epochs=1 training.batch_size=4

PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  bash scripts/launch.sh vjepa2_l_256_probe '+augmentation=heavy' \
       'augmentation.hflip_prob=0.5' 'training.sym_pair_aux_weight=0.1'
```

## Files added / modified

```
src/dataset/augmentations.py                            (new)
src/dataset/video_dataset_label_aware.py                (new)
src/configs/augmentation/heavy.yaml                     (new)
src/configs/augmentation/light.yaml                     (new)
src/configs/augmentation/none.yaml                      (new)
tests/__init__.py                                       (new)
tests/test_augmentations.py                             (new)
docs/augmentation_pipeline.md                           (new)
docs/SUMMARY_augmentation_pipeline.md                   (new)
src/configs/config.yaml                                 (additive: augmentation default group)
src/train.py                                            (additive: pipeline wiring, EMA fix, mix/cut, sym aux)
```
