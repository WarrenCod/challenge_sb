# Branch SUMMARY — `feat/vjepa2-hand-aux`

**Goal.** Inject cached MediaPipe hand-keypoint features into the V-JEPA 2
classifier so direction-sensitive SSv2 classes (covering vs. uncovering,
pushing toward vs. away, left-to-right vs. right-to-left moves) get an
explicit motion-of-hand signal alongside the visual tokens.

## What this branch adds

1. **Preprocessing script** — `src/preprocessing/hand_features.py`
   * MediaPipe Hands per frame (4 frames / clip, linspace-sampled — same
     positions the dataset draws), 21 × (x, y, z) + bbox + present flag = 68
     floats per frame; 6 aggregate floats per clip; **278 total**.
   * Multiprocessing pool over videos; idempotent (skips if Parquet exists,
     `dataset.force_recompute=true` to redo); deterministic (sorted by
     `video_id`); atomic write via `.tmp` + replace.
2. **Dataset wrapper** — `src/dataset/video_dataset_with_hand.py`
   `VideoFrameDatasetWithHand` subclasses the base dataset, loads the Parquet
   once at `__init__`, returns `(video, hand, label)`. Missing entries fall
   back to a zero vector.
3. **Model** — `src/models/vjepa2_hand_aux.py`
   `VJepa2HandAuxClassifier`: V-JEPA 2 ViT-L/16 + AttnProbe → 1024-d clip
   embedding, hand-MLP 278→128→64 → 64-d hand embedding, concat → Linear
   1088→33. Declares `needs_extras = ("hand",)`.
4. **Config** — model + experiment YAMLs.
5. **Train wiring** — minimal additive edits to `src/train.py`:
   * import + `build_model` branch
   * `_unpack_batch(batch, extras_names)` helper
   * `_make_dataset(...)` swap to `VideoFrameDatasetWithHand` when the model
     declares `needs_extras = ("hand",)`
   * train/eval loops read `model.needs_extras` and forward extras as `kwargs`
   * mixup blocked when extras are present (would corrupt angles/positions)
6. **Deps** — `mediapipe>=0.10,<0.11` and `pyarrow>=14` in `pyproject.toml`.
7. **Docs** — `docs/hand_aux.md` (full reference), this SUMMARY.

## Constraints honoured

* **HFlip OFF** — the cache uses un-flipped coordinates, so any HFlip
  augmentation (including the label-swap (18,19) pair) is incompatible.
  Experiment config disables mixup and uses photometric-only `strong_clip_aug`.
* **External val only** — train wiring auto-switches to `dataset.val_dir` when
  it exists; nothing in this branch changes that.
* **No existing-checkpoint breakage** — `_unpack_batch(batch, ())` returns the
  base 2-tuple unchanged; models without `needs_extras` see no behavior change.
* **Touch as few existing files as possible** — only `src/train.py` and
  `pyproject.toml` are modified.
* **Class 27 absent** — head outputs 33 logits regardless; nothing in this
  branch iterates classes.
* **Deterministic preprocessing** — sorted by `video_id`, atomic write.

## How to run

```bash
# Caches (run once per split; train is the slow one, ~3h on a CPU)
python src/preprocessing/hand_features.py dataset.split=train
python src/preprocessing/hand_features.py dataset.split=val
python src/preprocessing/hand_features.py dataset.split=test

# Smoke
python src/train.py experiment=vjepa2_hand_aux dataset.max_samples=64 \
       training.epochs=1 training.batch_size=4

# Full
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 bash scripts/launch.sh vjepa2_hand_aux
```

## Files added / modified

```
src/preprocessing/__init__.py                     (new)
src/preprocessing/hand_features.py                (new)
src/dataset/video_dataset_with_hand.py            (new)
src/models/vjepa2_hand_aux.py                     (new)
src/configs/model/vjepa2_hand_aux.yaml            (new)
src/configs/experiment/vjepa2_hand_aux.yaml      (new)
docs/hand_aux.md                                  (new)
docs/SUMMARY_hand_aux.md                          (new)
src/train.py                                      (additive: import, build_model branch, extras path)
pyproject.toml                                    (additive: mediapipe, pyarrow)
```
