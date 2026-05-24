# Branch SUMMARY — `feat/vjepa2-vmae-future`

**Goal.** Use VideoMAE-large (frozen, pre-trained on K400) to encode the
*future* portion of each clip — the frames V-JEPA 2 doesn't see — once, offline.
Cache a small bag of pooled tokens per clip and feed them into V-JEPA's
attentive probe as additional cross-attention keys.

## What this branch adds

1. **Preprocessing script** — `src/preprocessing/vmae_future_cache.py`
   * Loads VideoMAE encoder (default `MCG-NJU/videomae-large`, 16 frames, 224²).
   * For each clip: linspace-sample 16 frames, ImageNet-normalised, encode,
     reshape to `(T, S, S, d)`, adaptive avg pool to `(T, P, P, d)`, keep last
     `n_future_temporal` temporal slices = `n_tokens` token bag.
   * Default `n_tokens = 96`, `token_dim = 1024`.
   * Idempotent (skips if Parquet exists), deterministic (sorted by `video_id`),
     atomic write via `.tmp` + replace. Cache metadata embeds `n_tokens`,
     `token_dim`, `hf_id`, `num_frames`, `image_size`, `spatial_pool`,
     `n_future_temporal` for the loader to validate against.
2. **Dataset wrapper** — `src/dataset/video_dataset_with_vmae_cache.py`
   `VideoFrameDatasetWithVmaeCache` subclasses the base dataset, reads schema
   metadata to recover the token shape, returns `(video, vmae_future, label)`.
   Missing entries fall back to a zero `(n_tokens, token_dim)` matrix.
3. **Model** — `src/models/vjepa2_vmae_future.py`
   `VJepa2VmaeFutureClassifier`: V-JEPA 2 ViT-L/16 → 512 visible tokens, the
   cached bag is lifted to `d=1024` via an MLP adapter (LN + 2× Linear + GELU
   + LN), concatenated to the visible tokens, AttnProbe (16 queries × 2 blocks)
   pools to `(B, d)`, Linear head → 33 classes. Declares
   `needs_extras = ("vmae_future",)`.
4. **Configs** — model + experiment YAMLs.
5. **Train wiring** — additive `_unpack_batch` / `_make_dataset` machinery to
   forward extras as kwargs (same shape as the hand-aux branch, but keyed on
   `"vmae_future"`).
6. **Deps** — adds `pyarrow>=14` to `pyproject.toml` (mediapipe isn't needed
   here, separate from the hand-aux branch).
7. **Docs** — `docs/vmae_future.md` (full reference) + this SUMMARY.

## Constraints honoured

* **HFlip OFF** — cached tokens depend on the raw frame orientation.
* **External val only** — train wiring auto-switches to `dataset.val_dir`.
* **No checkpoint breakage** — extras default to `()`; old datasets and
  forward signatures behave unchanged.
* **Touch as few existing files as possible** — only `src/train.py` and
  `pyproject.toml`.
* **Class 27 absent** — head outputs 33 logits; nothing in this branch
  iterates classes.
* **Deterministic preprocessing** — sorted by `video_id`, atomic write.
* **Detach contract** — `vmae_future.detach()` inside the model `forward`
  defensively prevents any future swap to a live extractor from bleeding
  gradients back into VideoMAE.

## How to run

```bash
# Caches
python src/preprocessing/vmae_future_cache.py dataset.split=train
python src/preprocessing/vmae_future_cache.py dataset.split=val
python src/preprocessing/vmae_future_cache.py dataset.split=test

# Smoke
python src/train.py experiment=vjepa2_vmae_future dataset.max_samples=64 \
       training.epochs=1 training.batch_size=4

# Full
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 bash scripts/launch.sh vjepa2_vmae_future
```

## Files added / modified

```
src/preprocessing/__init__.py                          (new)
src/preprocessing/vmae_future_cache.py                 (new)
src/dataset/video_dataset_with_vmae_cache.py           (new)
src/models/vjepa2_vmae_future.py                       (new)
src/configs/model/vjepa2_vmae_future.yaml              (new)
src/configs/experiment/vjepa2_vmae_future.yaml         (new)
docs/vmae_future.md                                    (new)
docs/SUMMARY_vmae_future.md                            (new)
src/train.py                                           (additive: import, build_model, extras path)
pyproject.toml                                         (additive: pyarrow)
```
