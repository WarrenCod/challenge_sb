# V-JEPA 2 + VideoMAE Future Tokens (`vjepa2_vmae_future`)

V-JEPA 2 only sees 4 frames per clip — the rest of the clip, often 8-32+
frames, is the *future* relative to the model's window. This branch extracts
that future signal once with a frozen VideoMAE encoder, caches a small token
bag per clip, and fuses it into the V-JEPA attentive-probe context at training
time. No live VideoMAE forward during training — so GPU cost is unchanged.

## Pipeline

```
video (B, 4, C, 256, 256) ── V-JEPA 2 ViT-L/16 ── visible (B, 512, 1024)
vmae_future cache (B, 96, 1024) ── Adapter MLP ── future  (B, 96, 1024)
concat -> (B, 608, 1024) ── AttnProbe (16 q × 2 blocks) ── pooled (B, 1024)
── Linear 1024 → 33 ── logits
```

## Cache schema

The Parquet emitted by `src/preprocessing/vmae_future_cache.py` has one row
per clip, plus schema metadata:

| Column     | Type                              |
|------------|-----------------------------------|
| video_id   | utf8                              |
| tokens     | list<float32>[n_tokens*token_dim] |

| Metadata key       | Value (default) |
|--------------------|-----------------|
| n_tokens           | 96              |
| token_dim          | 1024            |
| hf_id              | MCG-NJU/videomae-large |
| num_frames         | 16              |
| image_size         | 224             |
| spatial_pool       | 4               |
| n_future_temporal  | 6               |

The dataset wrapper reads `n_tokens` and `token_dim` from the metadata and
reshapes the flat list back to `(n_tokens, token_dim)` per clip.

## Building the cache

```bash
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  python src/preprocessing/vmae_future_cache.py dataset.split=val
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  python src/preprocessing/vmae_future_cache.py dataset.split=test
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  python src/preprocessing/vmae_future_cache.py dataset.split=train
```

Tunable knobs (all live under `vmae_cache:` in the experiment YAML and can be
overridden on the CLI):

| Option                          | Default                       |
|---------------------------------|-------------------------------|
| `vmae_cache.hf_id`              | `MCG-NJU/videomae-large`      |
| `vmae_cache.num_frames`         | 16                            |
| `vmae_cache.image_size`         | 224                           |
| `vmae_cache.spatial_pool`       | 4 (adaptive avg pool to NxN)  |
| `vmae_cache.n_future_temporal`  | 6 (last K temporal slices)    |
| `vmae_cache.batch_size`         | 4                             |
| `vmae_cache.num_workers`        | 4                             |

n_tokens = `n_future_temporal * spatial_pool * spatial_pool` and **must match**
`model.vmae_n_tokens` at train time (the model checks `vmae_future.shape[1]`
implicitly via the AttnProbe).

## Training

```bash
# Smoke
python src/train.py experiment=vjepa2_vmae_future \
  dataset.max_samples=64 training.epochs=1 training.batch_size=4

# Full
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 bash scripts/launch.sh vjepa2_vmae_future
```

## Constraints honoured

* HFlip OFF (V-JEPA stack convention; cached VideoMAE tokens are not invariant
  to a video-side flip unless the cache is also recomputed on flipped frames).
* External val signal preserved.
* Existing checkpoints unaffected (default `needs_extras=()` for all other
  models preserves the old 2-tuple dataset contract).
* Aux losses unchanged (no new aux term in this branch).

## Code map

| File                                                       | Purpose                                                            |
|------------------------------------------------------------|--------------------------------------------------------------------|
| `src/preprocessing/vmae_future_cache.py`                   | Frozen VideoMAE forward + spatial pool + Parquet output            |
| `src/dataset/video_dataset_with_vmae_cache.py`             | Wraps `VideoFrameDataset`, joins cache by `video_id`               |
| `src/models/vjepa2_vmae_future.py`                         | `VJepa2VmaeFutureClassifier`, `needs_extras = ("vmae_future",)`    |
| `src/configs/{model,experiment}/vjepa2_vmae_future.yaml`   | Model + experiment configs                                          |
| `src/train.py`                                             | Additive: build_model branch, `_unpack_batch`, `_make_dataset`     |
