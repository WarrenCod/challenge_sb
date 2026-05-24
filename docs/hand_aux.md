# V-JEPA 2 + Hand Features (`vjepa2_hand_aux`)

A second branch in the V-JEPA 2 family that fuses **cached MediaPipe hand
keypoints** into the clip-level representation before the classifier. Several
SSv2-style classes turn on hand position / motion direction (covering vs.
uncovering, pulling toward vs. away, moving from left to right vs. right to
left); a small auxiliary feature carrying that information should help.

## Pipeline

```
video (B, 4, C, 256, 256)  ── V-JEPA 2 ViT-L/16 ── AttnProbe ── clip_emb (B, 1024)
hand_features (B, 278) ── MLP 278→128→64, GELU+dropout ── hand_emb (B, 64)
concat(clip_emb, hand_emb) (B, 1088)  ── Linear 1088→33 ── logits
```

The clip branch is the same wiring as `vjepa2_l_256_probe`. The classifier head
is the only Linear that ever sees the fused tensor.

## Hand feature contract (278 floats per clip)

`src/preprocessing/hand_features.py` writes one Parquet row per video. The
feature vector is:

| Block       | Per item                                         | Count            |
|-------------|--------------------------------------------------|------------------|
| Frame ×4    | 21 keypoints × (x, y, z)                         | 4 × 63 = 252     |
| Frame ×4    | hand_present flag                                | 4 ×  1 =   4     |
| Frame ×4    | bbox (x, y, w, h)                                | 4 ×  4 =  16     |
| Aggregate   | trajectory_norm, motion_dir, vel0, vel1, vel2, n | 6                |
| **Total**   |                                                  | **278**          |

All coords are image-normalised (`[0, 1]`); `z` is MediaPipe's relative depth.
When no hand is detected for a frame, that 68-float block is all zeros and
`hand_present = 0`.

## How to train

```bash
# 1. Build the hand-feature caches (train ~3 h, val ~30 min, test ~30 min)
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  python src/preprocessing/hand_features.py dataset.split=train
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  python src/preprocessing/hand_features.py dataset.split=val
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  python src/preprocessing/hand_features.py dataset.split=test

# 2. Smoke test the train loop end-to-end
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 python src/train.py \
  experiment=vjepa2_hand_aux dataset.max_samples=64 training.epochs=1 training.batch_size=4

# 3. Full run via SSH-safe launcher
PYTHON=/usr/local/Anaconda3-2025.06/bin/python3 \
  bash scripts/launch.sh vjepa2_hand_aux
```

The Parquet caches default to `cache/hand_features/{train,val,test}.parquet`
under the launch directory; override via `dataset.hand_cache_dir=...`.

## Augmentation constraint

**Do not enable horizontal flip** (any variant, including the label-swap
`{(18,19)}` pair) when training this model. The hand features encode absolute
keypoint coordinates extracted on the un-flipped frames — flipping the video
without recomputing the cache scrambles them. The experiment YAML keeps
`strong_clip_aug=true` (photometric only) and `mixup_alpha=0` (mixup would
average meaningless quantities like angles).

## Code map

| File                                                    | Purpose                                                            |
|---------------------------------------------------------|--------------------------------------------------------------------|
| `src/preprocessing/hand_features.py`                    | One-shot CPU extraction, MediaPipe Hands, Parquet output           |
| `src/dataset/video_dataset_with_hand.py`                | Wraps `VideoFrameDataset`, joins the cache by `video_id`           |
| `src/models/vjepa2_hand_aux.py`                         | `VJepa2HandAuxClassifier`, exposes `needs_extras = ("hand",)`      |
| `src/configs/model/vjepa2_hand_aux.yaml`                | Model hyperparams                                                  |
| `src/configs/experiment/vjepa2_hand_aux.yaml`           | Optimizer + cache paths                                            |
| `src/train.py` (additive)                               | Build dispatch + `_unpack_batch` extras path                       |

## Extras pattern (for future variants)

Models can opt into extra non-video inputs by setting the class attribute
`needs_extras = ("name1", "name2", ...)`. The training loop reads that, asks
the dataset for a 2+N-tuple in matching order, and forwards as `**kwargs` to
`model.forward(video, name1=..., name2=...)`. Add a new dataset wrapper that
yields the expected tuple and a corresponding branch in `_make_dataset`.
