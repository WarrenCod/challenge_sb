# LeWM Adaptation Plan — Track 1 Action Classification

## Goal

Adapt LeWorldModel (LeWM) — a predictive world model for robotic control — to 33-class video
action classification under Track 1 rules (no external pretrained weights, challenge data only).

**Pipeline:**
1. **Pretrain** — self-supervised predictive pretraining on all ~58K unlabeled clips
2. **Probe** — freeze encoder, train attentive-pool + linear head on labeled train/val
3. **Submit** — run `create_submission.py` on the probe checkpoint

---

## Data

| Split | Videos | Notes |
|-------|--------|-------|
| train | 44,993 | 32 active classes (class 027 absent from disk) |
| val   | 6,746  | same layout |
| test  | 6,913  | unlabeled — used for submission |

- **4 frames per video**, 224×224 RGB JPEG, uint8
- **33 output classes** (slot 27 reserved but never trained — don't change `num_classes`)
- **Class imbalance:** 19.6× ratio. WeightedRandomSampler used in probe phase.
- **Directional classes:** `018_Pulling_…_left_to_right` / `019_…_right_to_left` are distinct.
  **Never use horizontal flip augmentation.**

---

## Architecture

### Encoder (`src/models/lewm.py → LeWM.vit + LeWM.projector`)

| Parameter | Value |
|-----------|-------|
| Architecture | ViT-Ti |
| Patch size | 14 |
| Image size | 224×224 |
| Embed dim | 192 |
| Depth | 12 layers |
| Heads | 3 |
| Output | CLS token → 1-layer MLP + BatchNorm1d → 192-dim embedding z |
| Init | **Random (from scratch)** — Track 1, no external weights |

### Temporal Predictor (`src/models/lewm.py → TemporalPredictor`)

| Parameter | Value |
|-----------|-------|
| Architecture | Causal Transformer (pre-LN) |
| Depth | 6 layers |
| Heads | 16 (head_dim = 12) |
| MLP hidden | 2048 |
| Dropout | 0.1 |
| Conditioning | **None** — action encoder removed (no action labels in dataset) |
| Positional encoding | Learned temporal PE |

### SIGReg (`src/models/lewm.py → SIGReg`)

Epps-Pulley normality test averaged over M random projections.

| Parameter | Value | Source |
|-----------|-------|--------|
| λ | **0.09** | le-wm code (paper says 0.1 — code wins) |
| Projections M | 1024 | le-wm config |
| Knots K | 17 | le-wm config |
| Axis | **Per-timestep (B-axis)** — 4 tests × 128 samples each | Confirmed from code |

### Classification Head (probe only, `src/models/vit_classifier.py`)

The paper probes the **post-projector** embedding z_t, not the raw CLS token.
The projector is loaded from the pretrain checkpoint and kept frozen+eval during probe training.

```
frame → ViT-Ti CLS token → projector (MLP+BN, frozen, eval mode)
      → AttentivePool over T=4 frames → (B, 192)
      → Linear(192, 33) → logits (B, 33)
```

`ViTClassifier(use_projector=True)` activates this path. The projector's BatchNorm
must stay in eval() during probe training so BN uses running stats, not batch stats.

---

## Training Objective

```
L = MSE(ẑ₃, z₃) + MSE(ẑ₄, z₄)  +  0.09 · SIGReg([z₁, z₂, z₃, z₄])
```

- **N = 2** (context length): predictor input = [z₁, z₂, z₃]; outputs = [ẑ₂, ẑ₃, ẑ₄].
  Positions with ≥ 2 context frames used: positions 1 and 2 → targets z₃ and z₄.
- **No stop-gradient on targets** — z₃, z₄ are live encoder outputs
- **No EMA teacher** — single encoder, collapse prevented solely by SIGReg
- SIGReg applied to `z.permute(1, 0, 2)` → shape **(T=4, B, 192)**

---

## Pretraining Hyperparameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Batch size | 128 | le-wm default |
| LR | 5e-5 | le-wm config |
| Optimizer | AdamW, β=(0.9, 0.999) | le-wm config |
| Weight decay | 1e-3 | le-wm config |
| LR schedule | LinearWarmup → CosineAnnealing | le-wm config |
| Warmup | 1,000 steps | ~3% of total |
| Epochs | 100 | le-wm default; ~45K steps total (58K clips / 128 ≈ 453 steps/epoch) |
| Gradient clip | 1.0 | le-wm config |
| Precision | bf16 | le-wm config |
| DataLoader workers | 6 | le-wm config |
| Augmentations | **None** (resize + ImageNet normalize only) | confirmed from le-wm `utils.py` (`dt.dataset_stats.ImageNet`) |

---

## Probe Hyperparameters

| Phase | Epochs | LR (head) | LR (encoder) | Notes |
|-------|--------|-----------|--------------|-------|
| Frozen probe | 30 | 1e-3 | frozen | WeightedRandomSampler |
| Finetune | 20 | 1e-4 | 1e-5 | optional, unfreeze encoder |

---

## Monitoring

Watch these during pretraining:

| Metric | Good sign | Warning |
|--------|-----------|---------|
| `pred_loss` | Steady decrease over ~10 epochs | Stuck at init → learning rate issue |
| `sigreg_loss` | Plateau around 1–5 | Exploding → increase λ; near zero → collapse risk |
| Ratio `pred / sigreg` | Stable | pred→0 while sigreg stays high → possible collapse |

Encoder checkpoint is saved whenever `pred_loss` improves. Resume is automatic from `lewm_pretrain_last.pt`.

---

## Fallbacks (if probe accuracy disappoints)

1. Try `training.finetune_epochs=20` in `probe.py` — full finetune often adds 2–5%
2. Increase λ to 0.15 if latent collapse suspected (sigreg_loss near zero)
3. Try N=3 (`model.context_len=3` in pretrain_config.yaml) — richer context, 1 prediction target
4. Add `label_smoothing=0.1` in probe training config

---

## Key Constraints (do not violate)

- Track 1 only: **no pretrained weights**, no external data of any kind
- **No horizontal flip** — classes 018/019 are left/right mirror actions
- `num_classes = 33` always (slot 27 is absent from disk but reserved in submission format)
- All long runs must be **wrapped in tmux** (SSH disconnect safety)
- Smoke test (`max_samples=64 epochs=1`) before every long run
