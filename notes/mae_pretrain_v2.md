# mae_pretrain_v2 — pure image-MAE, scaled up

Stage-1 SSL pretrain, separate from the original `mae_pretrain` chain. Same
family (He et al. 2022 image-MAE: 2-D random spatial mask, per-patch MSE on
norm-pix targets, AdamW + cosine, no hflip per SSv2 rule), bigger every-axis
plus one VideoMAE-v2 efficiency trick.

## Diff vs. mae_pretrain (current Stage-1)

```
ENCODER     ViT-S/16  (384/12/6, 24 M)   →   ViT-B/16   (768/12/12, ~86 M)
DECODER     192/4/6                      →   512/8/16   (paper-best, He Tab. 1a/1b)
MASK        0.75 random                  →   0.75 random  (unchanged)
DEC RECON   ALL masked positions         →   50 % subset  (VideoMAE-v2 §3.2)
EPOCHS      400                          →   800        (He Fig. 7 still climbing)
PRECISION   fp16 + GradScaler            →   bf16 + grad-clip 1.0
MEMORY      no grad-ckpt                 →   grad-ckpt every block
DROP-PATH   0                            →   linear 0 → 0.1
AUG (RRC)   scale 0.5–1.0                →   scale 0.2–1.0   (paper code default)
AUG (CJ)    ColorJitter(0.4,0.4,0.4)     →   REMOVED    (He Tab. 1e: −1.6 pp lin)

WHAT IS NOT CHANGED:
  · domain (single frames), mask schema, MSE-norm-pix loss, AdamW(0.9,0.95) +
    WD 0.05 + cosine + 40-ep warmup, sin-cos pos-embed, no hflip
```

ASCII sketch:

```
        ┌────────────────────────────┐    ┌──────────────────────────────┐
input ──►   ViT-B encoder (12×768)   │───►│  ViT decoder (8×512)          │──► MSE on
(196     │   sees 25 % visible       │    │  sees 25 % visible +          │    50 %-of-masked
patches) │                            │    │  50 % subset of masked tokens │    only
        └────────────────────────────┘    └──────────────────────────────┘
                                                 ↑ dual masking
```

## Why each change (one line each)

- **ViT-B encoder.** Largest the A5000 fits in budget; He Tab. 5 monotonic
  S < B < L.
- **512/8 decoder.** Paper-best (Tab. 1a/1b); decoder is discarded so the
  cost is borne at pretraining-time only.
- **Dual masking (`dec_keep_ratio=0.5`).** Decoder reconstructs a random
  subset of masked positions; mechanism redundancy-based, modality-agnostic;
  small ROI on image MAE (~1.1× wall-clock) but trivially revertible.
- **800 epochs.** He Fig. 7: linear probe still climbing at 800.
- **bf16 (+ grad-clip 1.0).** ViT-B in fp16 spikes; bf16 has fp32 exponent
  range; clip 1.0 is the standard safety net.
- **Grad-checkpoint.** Required to keep ViT-B + 512/8 decoder ≤ 20 GiB at
  bs 256.
- **`drop_path` 0→0.1 linear.** Standard ViT-B regularization.
- **RRC scale 0.2–1.0.** MAE-paper code default; partially compensates for
  the missing hflip we can't use (SSv2 direction-sensitive).
- **No ColorJitter.** He Tab. 1e — adding it costs −1.6 pp linear, −0.6 pp
  fine-tune on IN-1k. We had this on by mistake.

## Compute / launch

- Estimated wall-clock: ~3.5–4.5 d (current ≈ 24 h × 1.7 (encoder) × 1.5
  (decoder, dual-mask-adjusted) × 2 (schedule)). Inside the 5–7 d budget.
- Watchdog: `*/2` + `@reboot` crontab calling
  `scripts/ensure_running.sh mae_pretrain_v2`. STOP file is the only halt.

## Results

(filled in at end of run — best train loss curve, best Stage-2 probe
real-val top-1/top-5, submission filename)
