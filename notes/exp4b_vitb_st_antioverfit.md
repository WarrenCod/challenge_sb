# exp4b — exp4a arch, anti-overfit recipe (temporal jitter + schedule fit)

**What's new vs exp4a (real val 0.4971 @ ep15, then overfit).** No architecture
change — same MAE v2 ViT-B/16 + K=6 divided SpaceTime blocks + 4-layer full-token
Perceiver + pair-direction aux (w=0.3). Only the regularization/schedule recipe
changes, so any val delta is attributable:

- `dataset.random_temporal_offset: true` — exp4a left this OFF, so every epoch saw
  the **same** 4 frames per video. Turning it on jitters the sampling offset within
  the stride each epoch. SSv2-safe (never reverses order); the natural 4-frame aug.
- `epochs 60 → 30`, `warmup_epochs 8 → 4` — exp4a converged by ~ep15; the long
  cosine just kept LR high and memorized. Shorter cosine decays LR faster.
- `swa.start_epoch 40 → 18` — SWA now averages the real post-peak tail (EMA source),
  not dead memorized epochs.
- `weight_decay 0.05 → 0.10` — gentle extra reg on the deeper backbone.

Unchanged: EMA 0.9999, drop_path 0.30, dropout 0.30, label_smoothing 0.15,
grad_clip 0.5, lr 1.5e-4, llrd 0.65, num_frames 4, no mixup/cutmix, no hflip.

```
 exp4a:  60ep cosine, fixed frames, SWA@40   ->  val 0.4971@ep15, train→0.77 (memorize)
 exp4b:  30ep cosine, JITTERED frames, SWA@18, wd0.10
         └─ kills the memorization phase; SWA averages a live tail
```

Hypothesis: temporal jitter + schedule fit are the main movers; target ~0.50–0.51.
The hard confusion ceiling (pretend-vs-real, time-reversal) is a separate future
lever and is NOT addressed here.

## Run log

- **Launched 2026-05-21 ~18:57** on the A5000 (Jabiru), after interrupting exp4a at ep32/60
  (exp4a best 0.4971 preserved + submitted). Smoke-tested OK first; smoke ckpts removed.
  Fresh start (no stale resume). wandb run `exp4b_vitb_st_antioverfit`. Watchdog =
  systemd-user `exp4b-vitb-st-antioverfit.timer` (`*:0/2`), launching via venv python
  (NOT `scripts/launch.sh`, whose bare-`python` has no torch on this box).
  ~4.7 it/s ⇒ ~20 min/ep × 30 ep ≈ 10 h ETA.

<!-- results appended after the run -->

