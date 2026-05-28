# exp4c — exp4a arch + cross-backbone ensemble KD

**What's new vs exp4a/4b.** Architecture is exp4a verbatim (MAE v2 ViT-B/16 + K=6
divided SpaceTimeBlocks + 4-layer full-token Perceiver + pair-direction aux,
w=0.3). The single new lever is **online ensemble distillation** from two
cross-backbone teachers — `exp4a.pt` (ViT-B / MAE v2, real-val 0.4971) and
`exp3a.pt` (ViT-S / MAE v1, real-val 0.4938). Recipe is a hybrid of exp4a/4b
(see below). One knob change vs exp4a → delta is attributable.

```
 exp4a:  student CE only,  no teacher     →  val 0.4971 @ep15, then plateau
 exp4b:  student CE only,  recipe-only Δ  →  val 0.4950 @ep16, plateau (recipe is not the issue)
 exp4c:  student CE + 0.5·KL( softmax_mean[ exp4a, exp3a ], T=4 )
         ├─ exp4a:   ViT-B/16  MAE v2  (768/12)  K=6 ST  Perceiver        ← strong + same family
         └─ exp3a:   ViT-S/16  MAE v1  (384/6)   K=6 ST  Perceiver        ← weaker + different pretrain
         ↳ together they span both backbones we have on Jabiru; that
           cross-backbone signal is exactly what raised the 6-model
           ensemble from 0.4971 (best single) to 0.5333.
```

**Why these two teachers (not exp4b, not exp3c).**
- exp4b shares exp4a's encoder weights up to the head (same MAE v2 ViT-B
  Stage-1, same K=6, same Perceiver depth). Its predictions are
  near-duplicates of exp4a's — adding it as a teacher dilutes the soft
  target without adding information. (Memory: Jabiru same-arch errors are
  correlated 0.85–0.91.)
- exp3c is also ViT-S MAE v1 (K-big 2-cross recipe). Adding it on top of
  exp3a is the same correlated-source argument. exp3a alone is the cleanest
  ViT-S / MAE-v1 representative of that backbone slot.
- exp3r / exp3v are videomae-S/16. They DO add the most diversity, but
  their checkpoints embed a different `build_model` branch (videomae) that
  only exists in the nandou worktree's src/. Loading them as teachers on
  Jabiru would crash `load_teacher`. Out of scope for this run; they're
  already used in the 6-model ensemble for submissions.

**Recipe (hybrid; one knob change at a time).**
| Knob                       | exp4a   | exp4b   | exp4c   | Reasoning |
|----------------------------|---------|---------|---------|-----------|
| epochs / warmup            | 60 / 8  | 30 / 4  | 30 / 4  | exp4b's: both peaked ep~16 |
| weight_decay               | 0.05    | 0.10    | 0.05    | exp4a's: 0.10 didn't help, may over-reg |
| label_smoothing            | 0.15    | 0.15    | 0.10    | KD soft target replaces some smoothing |
| random_temporal_offset     | off     | on      | on      | exp4b confirmed harmless free reg |
| SWA start                  | 40      | 18      | 18      | exp4b: averages real post-peak tail |
| distill.alpha / T          | —       | —       | 0.5 / 4.0 | standard born-again split |
| batch_size                 | 8       | 8       | 8       | smoke peaks 7.3 / 24 GiB at bs=8 (incl. 2 teachers) |
| EMA, drop_path, dropout, grad_clip, pair-direction, llrd 0.65 | unchanged from exp4a |

**VRAM (A5000 24 GiB).** Smoke at bs=8 with both teachers loaded peaks at
7.3 GiB — student + 2 frozen ViT teachers (AMP, no grad) fit very comfortably.
No batch-size reduction needed.

**Throughput.** Three forwards per step (student + 2 teachers). exp4a/4b were
~4.7 it/s at batch=8 (single forward). exp4c smoke at bs=8 hit ~3.0 it/s
including teachers — extrapolates to ~31 min/ep × 30 ep ≈ **15 h ETA**
on the A5000.

**Target.** Beat 0.4971 by **≥ +0.7 pp** (i.e. val ≥ 0.504). Anything below
that is born-again giving the usual ~+0.5 pp wash; the cross-backbone
teacher should compress more than that. A clean break would land in the
0.51–0.52 band.

## Run log

<!-- launched 2026-05-25; results appended after the run -->
