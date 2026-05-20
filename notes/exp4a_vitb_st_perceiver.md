# exp4a — ViT-B/16 (MAE v2) + K=6 ST + full-token Perceiver, no distillation

**What's new vs exp3a (0.4938 real val).** Same Stage-2 architecture family, ported onto the
new MAE **v2 ViT-B/16** Stage-1 (768/12/12, 800 ep, norm-pix, `[0.5,0.5,0.5]` inputs) instead
of the old MAE v1 ViT-S/16. The bigger backbone is the intended source of new headroom
(+1–2 pp). Distillation is **removed** (no teacher of any kind) and replaced by **SWA** from
ep 40 over the EMA weights — SWA is not distillation. Also dropped: **multi-clip consistency**
(measured wash) and **mixup/cutmix** (bad SSv2 label semantics). Kept the levers that paid or
target the real ceiling: K=6 divided SpaceTimeBlocks, 4-layer Perceiver with
`sinusoidal_fixed_with_scale` temporal pos, and the **pair-direction aux** (w=0.3). LLRD 0.70→0.65
for the deeper backbone; otherwise the exp3a regularization recipe (drop_path 0→0.30, dropout
0.30, LS 0.15, EMA 0.9999, grad_clip 0.5). num_frames=4 (hard cap).

```
 (B,4,3,224,224)
        │  per-frame patch-embed + sincos pos + CLS         [MAE v2 ViT-B/16]
        ▼
 ┌─────────────────────────────────────────────┐
 │ ViT-B blocks 0..5   (spatial only)           │
 │ ViT-B blocks 6..11  = SpaceTimeBlock (K=6):  │
 │    temporal-attn over T  →  spatial attn+MLP │  zero-init temporal out-proj
 └─────────────────────────────────────────────┘
        │  return_all_tokens → (B, 4, 197, 768)
        ▼
   Perceiver head: 16 queries ⨯ [cross-attn → 4× self-attn], temporal pos = sinusoidal+scale
        │  mean over queries → (B, 768)
        ▼
   Linear → 33 classes          ── aux: pair-direction over 6 ordered frame pairs (w=0.3)
   EMA 0.9999 ; SWA(EMA) from ep 40
```

Decisions: proven port, K=6, normalization verified to match Stage-1 (`[0.5,0.5,0.5]` —
`model.spatial.pretrained` left unset so `train.py` resolves `use_imagenet_norm=False`).

<!-- results appended after the run -->
