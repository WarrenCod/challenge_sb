# Why TTA doesn't work on this dataset

*2026-05-23. 7-model ensemble {3a, 4a, 4b, 3r, 3s, 3t, 3v} measured side-by-side at TTA=1 and TTA=3 on the honest 6745-sample val set.*

## TL;DR

**TTA=1 honest 2-fold = 0.5368 ; TTA=3 honest 2-fold = 0.5346 → −0.22 pp.** Uniform mean is essentially a wash (0.5337 vs 0.5328). Use **TTA=1** — it's strictly cheaper and on the honest signal at least as good.

The reason isn't what it first looked like ("indices collapse, so TTA is a no-op"). The indices *do* collapse, but for the videomae line the one non-collapsing pass turns into a meaningful input perturbation — which still doesn't help on average.

---

## Setup

Every train/val/test video folder holds **exactly 4 JPG frames on disk**; the models read **`num_frames=4`** clips. So the frame-index selection
```
_pick_frame_indices(num_available=4, num_frames=4)  ->  [0, 1, 2, 3]
```
has zero degrees of freedom — there are no spare frames to slide a window across.

Temporal TTA in this codebase picks `N` offsets `{k/N | k=0..N-1}` along the linspace and averages softmax probs across passes. For `N=3` and 4-of-4 frames:

| offset | linspace + shift | rounded indices | comment |
|---|---|---|---|
| 0     | [0.000, 1.000, 2.000, 3.000] | **[0, 1, 2, 3]** | canonical |
| 1/3   | [0.333, 1.333, 2.333, 3.333] | **[0, 1, 2, 3]** | bit-identical to canonical |
| 2/3   | [0.667, 1.667, 2.667, 3.667] | **[1, 2, 3, 3]** | clamp artifact — frame 3 duplicated |

So **`TTA=3 prob = (2 × prob_canonical + 1 × prob_clamp) / 3`**.

If `prob_clamp ≈ prob_canonical` (which would be true if the model treated the clip as a bag of frames), then TTA=3 = TTA=1 to within numerical noise and the whole exercise is a no-op. That's what I expected.

---

## What actually happens

Per-model L1 distance and argmax-flip rate between TTA=1 and TTA=3 val probs:

| model | arch | L1 / row | argmax agreement |
|---|---|---|---|
| exp3a | ViViT pairwise-multiclip | 0.084 | 94.83 % |
| exp4a | MAE-ViT-B + SpaceTime + Perceiver | 0.094 | 94.25 % |
| exp4b | exp4a + anti-overfit | 0.082 | 95.23 % |
| **exp3r** | videomae-S/16 + AttentiveProbe | **0.268** | **87.49 %** |
| **exp3s** | videomae-S/16 K=8 + multi-layer KV | **0.297** | **87.56 %** |
| **exp3t** | videomae-S/16 + mixup restored | **0.275** | **86.94 %** |
| **exp3v** | videomae-S/16 + MoE head | **0.264** | **87.62 %** |

Two regimes:

1. **Jabiru ViTs (3a, 4a, 4b)** — frame-level attention. The single clamp pass (`[1,2,3,3]`) flips argmax on ~5 % of val rows. Small perturbation, consistent with "almost a no-op".
2. **videomae-S/16 family (3r, 3s, 3t, 3v)** — these use **`tubelet_time=2`**, i.e. they pair adjacent frames *before* the encoder runs. Under the clamp pass `[1, 2, 3, 3]` the second tubelet becomes a **self-pair `(3,3)`** — a degenerate input the encoder never saw during training. That perturbation propagates through every block: L1/row jumps **3×** to ~0.27 and ~13 % of argmax decisions flip.

So the index-level argument ("TTA is degenerate because indices collapse") is true, but it misses that the *one* non-collapsing pass is a structural shock for tubelet encoders, not noise around the canonical pass.

---

## Why it still doesn't help

Even though TTA=3 does perturb the videomae outputs, the perturbation is **closer to noise than to signal**. The clamp pass is not "another reasonable view of the same clip" (which is what TTA assumes) — it's a degenerate input the model was never trained on. Averaging the canonical prediction with a degenerate one shouldn't be expected to calibrate or denoise; it just pulls the probs toward an out-of-distribution sample.

Single-model val top-1 (TTA=1 → TTA=3):

| model | TTA=1 | TTA=3 | Δ |
|---|---|---|---|
| exp3a | 0.4937 | 0.4928 | −0.09 pp |
| exp4a | 0.4971 | 0.4964 | −0.07 pp |
| exp4b | 0.4950 | 0.4959 | +0.09 pp |
| exp3r | 0.4768 | 0.4798 | +0.30 pp |
| exp3s | 0.4729 | 0.4715 | −0.14 pp |
| exp3t | 0.4752 | 0.4683 | **−0.69 pp** |
| exp3v | 0.4790 | 0.4784 | −0.06 pp |

Per-model deltas wash out around zero: median ≈ −0.07 pp, range ≈ ±0.7 pp. The clamp pass is roughly as likely to flip a correct prediction to wrong as the reverse. Net is a small drag on most models.

7-model ensemble results:

| scheme | TTA=1 | TTA=3 | Δ |
|---|---|---|---|
| uniform mean | 0.5337 | 0.5328 | −0.09 pp |
| **honest 2-fold** | **0.5368** | 0.5346 | **−0.22 pp** |
| full-val grid-best (in-sample, selection-biased) | 0.5404 | 0.5416 | +0.12 pp |

The honest signal — the one with no selection bias — says TTA=3 costs 0.22 pp on the 7-model 2-fold blend. The in-sample grid-best inverts, but the gap is well within the ~0.4 pp selection bias of a 54 264-vertex search over a 6745-sample val set.

---

## When TTA *would* work

The standard TTA recipe needs at least one of:

1. **`num_available > num_frames`** — actual spare frames to slide a temporal window across, so the offsets give genuinely different sub-clips.
2. **Spatial TTA** (5-crop / 10-crop) — picks different spatial windows out of a larger resize, totally independent of how many frames the video has.
3. **Augmentation TTA** — multiple passes with different (deterministic) crop / flip / color jitter realisations. Note that horizontal flip is [[project_ssv2_no_hflip|off-limits on SSv2]] because the action labels are direction-sensitive.

None of these apply with the current 4-frame loader. A spatial 5-crop variant exists in `src/create_submission.py` (`submission.spatial_crops=5`) and is the only TTA on this codebase that isn't structurally degenerate; it's not measured here.

---

## Implications

- **Default to TTA=1** for prob dumps, ensembling, and submissions.
- The 7-model TTA=1 honest 2-fold (**0.5368**) remains the new high. CSV: `submissions/ensemble_3a4a4b3r3s3t3v_tta1_2fold.csv`.
- Don't run TTA=3 on the videomae family expecting calibration — you're injecting a structural input shock, not averaging coherent views.
- If you want real TTA gains here, the only un-tested lever is **spatial 5-crop** (resize 256 → five 224 windows). Cheap to measure end-to-end; might or might not help depending on whether the models are crop-invariant.

## Audit trail

- `src/ensemble_7model_tta1.py`, `src/ensemble_7model_tta3.py` — the two searches
- `submissions/ensemble_3a4a4b3r3s3t3v_tta{1,3}_weights.json` — full weight vectors
- `submissions/ensemble_3a4a4b3r3s3t3v_tta{1,3}_{uniform,2fold,gridbest}.csv` — six CSVs ready to submit
- `nandou_worktree/src/dump_probs_tta_n.py` — the TTA-N dumper (worktree dataset was patched to accept `frame_offset_frac`; back-port of the Jabiru version)
- Memory: [[project_tta_degenerate_4of4]] updated 2026-05-23 with the tubelet-pairing finding (old framing was index-level only)
