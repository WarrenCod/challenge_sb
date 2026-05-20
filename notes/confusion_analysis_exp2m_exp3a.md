# Confusion-matrix analysis — exp2m vs exp3a (Track 1, val)

Date: 2026-05-20. Generated alongside live `mae_pretrain_v2` pretraining (not interrupted).

## Setup
- Script: `src/confusion_matrix.py` (reuses `evaluate.py` loader + single-forward val pass).
- Data: full `processed_data/val`, 6745 samples. **No TTA, no spatial crops, single forward.**
- Checkpoints:
  - exp2m → `checkpoints/exp2m_st_perceiver.pt`
  - exp3a → `checkpoints/exp3a_vivit_pairwise_multiclip.pt`
- Raw matrices written to repo root: `confusion_exp2m_val.csv`, `confusion_exp3a_val.csv` (rows = true, cols = pred; class 27 absent → all-zero).

> Note: "exp3m" was a typo — no such run exists. exp2m_st_perceiver was used.

## Headline numbers
| run | top-1 (val) |
|---|---|
| exp2m | 0.4689 |
| exp3a | **0.4937** (+2.5 pp) |

exp3a's gain is a **broad, uniform lift on already-easy classes**; it barely moved the hard clusters. So overall accuracy is now **capped by a few systematic clusters**, not general capacity.

## Class index → name (33 classes, 27 missing)
```
0  Closing                 11 Picking_up              23 Putting_next_to
1  Covering_with           12 Pouring_into            24 Putting_onto
2  Dropping_into           13 Pouring_out_of          25 Showing_to_camera
3  Folding                 14 Pretending_to_pick_up   26 Spilling_next_to
4  Hitting_with            15 Pretending_to_pour_out  28 Taking_out_of
5  Holding                 16 Pretending_to_put_into  29 Throwing
6  Moving_away_from        17 Pretending_to_throw     30 Turning_upside_down
7  Moving_closer_to        18 Pulling_L_to_R          31 Uncovering
8  Moving_down             19 Pulling_R_to_L          32 Unfolding
9  Moving_up               20 Putting_behind
10 Opening                 21 Putting_in_front_of
                           22 Putting_into
```

## Three systematic failure modes

### 1. "Pretend" vs "real" — the dominant failure
| confusion (true→pred, count exp3a) | meaning |
|---|---|
| 9→14 (52), 11→14 (40), 14→11 (27), 11→9 (25), 9→11 (24) | Moving-up / Picking-up / **Pretending**-to-pick-up |
| 16→22 (39), 22→16 (24) | **Pretending**-to-put-into / Putting-into |
| 29→17 (28) | Throwing / **Pretending**-to-throw |

Lowest-recall classes in BOTH models are the "Pretending-to-X" ones: 16 (0.09), 11 (0.11), 17 (0.26), + 14. A pretend action is visually identical to the real one — only signal is whether the object actually leaves the hand / enters the container. Model classifies on appearance + coarse motion → invisible at that level.

### 2. Time-reversal pairs — order-blindness
- 3→32 (44): Folding / **Unfolding**
- 0→10 (36): Closing / **Opening**

Same clip played backwards. Confusing them = model isn't fully using frame *order*.

### 3. Spatial-relation family — second-object reasoning
- Class 20 (Putting-**behind**, recall 0.32) bleeds into rest of Putting-X-relative-to-Y family (21/23/24). "Behind" hardest (occlusion). Model localizes moved object but not its *relation* to the reference object.

## Persistent low-recall classes (both models, structural)
16 (0.09), 11 (0.11), 17 (0.26), 4 Hitting (0.29), 25 Showing (0.30), 20 Putting-behind (0.32), 26 Spilling (0.07, n=60 rare).
≈ **22% of all val errors come from ~7 classes under 40% recall**, almost all pretend/relation.

## What it means for the model
- Architecture work paying off on the **wrong axis**: exp3a +2.5pp lifted easy classes, barely touched hard clusters (16: 0.07→0.09, 11: 0.10→0.11).
- Real ceiling is a **temporal-reasoning problem, not a representation problem**. MAE Stage-1 appearance features are good; pretend/real + fold/unfold are *outcome* and *ordering* discriminations appearance can't solve. More ST blocks / bigger Perceiver head won't fix it (didn't).
- **4-frame cap bites hardest here** (hard limit, do not raise). The pick-up vs pretend-pick-up instant often falls between sampled frames.
- exp3a's pairwise-direction aux head = right instinct (targets mode #2), underpowered; does nothing for mode #1.

## Levers that target these clusters (NOT yet launched — propose before editing)
- **Late-frame emphasis / motion features**: pretend-vs-real signal lives in whether trajectory *completes* → late-frame attention or frame-difference/motion tokens instead of uniform temporal pooling.
- **Strengthen order signal**: make direction aux head explicitly discriminate fold↔unfold / open↔close (or a frame-shuffle pretext). Safe under no-hflip rule (flipping corrupts these labels).
- **Diagnose before launching**: labeled diff heatmap (exp3a − exp2m) to confirm a change moves *target* clusters, not easy classes.

## Constraints to respect (from project memory)
- `num_frames=4` hard cap — never raise.
- No hflip/vflip (SSv2 direction-sensitive).
- No mixup/cutmix.
- Track 1 only: from-scratch / SSL-on-challenge-data; no ImageNet/external weights.

## Next-step options (open)
- (a) render labeled diff heatmap to confirm cluster targeting
- (b) concrete experiment proposal around late-frame/motion lever
