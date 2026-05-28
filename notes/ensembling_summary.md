# Ensembling — results summary

*2026-05-23. All numbers on the honest 6745-sample val split. TTA=1 throughout unless flagged.*

## TL;DR

| rank | set | scheme | val top-1 | Δ vs best single | CSV |
|---|---|---|---|---|---|
| 🥇 | **{3a, 4a, 4b, 3r, 3s, 3t, 3v}** (7-model) | honest 2-fold | **0.5368** | **+3.97 pp** | `ensemble_3a4a4b3r3s3t3v_tta1_2fold.csv` |
| 🥈 | {3a, 4a, 4b, 3r, 3s, 3t, 3v} (7-model) | uniform mean | 0.5337 | +3.66 pp | `..._tta1_uniform.csv` |
| 🥉 | {3a, 3c, 4a, 4b, 3r, 3v} (6-model)        | honest 2-fold | 0.5333 | +3.62 pp | `ensemble_3a3c4a4b3r3v_tta1_2fold.csv` |

Best single model: **exp4a 0.4971**. Best ensemble lifts honest val by **+3.97 pp** to **0.5368**. **Submit `submissions/ensemble_3a4a4b3r3s3t3v_tta1_2fold.csv`**.

---

## Method

- **Probs:** TTA=1 (single canonical pass). TTA=3 measured and rejected — see [[why_tta_doesnt_work]].
- **Search:** simplex-grid scan over all weight vectors with denominator `step` (e.g. step=15 on a 7-simplex = `C(21,6) = 54 264` vertices). For each vertex compute `argmax((w · p_1 + … + w · p_n)).top-1` on val.
- **Reported scores:**
  - **uniform mean** — equal weights. Lowest variance, no fitting.
  - **honest 2-fold** — tune weights on one val half, score the held-out half; both directions, averaged. **The number to trust** — no selection bias.
  - **grid-best** — argmax on the full val set. In-sample tight but selection-biased (~0.4 pp on this val size + grid density).

---

## Single-model val top-1 (TTA=1)

| model | val | arch | family |
|---|---|---|---|
| exp3a | 0.4937 | ViViT pairwise-multiclip | Jabiru ViViT |
| exp3c | 0.4766 | MAE-ViT-B Perceiver K-big 2-cross | Jabiru MAE-ViT-B |
| **exp4a** | **0.4971** | MAE-ViT-B SpaceTime + Perceiver | Jabiru MAE-ViT-B |
| exp4b | 0.4950 | exp4a + anti-overfit | Jabiru MAE-ViT-B |
| exp3r | 0.4768 | videomae-S/16 + AttentiveProbe | videomae-S/16 |
| exp3s | 0.4729 | exp3r + K=8 + multi-layer KV | videomae-S/16 |
| exp3t | 0.4752 | exp3r + mixup restored | videomae-S/16 |
| exp3v | 0.4790 | exp3r + shared-expert MoE head | videomae-S/16 |

Three architecturally distinct families: **ViViT** (exp3a), **MAE-ViT-B SpaceTime/Perceiver** (exp4*), **videomae-S/16 AttentiveProbe** (exp3r/s/t/v). exp3c is the weakest member of the MAE-ViT-B family.

---

## Full results table

| set | n | uniform | honest 2-fold | grid-best | Δ (honest) vs prior best |
|---|---|---|---|---|---|
| {3a, 4a, 4b} (TTA=3, pre-session)                      | 3 | 0.5232 | —      | —      | baseline |
| {3a, 4a, 4b}                                            | 3 | 0.5223 | 0.5239 | 0.5262 | +0.07 pp |
| {3a, 3c, 4a, 4b}                                        | 4 | 0.5195 | 0.5219 | 0.5263 | −0.20 pp (exp3c dilutes) |
| {3a, 3v, 4a}                                            | 3 | 0.5311 | 0.5288 | 0.5315 | +0.49 pp (cross-family triad) |
| {3a, 3c, 4a, 4b, 3r, 3v}                                | 6 | 0.5315 | 0.5333 | 0.5376 | +0.94 pp (videomae adds) |
| **{3a, 4a, 4b, 3r, 3s, 3t, 3v}**                        | 7 | **0.5337** | **0.5368** | **0.5404** | **+0.35 pp** |
| {3a, 4a, 4b, 3r, 3s, 3t, 3v} (TTA=3 sibling)            | 7 | 0.5328 | 0.5346 | 0.5416 | −0.22 pp vs TTA=1 (wash, see [[why_tta_doesnt_work]]) |

### Best 7-model honest 2-fold weights
```
exp3a=0.267   exp4a=0.267   exp4b=0.067
exp3r=0.033   exp3s=0.033   exp3t=0.267   exp3v=0.067
```
≈80 % concentrated on **exp3a + exp4a + exp3t** — one per architectural family.

---

## Key findings

### 1. Cross-architecture diversity is the unlock

Within the Jabiru MAE-ViT-B family, ensembling did almost nothing (the 2026-05-22 [[project_ensemble_ceiling]] probe found uniform mean of `{exp2*}` *hurt* — pairwise test-pred agreement 0.85–0.91, too redundant).

Adding members from a structurally different family broke that ceiling cleanly:

- Adding **videomae-S/16** (`3r/s/t/v`) to the 4-model Jabiru set lifts honest 2-fold from 0.5219 → 0.5333 (**+1.14 pp**).
- The smallest set that captures the gain is **3 members, one per family** — `{exp3a, exp3v, exp4a}` uniform mean = 0.5311 (within 0.06 pp of the 7-model uniform). The extra 4 members buy +0.06 pp on uniform / +0.06 pp on 2-fold.

### 2. exp3c is dead weight

In the 4-model and 6-model honest 2-folds, **exp3c gets weight 0.00 in both grid-best and (effectively) 2-fold**. Single-model val 0.4766 — too far behind the other MAE-ViT-B members to add diversity gain. Permanently dropped from the 7-model set.

### 3. exp3t carries the videomae signal in the optimal blend

Of the four videomae-S/16 members, **exp3t gets the highest weight (0.267)** in the 7-model honest 2-fold despite being the weakest single (0.4752). exp3r/3s/3v collapse to ≤0.067 weight each. Likely because exp3r/s/v are very correlated with each other (same arch, similar recipe) and the search picks the one whose errors complement 3a + 4a best.

### 4. Honest 2-fold ≠ uniform when there's a weak member

| set | uniform | 2-fold | gap |
|---|---|---|---|
| {3a, 4a, 4b}            | 0.5223 | 0.5239 | +0.16 pp (tuning helps slightly) |
| {3a, 3c, 4a, 4b}        | 0.5195 | 0.5219 | +0.24 pp (tuning rescues exp3c dilution) |
| {3a, 3v, 4a}            | 0.5311 | 0.5288 | **−0.23 pp** (tuning *hurt* on this 3-simplex) |
| 6-model w/ exp3c        | 0.5315 | 0.5333 | +0.18 pp |
| **7-model**             | **0.5337** | **0.5368** | **+0.31 pp** |

Where members are roughly balanced, uniform ≈ 2-fold. Where there's a clear stinker (exp3c) or large arch imbalance, tuning helps. Where the search has too few dimensions to land cleanly (3-simplex, balanced members) it can overfit a fold and report worse held-out.

### 5. Grid-best vs honest gap = selection bias

| set | grid-best − honest 2-fold |
|---|---|
| {3a, 4a, 4b}                  | +0.23 pp |
| {3a, 3c, 4a, 4b}              | +0.44 pp |
| {3a, 3v, 4a}                  | +0.27 pp |
| 6-model                       | +0.43 pp |
| **7-model**                   | **+0.36 pp** |

Selection bias scales with simplex dimensionality and grid density. The honest 2-fold is the unbiased estimate of what the LB will show; the grid-best is the upper bound you'd hit if you got lucky.

### 6. TTA doesn't help

Measured TTA=1 vs TTA=3 on the 7-model set — 7-model honest 2-fold drops **−0.22 pp** at TTA=3. Per-model val deltas wash around zero. The clamp-pass at offset 2/3 (`[1,2,3,3]`) is a real input perturbation for `tubelet_time=2` videomae models but acts as noise, not signal. See [[why_tta_doesnt_work]].

---

## Architecture diversity in numbers

Pairwise test-prediction agreement (uniform-mean CSVs):

|  | 3-model {3a,4a,4b} | 4-model w/ 3c | 7-model |
|---|---|---|---|
| 6-model 2fold vs 4-model 2fold (TTA=1) | — | **86.78 %** | — |
| 7-model 2fold vs 6-model 2fold (TTA=1) | — | — | **90.03 %** |

A 7-model honest 2-fold disagrees with the 4-model 2-fold on **~13 %** of test rows; with the 6-model on ~10 %. Predictions move meaningfully at each enlargement, consistent with the val gains.

---

## Decision

**Submit `submissions/ensemble_3a4a4b3r3s3t3v_tta1_2fold.csv`** — honest val 0.5368, +3.97 pp over the best single. The grid-best variant (0.5404) is the optimistic ceiling but carries ~0.36 pp selection bias.

If you want **one cheaper / simpler / more defensible** alternative for an A/B: `submissions/ensemble_3a3v4a_tta1_uniform.csv` (3-model, uniform weights, honest 0.5311). It captures ~94 % of the gain with one member from each family and zero fitting.

---

## Why this took 6 ensembles

| iter | learned |
|---|---|
| {3a, 4a, 4b} (TTA=1) | TTA=3 vs TTA=1 was a wash here; baseline 0.5239. |
| {3a, 3c, 4a, 4b}     | exp3c hurts. Drop it. |
| {3a, 3v, 4a}         | Cross-family triad jumps to 0.5311 uniform. The diversity, not the depth, is what helps. |
| {…, 3r, 3v} (6m)     | Adding 2 more videomae members → +0.94 pp on honest 2-fold. Confirms diversity story. |
| {…, 3r, 3s, 3t, 3v} (7m) | Adding 2 more videomae siblings → +0.35 pp on honest. Diminishing returns inside the family. **Likely near the ensemble ceiling for this model bench.** |
| 7-model TTA=3        | TTA doesn't help. |

---

## Audit trail

**Code:**
- `src/ensemble_search.py` — original 4-member (`{3a, 3c, 4a, 4b}`) with SLSQP refine
- `src/ensemble_submit.py` — emit CSVs from a weights JSON
- `src/ensemble_3model_tta1.py` — 3-model `{3a, 4a, 4b}`
- `src/ensemble_3model_3a3v4a.py` — 3-model `{3a, 3v, 4a}`
- `src/ensemble_6model_tta1.py` — 6-model
- `src/ensemble_7model_tta1.py` / `src/ensemble_7model_tta3.py` — 7-model TTA=1 / TTA=3
- `src/dump_probs_tta1.py` — Jabiru-side TTA=1 dumper (val + test in one model-load)
- `nandou_worktree/src/dump_probs_tta_n.py` — worktree TTA-N dumper (videomae models)

**Weight artefacts:**
- `submissions/ensemble_3a3c4a4b_weights.json`
- `submissions/ensemble_3a4a4b_tta1_weights.json`
- `submissions/ensemble_3a3v4a_tta1_weights.json`
- `submissions/ensemble_3a3c4a4b3r3v_tta1_weights.json`
- `submissions/ensemble_3a4a4b3r3s3t3v_tta1_weights.json` **← winner**
- `submissions/ensemble_3a4a4b3r3s3t3v_tta3_weights.json`

**Prob caches (TTA=1):**
- `submissions/{exp3a, exp3c, exp4a, exp4b}_*_{val,test}_tta1.probs.npy`
- `submissions/videomae_exp3{r,s,t,v}_*_{val,test}_tta1.probs.npy`
- `submissions/val_tta1.labels.npy`, `submissions/test_tta1.names.txt`

**CSVs ready to submit:** every `submissions/ensemble_*.csv` written above.

**Related:** [[project_jabiru_ensemble_works]], [[project_nandou_worktree_imported]], [[project_ensemble_ceiling]], [[why_tta_doesnt_work]].
