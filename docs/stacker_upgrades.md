# Stacker upgrades

Adds three capabilities to `src/stacking/` on top of the original 3-step
pipeline (cache_predictions → fit_stacker → predict_stacker):

1. **Interaction features**: pair products of softmax outputs let the LR
   meta-classifier model "when model A and B both predict class c, trust it."
2. **Auto-selection**: `feature_mode=auto` sweeps all 4 multinomial modes;
   `C=auto` sweeps {0.1, 0.3, 1.0, 3.0, 10.0}. Both can be combined.
3. **Greedy forward selection** (`forward_select.py`): grows the stack one
   model at a time, picking the addition with the largest CV gain. Stops
   when no remaining model improves CV by `stacking.min_gain` (0.001).

## When to use which

| Symptom | Lever |
|---|---|
| Stacker CV below simple-avg baseline | `feature_mode=auto C=auto class_weight=balanced` |
| Have N>4 candidate caches, unsure which to keep | `forward_select.py` |
| Suspect one model overfits its val proxy | LOO ablation (`loo_ablation.py`) or forward_select with that model included |
| Want fastest path to a submission | Keep `feature_mode=concat_probs C=1.0` |

## Feature modes — formal

Let `prob_stack: (N, M, C)` be softmax for N clips, M models, C classes.

- `concat_probs`: `(N, M*C)` raw
- `concat_logits`: `(N, M*C)` of `log(probs + 1e-9)`
- `interaction`: `concat_probs` plus pair products of softmax, dim `M*C + C(M,2)*C`
- `concat_logits_interaction`: `concat_logits` plus pair products of softmax
- `per_class`: one binary one-vs-rest LR per class; features for class c are the M models' probabilities for class c (shape `(N, M)` per class)

Pair ordering is `itertools.combinations(range(M), 2)`. Fit and predict both
use this contract — pair ordering is asserted via that constructor identity.

## Run examples

```bash
PY=/usr/local/Anaconda3-2025.06/bin/python3

# Auto-select feature_mode and C, fit on the 4 base models we already have.
$PY src/stacking/fit_stacker.py \
    stacking.base_models='[best_vjepa2_l_256_probe_val.npz,best_vjepa2_anticipator_val.npz,best_vjepa2_static_specialist_val.npz,vjepa2_focal_specialist_val.npz]' \
    stacking.feature_mode=auto stacking.C=auto

# Greedy forward selection over more candidates than you want to keep.
$PY src/stacking/forward_select.py \
    stacking.base_models='[a_val.npz,b_val.npz,c_val.npz,d_val.npz,e_val.npz,f_val.npz]' \
    stacking.out_path=stacking_cache/stacker_fwd.joblib \
    stacking.feature_mode=auto stacking.C=auto
```

## Sanity checks (run after fit)

- The .joblib carries `cv_seed`, `feature_mode_sweep`, `C_sweep`, and
  (forward_select only) `forward_select_history`. Inspect these to confirm
  the chosen settings won by a meaningful margin, not 0.0001.
- `feature_dim > 2000` triggers a warning — large feature dim on a small val
  set (6.7k samples in our case) is at risk of overfitting; raise `C` to
  regularize harder, or drop a model.
- `class_order` and `video_ids` are asserted identical across caches at fit
  AND predict; same with `class_order` from cache vs the persisted stacker
  at predict.
