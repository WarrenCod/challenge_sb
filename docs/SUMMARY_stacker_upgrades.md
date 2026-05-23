# Branch: feat/stacker-upgrades

## What's in this branch

- `src/stacking/fit_stacker.py`: interaction + concat_logits_interaction feature modes, `auto` for feature_mode, `auto` for C, `cv_seed` persisted.
- `src/stacking/predict_stacker.py`: matching feature builder; pair ordering contract.
- `src/stacking/forward_select.py`: greedy forward selection over N candidate caches.
- `src/configs/stacking/default.yaml`: new keys (min_gain, select_feature_mode, select_C).
- `docs/stacker_upgrades.md`: usage + sanity-check checklist.

## What to launch

```bash
PY=/usr/local/Anaconda3-2025.06/bin/python3

# Re-fit existing 4-model stack with auto-everything (compare to current 0.7091)
$PY src/stacking/fit_stacker.py \
    stacking.base_models='[best_vjepa2_l_256_probe_val.npz,best_vjepa2_anticipator_val.npz,best_vjepa2_static_specialist_val.npz,vjepa2_focal_specialist_val.npz]' \
    stacking.feature_mode=auto stacking.C=auto \
    stacking.out_path=stacking_cache/stacker_auto.joblib

# Once new base-model caches are produced (vmae_future, hand_aux, completion_aux):
$PY src/stacking/forward_select.py \
    stacking.base_models='[<all 7+ cache filenames>]' \
    stacking.out_path=stacking_cache/stacker_fwd.joblib \
    stacking.feature_mode=auto stacking.C=auto
```

## Expected outcome

- Auto-select on the existing 4 caches should pick the best of {concat_probs, concat_logits, interaction, concat_logits_interaction} and the best of {0.1, 0.3, 1.0, 3.0, 10.0}. CV likely within ±0.005 of current 0.7091 — the lift comes from forward_select once new caches exist.
- Forward selection with 7+ candidates will likely drop probe (per existing LOO ablation finding) and select the best 3-5 of the available pool.

## No GPU needed

This branch is sklearn-only. Runs in seconds on CPU.
