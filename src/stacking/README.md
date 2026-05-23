# Stacking pipeline

A 3-step ensemble pipeline that learns a per-class trust assignment over the
softmax outputs of any number of base models. Sits alongside the simpler
`ensemble_predict.py` (which just averages softmax). Use the stacker when the
base models have different per-class strengths (e.g. our anticipator dominates
on motion classes, the specialist dominates on static/pretending classes —
exactly the case where a learned combiner beats a flat average).

All commands run from `/Data/challenge_sb/challenge_sb` (the repo root).
Paths in `stacking.cache_dir` / `stacking.out_path` are resolved against the
launch directory, **not** Hydra's `outputs/<ts>/`, so caches and the saved
stacker persist across runs.

---

## 1. Cache val predictions for each checkpoint

```bash
PY=/usr/local/Anaconda3-2025.06/bin/python3

$PY src/stacking/cache_predictions.py \
    training.checkpoint_path=checkpoints/best_vjepa2_l_256_probe.pt \
    stacking.split=val training.batch_size=4

$PY src/stacking/cache_predictions.py \
    training.checkpoint_path=checkpoints/best_vjepa2_anticipator.pt \
    stacking.split=val training.batch_size=4

$PY src/stacking/cache_predictions.py \
    training.checkpoint_path=checkpoints/best_vjepa2_static_specialist.pt \
    stacking.split=val training.batch_size=4
```

Each writes `stacking_cache/<ckpt_stem>_val.npz` containing
post-TTA softmax probs, video_ids, labels, class_order, config_hash. Sort
order is deterministic, so reruns produce identical files. Pass
`stacking.force=true` to overwrite an existing cache.

TTA control is per-cache: pass `dataset.tta=true 'dataset.tta_offsets=[-0.5,0,0.5]'`
to cache the TTA-averaged softmax instead of single-view.

---

## 2. Fit the stacker on the val caches

```bash
$PY src/stacking/fit_stacker.py \
    stacking.base_models='[best_vjepa2_l_256_probe_val.npz,best_vjepa2_anticipator_val.npz,best_vjepa2_static_specialist_val.npz]'
```

Prints 5-fold stratified CV accuracy of the stacker vs the simple-average
baseline (per-class breakdown sorted by gain), then refits on the full val set
and saves `stacking_cache/stacker.joblib`. If the stacker's CV accuracy is
**below** the simple-average baseline, it prints a warning — the meta-classifier
is overfitting val noise; try `stacking.feature_mode=concat_logits`, lower
`stacking.C=0.1`, or `stacking.class_weight=balanced`.

Feature modes:
- `concat_probs` (default) — raw softmax concatenated, `(N, M·C)` features
- `concat_logits` — `log(probs + 1e-9)`, often more linear-friendly
- `per_class` — one binary one-vs-rest LR per class; features for class `c` are
  the M models' probabilities for class `c` only

---

## 3. Cache test predictions for the same checkpoints

```bash
$PY src/stacking/cache_predictions.py \
    training.checkpoint_path=checkpoints/best_vjepa2_l_256_probe.pt \
    stacking.split=test training.batch_size=4

$PY src/stacking/cache_predictions.py \
    training.checkpoint_path=checkpoints/best_vjepa2_anticipator.pt \
    stacking.split=test training.batch_size=4

$PY src/stacking/cache_predictions.py \
    training.checkpoint_path=checkpoints/best_vjepa2_static_specialist.pt \
    stacking.split=test training.batch_size=4
```

---

## 4. Produce the final stacked submission

```bash
$PY src/stacking/predict_stacker.py \
    stacking.base_models='[best_vjepa2_l_256_probe_test.npz,best_vjepa2_anticipator_test.npz,best_vjepa2_static_specialist_test.npz]' \
    dataset.submission_output=submissions/stacked.csv
```

The order of `stacking.base_models` must match step 2 (with `_val.npz` →
`_test.npz`). The script hard-fails on mismatched order or differing
`class_order` — silently misaligning class indices is the single worst bug in
stacking. It writes:
- `submissions/stacked.csv` — `video_name,predicted_class` for Kaggle
- `submissions/stacked.npz` — the stacker's full softmax, for downstream
  re-ensembling with other stackers

---

## Adding a fourth (or Nth) model

Stacking is fully modular. To add a new model:

1. Train it (any architecture, as long as it outputs the same `num_classes`)
2. Cache its val and test predictions (`stacking.split=val` and `=test`)
3. Refit the stacker with one extra entry in `stacking.base_models`
4. Re-run `predict_stacker.py` with the matching `_test.npz`

**No code changes.** The stacker supports 2, 3, 4, or N models — the
`stacking.base_models` list is the only thing that changes.

## Notes

- The anticipator checkpoint (the 0.675 Kaggle model) lives on the other
  machine. To include it locally, scp the `.pt` into `checkpoints/` first.
- All base models must produce the same `num_classes` and same `class_order` —
  the scripts hard-fail otherwise. For the V-JEPA family this is always 33.
