# Branch: feat/vjepa2-completion-aux

## What's in this branch

- `src/models/vjepa2_completion_aux.py`: anticipator + binary completion head, returns `(logits, {"completion": loss|None})` during training.
- `src/train.py`: additive edits — `_apply_aux` helper, `aux_weights_dict` plumbing, `needs_labels` flag dispatch, build_model elif.
- `src/configs/experiment/vjepa2_completion_aux.yaml`: 30-ep training recipe, `aux_weights.completion=0.10`.
- `docs/completion_aux.md`: full design + integration notes.

## What to launch

```bash
PY=/usr/local/Anaconda3-2025.06/bin/python3

# Smoke
$PY src/train.py experiment=vjepa2_completion_aux \
    dataset.max_samples=64 training.epochs=1 training.batch_size=4 \
    training.amp=false wandb.enabled=false training.resume=false

# Full
PYTHON=$PY bash scripts/launch.sh vjepa2_completion_aux
```

## Expected outcome

- ~30 epochs at ~4-5 min/epoch on A5000 ≈ 2.5 h total.
- Target val: ≈0.69 single-view (parity with anticipator/focal). Diversity gain in the stack is the real metric.
- Per-class watch: 11, 16, 17 (the consistent collapsers).

## No preprocessing required.
