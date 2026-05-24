# Completion auxiliary head

A binary "pretend vs real" head supervised by class-pair grouping, designed
to give the shared representation an explicit signal for the pretend/real
axis that CE has consistently failed to learn (per-class collapse on 11, 16,
17 is documented in `analysis/`).

## Architecture

Composition (not subclass) of `VJepa2AnticipatorClassifier`:

- Backbone + motion + anticipator + attentive probe → unchanged.
- New: `Linear(d=1024, 1)` on the global pooled feature (the same `(B, d)`
  tensor that feeds the global_head used by the main classifier).

Forward (training): `(logits, {"completion": loss_or_None})`.
Forward (eval / `not training` / `labels is None`): `logits` only.

## Class pair definitions

Verified against `processed_data/train/` folder names:

| Pretend (target 0) | Real (target 1) |
|---|---|
| 14 Pretending-pick | 11 Picking-up |
| 15 Pretending-pour-out | 13 Pouring-out |
| 16 Pretending-put | 22 Putting-into |
| 17 Pretending-throw | 29 Throwing |

The remaining 24 classes (incl. structurally absent class 27) → target -1,
masked out of the aux loss.

## Aux loss policy

- `BCEWithLogitsLoss(reduction="none")` — we average manually over **valid**
  samples only (mask drops -1). Averaging over the full batch would dilute
  the weight when most batches have few pretend/real samples.
- If a batch has 0 valid samples, the aux tensor returned is `None` and
  train.py treats it as "no contribution this step".
- Non-finite or runaway aux (>10× the CE term) is skipped per step with a
  warning. Implemented in `train._apply_aux`.

## train.py integration

Additive, back-compat:

- New `_apply_aux(...)` helper accepts both scalar aux_loss (old contract,
  used by vjepa2_anticipator's future-frame regression) and dict aux_loss
  (new contract, used here).
- New `aux_weights_dict` argument to `train_one_epoch`, sourced from
  `cfg.aux_weights` (top-level). Each entry is **capped at 0.15** at
  training start; values above print a warning and clamp.
- Models with a class-level `needs_labels = True` flag receive labels via
  `model(video, labels=labels)`; others continue to be called as
  `model(video)`.

## What to launch

```bash
PY=/usr/local/Anaconda3-2025.06/bin/python3

# Smoke test
$PY src/train.py experiment=vjepa2_completion_aux \
    dataset.max_samples=64 training.epochs=1 training.batch_size=4 \
    training.amp=false wandb.enabled=false training.resume=false

# Full training (background, SSH-safe)
PYTHON=$PY bash scripts/launch.sh vjepa2_completion_aux
```

## Expected outcome

- Per-class accuracy on classes 11, 16, 17 (the consistent collapsers) should
  rise vs the bare anticipator. If those stay collapsed, the aux signal isn't
  reaching them — try raising `aux_weights.completion` to 0.15 (the cap).
- Overall val accuracy: target parity-to-slight-improvement over anticipator
  (≈0.69 single-view). The real win is diversity in the stacker: completion-
  aux predictions should agree with focal_specialist on most clips but
  disagree on the pretend/real pairs.

## Failure modes to watch

- Train log shows `"aux 'completion' loss X.XX >> ce Y.YY (>10x); skipping"`
  more than once per epoch → BCE is unstable. Drop `aux_weights.completion`
  to 0.05, or check that the completion targets are being computed correctly
  (label space mismatch is the likely culprit).
- Val acc drops vs anticipator baseline → completion supervision is
  competing with CE; either the weight is too high or the head architecture
  is conflicting with the probe (unlikely given the head only reads global_out).
