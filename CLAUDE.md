# CLAUDE.md

## Project

**"What Happens Next?"** video classification (École Polytechnique CSC_43M04_EP, SSv2-style).
- 33 action classes. Each video = a folder of JPG frames.
- Model takes a fixed number of frames per clip and returns class logits.
- **Track 1 — closed world** (the only track we target): train from scratch on challenge data. No ImageNet/external pretrained weights, no other data. Track 2 (open world) is out of scope — never propose pretrained backbones or external pretraining corpora.

## Layout

### Supervised classification (existing scaffold)
- `src/train.py` — training loop. Saves best-by-val-acc checkpoint with full merged Hydra config inside the `.pt`. Also writes `_last.pt` every epoch for crash-safe resume.
- `src/evaluate.py` — rebuilds model from checkpoint's embedded config; reports top-1 / top-5 on `dataset.val_dir`.
- `src/create_submission.py` — inference on all `test_dir/video_*/`; writes `video_name,predicted_class` CSV.
- `src/dataset/video_dataset.py` — `VideoFrameDataset` + `collect_video_samples`. Returns `(T, C, H, W)` tensors; label parsed from `NNN_Name` folder prefix.
- `src/models/cnn_baseline.py` — ResNet18 + temporal mean-pool.
- `src/models/vit_classifier.py` — ViT-Ti (patch=14, 192-dim) + `AttentivePool` + linear head. Used by both supervised training and the LeWM probe.
- `src/utils.py` — `set_seed`, `build_transforms`, `atomic_torch_save`, RNG capture/restore, resume cfg-hash.
- `src/configs/` — Hydra: `config.yaml` composes `model/`, `data/`, `train/`, `experiment/`. Run from repo root.

### LeWM self-supervised pipeline (new)
- `src/models/lewm.py` — `SIGReg` + `TemporalPredictor` + `LeWM`. No action conditioning, no EMA, no stop-gradient. See `PLAN.md` for architecture details.
- `src/pretrain.py` — LeWM pretraining loop. Uses all three splits (train + val + test, ~58K unlabeled clips). Separate Hydra config: `src/configs/pretrain_config.yaml`. Saves `lewm_pretrain.pt` (encoder only) and `lewm_pretrain_last.pt` (full resume state).
- `src/probe.py` — loads encoder from `lewm_pretrain.pt`, attaches `AttentivePool` + linear head, trains on labeled train/val. Saves a standard checkpoint readable by `evaluate.py` and `create_submission.py`.
- `src/configs/pretrain_config.yaml` — top-level Hydra config for `pretrain.py` (separate from `config.yaml`).

Authoritative label CSVs live in `labels/` (`train_video_labels.csv`, `val_video_labels.csv`) but the dataset class parses labels from folder prefixes — keep both consistent.

## Stack

Python 3.10+, `uv` for env (`uv sync`). PyTorch (CUDA 12.8 wheels), torchvision, Hydra, OmegaConf, Pillow, tqdm.
Hardware: local CUDA GPU. Always default `training.device=cuda`.

## Commands

Run from `/Data/challenge_sb2/challenge_sb` (the Hydra `${hydra:runtime.cwd}` interpolations expect this):

```bash
# ── LeWM pipeline (primary approach) ──────────────────────────────────────

# 1. Smoke test pretraining (always do this first)
uv run python src/pretrain.py \
  dataset.max_samples=64 training.epochs=1 training.batch_size=4

# 2. Full pretraining (~35K steps, a few hours on A5000)
tmux new -s pretrain "uv run python src/pretrain.py 2>&1 | tee pretrain.log"
#   detach: Ctrl-b d   |   reattach: tmux attach -t pretrain

# 3. Smoke test probe
uv run python src/probe.py pretrain_checkpoint=lewm_pretrain.pt \
  dataset.max_samples=64 training.probe_epochs=1 training.batch_size=4

# 4. Full probe (30 epochs frozen + 20 finetune)
tmux new -s probe "uv run python src/probe.py pretrain_checkpoint=lewm_pretrain.pt \
  training.probe_epochs=30 training.finetune_epochs=20 \
  training.checkpoint_path=lewm_probe.pt 2>&1 | tee probe.log"

# 5. Evaluate probe checkpoint
uv run python src/evaluate.py training.checkpoint_path=lewm_probe.pt

# 6. Submission
uv run python src/create_submission.py training.checkpoint_path=lewm_probe.pt

# ── Utilities ──────────────────────────────────────────────────────────────

# Evaluate any checkpoint
uv run python src/evaluate.py training.checkpoint_path=best_model.pt

# Submission from any checkpoint
uv run python src/create_submission.py training.checkpoint_path=best_model.pt
```

Checkpoints embed the full Hydra config, so `evaluate.py` and `create_submission.py` rebuild the right architecture automatically. **Don't add a separate model registry** for inference.

## Adding a new model

1. `src/models/<name>.py`: `nn.Module` with `(B,T,C,H,W) → (B,num_classes)`.
2. Add a branch in `build_model` in `src/train.py` keyed on `cfg.model.name`.
3. `src/configs/model/<name>.yaml` with `# @package _global_` and `model.name: <name>`.
4. `src/configs/experiment/<name>.yaml` with `defaults: [- override /model: <name>]`.

`evaluate.py` / `create_submission.py` need no edits.

## Data

```
processed_data/
├── train/   class subfolders 000_Closing_something/, …, 032_…/  (folder prefix = class idx)
├── val/     same layout
└── test/    video_<id>/ subfolders (no class grouping)
```

- Class indices `0..32` (33 classes). **Index 27 is absent** from disk. Keep `num_classes=33` anyway — the head slot is just never exercised.
- `train/` may contain extra class folders missing from `val/` (stale numeric scheme that mislabels duplicates). `train.py` filters to the canonical set defined by `val/` — don't disable that.

## Working preferences

- **Propose before editing.** For non-trivial changes, walk through the approach + tradeoffs first; wait for "go" before touching files. Bug fixes and obvious small changes can proceed directly.
- **Smoke-test before long training.** Use `dataset.max_samples=64 training.epochs=1` to verify the pipeline before committing GPU hours.
- **Every training run survives SSH disconnection.** Long `python src/train.py …` calls are never launched in the foreground — always wrap in `tmux`. Smoke tests can stay in foreground.
- **User background:** comfortable with PyTorch; frame explanations accordingly. Briefly ground video-specific terms (TSM, V-JEPA, two-stream, etc.) when first used.
- **Current goal:** LeWM self-supervised pretraining → attentive-pool probe → maximize Track 1 val accuracy. See `PLAN.md` for the full architecture and design rationale. Surface options with tradeoffs rather than picking unilaterally.
