# CLAUDE.md

## Project

**"What Happens Next?"** video classification (École Polytechnique CSC_43M04_EP, SSv2-style).
- 33 action classes. Each video = a folder of JPG frames.
- Model takes a fixed number of frames per clip and returns class logits.
- **Track 1 — closed world** (the only track we target): train from scratch on challenge data. No ImageNet/external pretrained weights, no other data. Track 2 (open world) is out of scope — never propose pretrained backbones or external pretraining corpora.

## Layout

- `src/train.py` — training loop. Saves best-by-val-acc checkpoint with full merged Hydra config inside the `.pt`. Also writes `_last.pt` every epoch for crash-safe resume.
- `src/evaluate.py` — rebuilds model from checkpoint's embedded config; reports top-1 / top-5 on `dataset.val_dir`.
- `src/create_submission.py` — inference on all `test_dir/video_*/`; writes `video_name,predicted_class` CSV.
- `src/dataset/video_dataset.py` — `VideoFrameDataset` + `collect_video_samples`. Returns `(T, C, H, W)` tensors; label parsed from `NNN_Name` folder prefix.
- `src/models/cnn_baseline.py` — ResNet18 + temporal mean-pool. Sole model in the slim scaffold; add new models alongside.
- `src/utils.py` — `set_seed`, `build_transforms`, `atomic_torch_save`, RNG capture/restore, resume cfg-hash.
- `src/configs/` — Hydra: `config.yaml` composes `model/`, `data/`, `train/`, `experiment/`. Run from repo root.

Authoritative label CSVs live in `labels/` (`train_video_labels.csv`, `val_video_labels.csv`) but the dataset class parses labels from folder prefixes — keep both consistent.

## Stack

Python 3.10+, `uv` for env (`uv sync`). PyTorch (CUDA 12.8 wheels), torchvision, Hydra, OmegaConf, Pillow, tqdm.
Hardware: local CUDA GPU. Always default `training.device=cuda`.

## Commands

Run from `/Data/challenge_sb2/challenge_sb` (the Hydra `${hydra:runtime.cwd}` interpolations expect this):

```bash
# Smoke test first — always — before any long run
uv run python src/train.py experiment=baseline_from_scratch \
  dataset.max_samples=64 training.epochs=1 training.batch_size=4

# Full training — ALWAYS wrap in tmux so SSH drops can't kill it
tmux new -s train "uv run python src/train.py experiment=baseline_from_scratch 2>&1 | tee train.log"
#   detach: Ctrl-b d   |   reattach: tmux attach -t train   |   list: tmux ls

# Evaluate (foreground OK, fast)
uv run python src/evaluate.py training.checkpoint_path=best_model.pt

# Submission (foreground OK, ~1 min on 6913 test videos)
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
- **Current goal:** new from-scratch implementation aimed at maximizing Track 1 val accuracy. Surface options with tradeoffs rather than picking unilaterally.
