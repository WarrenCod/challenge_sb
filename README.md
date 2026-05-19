# Video classification challenge

Codebase for the CSC_43M04_EP "What Happens Next?" challenge: video classification on folders of extracted JPG frames, 33 action classes (Track 1 — closed world, from-scratch training).

## Setup

```bash
uv sync
```

Download the dataset and unzip so `processed_data/` sits at the repo root with:
- `processed_data/train/` — class subfolders (`000_…/video_<id>/frame_*.jpg`)
- `processed_data/val/`  — same layout
- `processed_data/test/` — `video_<id>/` folders (no class grouping)

## Run

From the repo root:

```bash
# Smoke test
python src/train.py experiment=baseline_from_scratch dataset.max_samples=64 training.epochs=1

# Full training (wrap in tmux for long runs)
python src/train.py experiment=baseline_from_scratch

# Evaluate
python src/evaluate.py training.checkpoint_path=best_model.pt

# Submission CSV
python src/create_submission.py training.checkpoint_path=best_model.pt
```

The best checkpoint is saved at `training.checkpoint_path` (default `best_model.pt` in cwd). Per-epoch `<stem>_last.pt` enables crash-safe resume — delete it (or pass `training.resume=false`) to start fresh.

## Code layout

| File | Role |
|---|---|
| `src/train.py` | Training loop, best + last checkpointing, resume |
| `src/evaluate.py` | Top-1 / top-5 on full `dataset.val_dir` |
| `src/create_submission.py` | Inference on `test_dir`, writes `video_name,predicted_class` CSV |
| `src/dataset/video_dataset.py` | `VideoFrameDataset` returning `(T, C, H, W)` tensors |
| `src/models/cnn_baseline.py` | ResNet18 + temporal mean-pool baseline |
| `src/utils.py` | seed, transforms, atomic save, resume helpers |
| `src/configs/` | Hydra: `config.yaml` composes `model/`, `data/`, `train/`, `experiment/` |

Checkpoints embed the merged Hydra config, so `evaluate.py` and `create_submission.py` rebuild the correct model automatically — no inference-side registry to maintain.

## Adding a model

1. Implement `src/models/<name>.py` as `nn.Module` mapping `(B, T, C, H, W) → (B, num_classes)`.
2. Add a `cfg.model.name == "<name>"` branch in `build_model` in `src/train.py`.
3. Add `src/configs/model/<name>.yaml` and `src/configs/experiment/<name>.yaml`.

Then `python src/train.py experiment=<name>`.
