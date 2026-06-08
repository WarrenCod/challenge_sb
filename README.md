# Video classification challenge — Track 2 (Open World)

Codebase for the CSC_43M04_EP (Modal d'informatique, Deep Learning in Computer
Vision) challenge **"What Happens Next?"** — classify a clip of extracted JPG
frames into one of 33 Something-Something-v2-style action classes.

This is a **Track 2** submission built around **V-JEPA 2**: one SSL-pretrained
space-time backbone, explored through a family of readout heads (attentive
probe, temporal forecast, anticipator, static/intent specialists, and
pretend/real · hand-keypoint · VideoMAE-future auxiliary fusions), combined by a
learned **stacking** ensemble. DINOv2 and VideoMAE are kept as comparison
backbones.

## Repository structure

```
src/
  train.py              training loop; saves best-by-val-acc checkpoint (+ EMA)
  evaluate.py           top-1/top-5 on the full external val set
  create_submission.py  test-set inference -> video_name,predicted_class CSV
  analyze_predictions.py per-class accuracy + confusion-matrix diagnostics
  models/               vjepa2*.py (backbone + readout heads), videomae.py,
                        modular.py (DINOv2 assembler)
  dataset/              frame loading + label-aware / hand / vmae-cache variants
  dataset/augmentations.py  tiered clip augmentation + label-aware HFlip
  losses/               focal + balanced-CE factory
  preprocessing/        offline hand-keypoint and VideoMAE-future caches
  stacking/             cache predictions, fit/predict the meta-classifier
  configs/              Hydra: experiment/ · model/ · data/ · train/ · augmentation/
tests/                  augmentation invariants (incl. the no-unauthorised-HFlip gate)
```

## Getting the data

1. Download the prepared dataset from Google Drive: [frames.zip] https://drive.google.com/file/d/1SlRJBD6cyXMr5772kOKe5xXAU9Scu5vR/view?usp=drive_link

2. Unzip it so that you have a `processed_data` folder at the **root of this project** (next to `src/`), with at least:
   - `processed_data/train/` — class subfolders, each containing `video_<id>/frame_*.jpg`
   - `processed_data/val/` — same layout for validation
   - `processed_data/test/` — video subfolders, used for submission 
   The exact subfolder names under `processed_data` must match what you set in the Hydra config (see below). The default configuration expects paths like `processed_data/train`, `processed_data/val`, and `processed_data/test` (see `src/configs/data/default.yaml`).

If your zip uses a different folder name than `val2`, either rename it or override the paths on the command line (examples below).

## Environment

Python 3.10+. Install the project and its dependencies (declared in
`pyproject.toml`):

```bash
pip install -e .
```

Run from the repo root (Hydra resolves `configs/` via `config_path="configs"`,
so `cd src` is optional):

```bash
python src/train.py experiment=vjepa2_l_256_probe
```

## How the code is organized

| Piece | Role |
|--------|------|
| `dataset/video_dataset.py` | Loads `T` frames per video folder, applies image transforms, returns tensors `(batch, time, channels, height, width)` and integer labels. |
| `models/` | Neural networks: each model maps a batch of shape `(B, T, C, H, W)` to logits `(B, num_classes)`. |
| `utils.py` | Image transforms, train/val split helper, seeds. |
| `train.py` | Training loop; saves the best checkpoint by validation accuracy (full Hydra config + weights). |
| `evaluate.py` | Rebuilds the model from the checkpoint config and reports **top-1** and **top-5** on the **full** validation directory (`dataset.val_dir`). |
| `create_submission.py` | Loads a checkpoint, runs inference on the test split, writes `video_name,predicted_class`. |
| `configs/` | [Hydra](https://hydra.cc/) YAML: **`experiment/`** (choose a preset), **`model/`**, **`data/`**, **`train/`**. |

The main composition file is `configs/config.yaml`. Global values such as `num_classes: 33` apply across model configs.

### Experiments (recommended way to train)

An **experiment** selects which model and other settings (learning rate, optimizer, data augmentation) to use without editing Python. This is a **Track 2 (Open World)** submission centred on **V-JEPA 2**; DINOv2 and VideoMAE are kept as ensemble/comparison backbones. Defaults live in `configs/experiment/`:

V-JEPA 2 (ViT-L/16, SSL web-video prior) — one backbone, several readouts:
- `vjepa2_l_256` — mean-pool over the 512 space-time tokens
- `vjepa2_l_256_probe` — 16-query / 2-block attentive probe (the flagship readout)
- `vjepa2_forecast` — + TemporalExtrapolator (explicit Δ = t1−t0 + autoregressive t2̂/t3̂)
- `vjepa2_anticipator` — motion + class-conditioned probe stack
- `vjepa2_static_specialist` / `vjepa2_focal_specialist` — per-token motion-magnitude feature for static-action classes (balanced-CE vs focal ablation)
- `vjepa2_completion_aux` — + binary pretend-vs-real auxiliary head
- `vjepa2_hand_aux` — + cached MediaPipe hand-keypoint features fused at the head
- `vjepa2_vmae_future` — + cached VideoMAE future-frame tokens fused into the probe

Comparison backbones: `videomae_l_k400` (K400-supervised), `exp_dinov2_transformer` (image-SSL + temporal Transformer).

Run:

```bash
python src/train.py experiment=vjepa2_l_256_probe
```

This sets the active `model` group (via Hydra `override /model: ...`). You can still override any field:

```bash
python train.py experiment=vjepa2_l_256_probe augmentation=heavy training.batch_size=8
python train.py training.epochs=30 training.lr=1e-4
```

The best checkpoint is written to **`training.checkpoint_path`** (see printed path). It always stores the **full merged Hydra config**, so evaluation and submission reload the same architecture automatically.

Hydra may create an `outputs/` folder with logs for each run.

## Evaluation

Evaluation uses the **entire** validation set under **`dataset.val_dir`** (no random split). The checkpoint must have been produced by the current `train.py` (it needs the saved `config` inside the `.pt` file).

```bash
python evaluate.py training.checkpoint_path=best_model.pt
```

```bash
python evaluate.py training.checkpoint_path=/path/to/ckpt.pt dataset.val_dir=/path/to/val
```

## Creating a submission file

Reads test frames from **`dataset.test_dir`**, clip order from **`dataset.test_manifest`**, writes **`dataset.submission_output`**.

```bash
python create_submission.py training.checkpoint_path=best_model.pt
```

```bash
python create_submission.py \
  training.checkpoint_path=best_model.pt \
  dataset.submission_output=../my_submission.csv
```

CSV format:

```text
video_name,predicted_class
video_12345,7
```

## Adding a new model

1. **Implement** `torch.nn.Module` in `src/models/your_model.py`.  
   - **Input:** `(B, T, C, H, W)`  
   - **Output:** logits `(B, num_classes)`.

2. **Register once** in `train.py` inside `build_model()`: add a branch for `cfg.model.name == "your_model_name"` and return your module.

3. **Add** `src/configs/model/your_model.yaml`:

   ```yaml
   # @package _global_
   model:
     name: your_model_name
     pretrained: true
     num_classes: ${num_classes}
     # your hyperparameters
   ```

4. **Add an experiment** `src/configs/experiment/your_experiment.yaml` that points Hydra at that model:

   ```yaml
   # @package _global_
   defaults:
     - override /model: your_model
   ```

   Optionally add more `defaults` lines or same-level keys to override data or training for that experiment only.

5. **Train**:

   ```bash
   python train.py experiment=your_experiment
   ```

`evaluate.py` and `create_submission.py` do **not** need edits: they call `build_model` with the config saved in your checkpoint.

## Tips

- Set `training.device=cuda` when a GPU is available; use `cpu` otherwise.
- Keep `num_classes` in `configs/config.yaml` aligned with the dataset (default **33**).
- `dataset.seed` controls the internal train/val split during training only.

If something fails, check that `processed_data` paths in `configs/data/default.yaml` (or your CLI overrides) match the folder you downloaded.
