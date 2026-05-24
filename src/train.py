"""
Train a video classifier on folders of frames.

Run from the ``src/`` directory (so ``configs/`` resolves)::

    python train.py
    python train.py experiment=cnn_lstm

Pick an **experiment** under ``configs/experiment/`` (each one selects a model and can
add more overrides). You can still override any key, e.g. ``model.pretrained=false``.

Training uses ``dataset.train_dir`` and ``split_train_val`` for an internal train/val
split; the dedicated ``dataset.val_dir`` is for ``evaluate.py`` only.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from dataset.video_dataset_with_hand import VideoFrameDatasetWithHand
from dataset.video_dataset_with_vmae_cache import VideoFrameDatasetWithVmaeCache
from models.cmt import CMT
from models.cnn_baseline import CNNBaseline
from models.cnn_lstm import CNNLSTM
from models.modular import build_modular_model
from models.videomae import VideoMAEClassifier
from models.vjepa2 import VJepa2Classifier
from models.vjepa2_anticipator import VJepa2AnticipatorClassifier
from models.vjepa2_forecast import VJepa2ForecastClassifier
from models.vjepa2_hand_aux import VJepa2HandAuxClassifier
from models.vjepa2_probe import VJepa2ProbeClassifier
from models.vjepa2_static_specialist import VJepa2StaticSpecialistClassifier
from models.vjepa2_vmae_future import VJepa2VmaeFutureClassifier
from models.vjepa2_completion_aux import VJepa2CompletionAuxClassifier

from losses import build_loss
from utils import (
    ModelEMA,
    atomic_torch_save,
    build_llrd_param_groups,
    build_strong_clip_transform,
    build_transforms,
    capture_rng_state,
    finish_wandb,
    init_wandb,
    make_resume_hash,
    mixup_batch,
    restore_rng_state,
    set_seed,
    split_train_val,
    wandb_log,
)


def build_model(cfg: DictConfig) -> nn.Module:
    """Create the model described by cfg.model.name."""
    name = cfg.model.name
    num_classes = cfg.model.num_classes

    if name == "cnn_baseline":
        return CNNBaseline(num_classes=num_classes, pretrained=cfg.model.pretrained)
    if name == "cnn_lstm":
        hidden = cfg.model.get("lstm_hidden_size", 512)
        return CNNLSTM(
            num_classes=num_classes,
            pretrained=cfg.model.pretrained,
            lstm_hidden_size=int(hidden),
        )
    if name == "modular":
        return build_modular_model(cfg.model, num_classes=num_classes)
    if name == "videomae":
        return VideoMAEClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "MCG-NJU/videomae-base")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 224)),
            drop_path=float(cfg.model.get("drop_path", 0.1)),
            head_dropout=float(cfg.model.get("head_dropout", 0.2)),
        )
    if name == "vjepa2":
        return VJepa2Classifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            drop_path=float(cfg.model.get("drop_path", 0.2)),
            head_dropout=float(cfg.model.get("head_dropout", 0.3)),
        )
    if name == "vjepa2_probe":
        return VJepa2ProbeClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            drop_path=float(cfg.model.get("drop_path", 0.2)),
            head_dropout=float(cfg.model.get("head_dropout", 0.1)),
            probe_n_blocks=int(cfg.model.get("probe_n_blocks", 2)),
            probe_n_queries=int(cfg.model.get("probe_n_queries", 16)),
            probe_n_heads=int(cfg.model.get("probe_n_heads", 16)),
            probe_mlp_ratio=int(cfg.model.get("probe_mlp_ratio", 4)),
        )
    if name == "vjepa2_forecast":
        return VJepa2ForecastClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            patch_size=int(cfg.model.get("patch_size", 16)),
            drop_path=float(cfg.model.get("drop_path", 0.2)),
            head_dropout=float(cfg.model.get("head_dropout", 0.1)),
            probe_n_blocks=int(cfg.model.get("probe_n_blocks", 2)),
            probe_n_queries=int(cfg.model.get("probe_n_queries", 16)),
            probe_n_heads=int(cfg.model.get("probe_n_heads", 16)),
            probe_mlp_ratio=int(cfg.model.get("probe_mlp_ratio", 4)),
            bottleneck_n_tokens=int(cfg.model.get("bottleneck_n_tokens", 8)),
            bottleneck_n_heads=int(cfg.model.get("bottleneck_n_heads", 8)),
        )
    if name == "vjepa2_static_specialist":
        return VJepa2StaticSpecialistClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            patch_size=int(cfg.model.get("patch_size", 16)),
            drop_path=float(cfg.model.get("drop_path", 0.2)),
            head_dropout=float(cfg.model.get("head_dropout", 0.1)),
            probe_n_blocks=int(cfg.model.get("probe_n_blocks", 2)),
            probe_n_queries=int(cfg.model.get("probe_n_queries", 16)),
            probe_n_heads=int(cfg.model.get("probe_n_heads", 16)),
            probe_mlp_ratio=int(cfg.model.get("probe_mlp_ratio", 4)),
        )
    if name == "vjepa2_anticipator":
        return VJepa2AnticipatorClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            patch_size=int(cfg.model.get("patch_size", 16)),
            drop_path=float(cfg.model.get("drop_path", 0.3)),
            head_dropout=float(cfg.model.get("head_dropout", 0.1)),
            probe_n_blocks=int(cfg.model.get("probe_n_blocks", 2)),
            probe_n_heads=int(cfg.model.get("probe_n_heads", 16)),
            probe_mlp_ratio=int(cfg.model.get("probe_mlp_ratio", 4)),
            n_global_queries=int(cfg.model.get("n_global_queries", 16)),
            n_future_tokens=int(cfg.model.get("n_future_tokens", 32)),
        )
    if name == "vjepa2_completion_aux":
        return VJepa2CompletionAuxClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            patch_size=int(cfg.model.get("patch_size", 16)),
            drop_path=float(cfg.model.get("drop_path", 0.3)),
            head_dropout=float(cfg.model.get("head_dropout", 0.1)),
            probe_n_blocks=int(cfg.model.get("probe_n_blocks", 2)),
            probe_n_heads=int(cfg.model.get("probe_n_heads", 16)),
            probe_mlp_ratio=int(cfg.model.get("probe_mlp_ratio", 4)),
            n_global_queries=int(cfg.model.get("n_global_queries", 16)),
            n_future_tokens=int(cfg.model.get("n_future_tokens", 32)),
        )
    if name == "vjepa2_hand_aux":
        return VJepa2HandAuxClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            drop_path=float(cfg.model.get("drop_path", 0.2)),
            head_dropout=float(cfg.model.get("head_dropout", 0.1)),
            probe_n_blocks=int(cfg.model.get("probe_n_blocks", 2)),
            probe_n_queries=int(cfg.model.get("probe_n_queries", 16)),
            probe_n_heads=int(cfg.model.get("probe_n_heads", 16)),
            probe_mlp_ratio=int(cfg.model.get("probe_mlp_ratio", 4)),
            hand_in_dim=int(cfg.model.get("hand_in_dim", 278)),
            hand_hidden_dim=int(cfg.model.get("hand_hidden_dim", 128)),
            hand_out_dim=int(cfg.model.get("hand_out_dim", 64)),
            hand_dropout=float(cfg.model.get("hand_dropout", 0.2)),
        )
    if name == "vjepa2_vmae_future":
        return VJepa2VmaeFutureClassifier(
            num_classes=num_classes,
            hf_id=str(cfg.model.get("hf_id", "facebook/vjepa2-vitl-fpc64-256")),
            pretrained=bool(cfg.model.pretrained),
            num_frames=int(cfg.dataset.num_frames),
            image_size=int(cfg.model.get("image_size", 256)),
            drop_path=float(cfg.model.get("drop_path", 0.2)),
            head_dropout=float(cfg.model.get("head_dropout", 0.1)),
            probe_n_blocks=int(cfg.model.get("probe_n_blocks", 2)),
            probe_n_queries=int(cfg.model.get("probe_n_queries", 16)),
            probe_n_heads=int(cfg.model.get("probe_n_heads", 16)),
            probe_mlp_ratio=int(cfg.model.get("probe_mlp_ratio", 4)),
            vmae_n_tokens=int(cfg.model.get("vmae_n_tokens", 96)),
            vmae_token_dim=int(cfg.model.get("vmae_token_dim", 1024)),
            adapter_hidden=int(cfg.model.get("adapter_hidden", 1024)),
            adapter_dropout=float(cfg.model.get("adapter_dropout", 0.1)),
        )
    if name == "cmt":
        return CMT(
            num_classes=num_classes,
            num_frames=int(cfg.dataset.num_frames),
            pretrained=bool(cfg.model.pretrained),
            c_prime=int(cfg.model.c_prime),
            motion_widths=list(cfg.model.motion_widths),
            d=int(cfg.model.d),
            set_num_blocks=int(cfg.model.set_num_blocks),
            set_num_heads=int(cfg.model.set_num_heads),
            set_ffn_mult=int(cfg.model.set_ffn_mult),
            head_hidden=int(cfg.model.head_hidden),
            dropout=float(cfg.model.dropout),
        )

    raise ValueError(f"Unknown model.name: {name}")


def _split_logits(output):
    """Models with aux supervision return (logits, aux_loss); others return logits.

    aux_loss is one of:
      - None (no aux this step)
      - tensor (scalar; weighted by cfg.training.aux_weight — back-compat)
      - dict[str, tensor|None] (new style; weighted by cfg.aux_weights[k])
    """
    if isinstance(output, tuple):
        return output[0], output[1]
    return output, None


def _apply_aux(
    base_loss: torch.Tensor,
    aux,
    aux_weight_scalar: float,
    aux_weights_dict,
    log_warn: bool = True,
) -> Tuple[torch.Tensor, float]:
    """Add aux contribution to base_loss. Returns (loss, aux_value_for_logging).

    Skips aux this step if it's non-finite or if any single aux term explodes
    to > 10x the base CE loss (guards against runaway aux supervision).
    aux_value_for_logging is 0.0 when no aux was actually added.
    """
    if aux is None:
        return base_loss, 0.0
    loss = base_loss
    aux_log = 0.0
    if isinstance(aux, dict):
        if aux_weights_dict is None:
            return base_loss, 0.0
        for k, v in aux.items():
            if v is None:
                continue
            w = float(aux_weights_dict.get(k, 0.0))
            if w <= 0.0:
                continue
            if not torch.isfinite(v):
                if log_warn:
                    print(f"[train] aux '{k}' is non-finite ({v.item()}); skipping this step.")
                continue
            v_val = float(v.detach().item())
            base_val = float(base_loss.detach().item())
            if v_val > 10.0 * max(base_val, 1e-6):
                if log_warn:
                    print(
                        f"[train] aux '{k}' loss {v_val:.4f} >> ce {base_val:.4f} "
                        "(>10x); skipping this step."
                    )
                continue
            loss = loss + w * v
            aux_log += w * v_val
        return loss, aux_log
    # Back-compat scalar path.
    if aux_weight_scalar <= 0.0 or not torch.isfinite(aux):
        return base_loss, 0.0
    return base_loss + aux_weight_scalar * aux, float(aux.detach().item())


def _unpack_batch(batch, extras_names):
    """Split a dataset batch into (video, extras_dict, labels).

    The base ``VideoFrameDataset`` yields ``(video, label)``. Extras-aware
    subclasses (e.g. ``VideoFrameDatasetWithHand``, ``VideoFrameDatasetWithVmaeCache``)
    insert one tensor per name in ``extras_names`` between the video and the
    label, in declared order.
    """
    if not extras_names:
        video, labels = batch
        return video, {}, labels
    n_extras = len(extras_names)
    if len(batch) != 2 + n_extras:
        raise RuntimeError(
            f"Batch tuple length {len(batch)} does not match expected "
            f"2 + {n_extras} (extras={extras_names})"
        )
    video = batch[0]
    extras = {name: batch[1 + i] for i, name in enumerate(extras_names)}
    labels = batch[-1]
    return video, extras, labels


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[GradScaler] = None,
    amp: bool = False,
    grad_clip: float = 0.0,
    epoch_label: str = "",
    mixup_alpha: float = 0.0,
    ema: Optional[ModelEMA] = None,
    aux_weight: float = 0.0,
    aux_weights_dict: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float, float]:
    """Returns (total_loss, ce_loss, aux_loss, top-1 accuracy) averaged over the epoch.

    With mixup_alpha > 0, accuracy is reported against the dominant label of each mixed
    pair (y_a). It's only a rough proxy for training fit; trust val/acc instead.

    aux_loss is averaged only over batches that produced one; reported as 0.0 if the
    model never returned an aux term (i.e., aux supervision off).
    """
    model.train()
    running_total = 0.0
    running_ce = 0.0
    running_aux = 0.0
    aux_samples = 0
    correct = 0
    total = 0

    # Models that need access to original labels for masked aux losses opt in
    # by setting a class-level ``needs_labels = True`` (e.g. vjepa2_completion_aux).
    needs_labels = bool(getattr(model, "needs_labels", False))
    # Models that need non-video inputs (cached features, etc.) opt in by setting
    # ``needs_extras = ("name1", "name2", ...)``; the loop forwards them as kwargs.
    extras_names = tuple(getattr(model, "needs_extras", ()) or ())

    bar = tqdm(data_loader, desc=f"{epoch_label} train", leave=False, dynamic_ncols=True)
    for batch in bar:
        video_batch, extras, labels = _unpack_batch(batch, extras_names)
        # video_batch: (B, T, C, H, W), labels: (B,)
        video_batch = video_batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        extras = {k: v.to(device, non_blocking=True) for k, v in extras.items()}

        if mixup_alpha > 0:
            # Mixup over extras isn't generally meaningful (e.g. atan2 of a
            # mixed direction is nonsense); current models that consume extras
            # set mixup_alpha=0 in their experiment config. Guard here too.
            if extras_names:
                raise RuntimeError(
                    "mixup_alpha > 0 is not supported with models that use "
                    f"extras={extras_names}; set training.mixup_alpha=0."
                )
            video_batch, (y_a, y_b, lam) = mixup_batch(video_batch, labels, mixup_alpha)
        else:
            y_a, y_b, lam = labels, labels, 1.0

        optimizer.zero_grad(set_to_none=True)

        def _forward():
            if needs_labels:
                return model(video_batch, labels=labels, **extras)
            return model(video_batch, **extras)

        stepped = True
        if amp and scaler is not None:
            with autocast(device_type=device.type, dtype=torch.float16):
                logits, aux_loss = _split_logits(_forward())
                ce = lam * loss_fn(logits, y_a) + (1.0 - lam) * loss_fn(logits, y_b)
                loss, aux_applied = _apply_aux(ce, aux_loss, aux_weight, aux_weights_dict)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # Scaler lowers the scale when it skipped the step due to inf/NaN grads.
            stepped = scaler.get_scale() >= prev_scale
        else:
            logits, aux_loss = _split_logits(_forward())
            ce = lam * loss_fn(logits, y_a) + (1.0 - lam) * loss_fn(logits, y_b)
            loss, aux_applied = _apply_aux(ce, aux_loss, aux_weight, aux_weights_dict)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None and stepped:
            scheduler.step()
        if ema is not None and stepped:
            ema.update(model)

        bsz = labels.size(0)
        running_total += float(loss.item()) * bsz
        running_ce += float(ce.item()) * bsz
        if aux_applied > 0.0:
            running_aux += aux_applied * bsz
            aux_samples += bsz
        predictions = logits.argmax(dim=1)
        correct += int((predictions == y_a).sum().item())
        total += bsz
        postfix = {
            "loss": running_total / total,
            "acc": correct / total,
            "lr": optimizer.param_groups[0]["lr"],
        }
        if aux_samples > 0:
            postfix["ce"] = running_ce / total
            postfix["aux"] = running_aux / aux_samples
        bar.set_postfix(**postfix)

    avg_total = running_total / max(total, 1)
    avg_ce = running_ce / max(total, 1)
    avg_aux = running_aux / max(aux_samples, 1) if aux_samples > 0 else 0.0
    accuracy = correct / max(total, 1)
    return avg_total, avg_ce, avg_aux, accuracy


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    amp: bool = False,
    epoch_label: str = "",
) -> Tuple[float, float]:
    """Returns (average loss, top-1 accuracy) on the validation loader."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    extras_names = tuple(getattr(model, "needs_extras", ()) or ())

    bar = tqdm(data_loader, desc=f"{epoch_label} val", leave=False, dynamic_ncols=True)
    for batch in bar:
        video_batch, extras, labels = _unpack_batch(batch, extras_names)
        video_batch = video_batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        extras = {k: v.to(device, non_blocking=True) for k, v in extras.items()}

        if amp:
            with autocast(device_type=device.type, dtype=torch.float16):
                logits = model(video_batch, **extras)
                loss = loss_fn(logits, labels)
        else:
            logits = model(video_batch, **extras)
            loss = loss_fn(logits, labels)

        running_loss += float(loss.item()) * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.size(0)
        bar.set_postfix(loss=running_loss / total, acc=correct / total)

    average_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return average_loss, accuracy


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    set_seed(int(cfg.dataset.seed))

    device_str = cfg.training.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    train_dir = Path(cfg.dataset.train_dir).resolve()
    all_samples = collect_video_samples(train_dir)

    # Keep only class folders whose names match the validation split — train/ contains
    # 23 extra folders under an older numeric scheme that duplicate canonical clips
    # under wrong labels; leaving them in poisons the CE signal.
    val_dir = Path(cfg.dataset.val_dir).resolve()
    val_dir_usable = val_dir.is_dir() and any(p.is_dir() for p in val_dir.iterdir())
    if val_dir_usable:
        canonical_classes = {p.name for p in val_dir.iterdir() if p.is_dir()}
        all_samples = [s for s in all_samples if s[0].parent.name in canonical_classes]

    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        all_samples = all_samples[: int(max_samples)]

    if val_dir_usable:
        # External val_dir is the real signal (matches Kaggle); internal split has
        # leaked overlap with train and inflates val_acc. Use 100% of train_dir for
        # training and the entire external val_dir for evaluation.
        train_samples = all_samples
        val_samples = collect_video_samples(val_dir)
        if max_samples is not None:
            val_samples = val_samples[: int(max_samples)]
        val_root_dir = val_dir
    else:
        train_samples, val_samples = split_train_val(
            all_samples,
            val_ratio=float(cfg.dataset.val_ratio),
            seed=int(cfg.dataset.seed),
        )
        val_root_dir = train_dir
    print(
        f"Training samples: {len(train_samples)}  Validation samples: {len(val_samples)} "
        f"(source: {'external val_dir' if val_dir_usable else 'internal split'})",
        flush=True,
    )

    # Match normalization to pretrained flag (ImageNet stats when using pretrained weights).
    if cfg.model.name == "modular":
        use_imagenet_norm = bool(cfg.model.spatial.get("pretrained", False))
    else:
        use_imagenet_norm = bool(cfg.model.get("pretrained", False))
    input_image_size = int(cfg.model.get("image_size", 224))
    train_transform = build_transforms(
        is_training=True, use_imagenet_norm=use_imagenet_norm, image_size=input_image_size,
    )
    eval_transform = build_transforms(
        is_training=False, use_imagenet_norm=use_imagenet_norm, image_size=input_image_size,
    )

    # Strong clip-aware augmentation (RandomResizedCrop + ColorJitter + RandAugment +
    # RandomErasing, all consistent across frames). Used when training a temporal model
    # like TSM where per-frame independent crops would scramble the motion signal.
    use_strong_aug = bool(cfg.training.get("strong_clip_aug", False))
    # Aux supervision (e.g. vjepa2_anticipator with future-frame regression):
    # train dataset returns num_frames + num_aux_frames frames; val/test always 0.
    num_aux_frames = int(cfg.training.get("num_aux_frames", 0))
    # Probe the model class to learn what extras the dataset must yield. Models
    # opt in via the `needs_extras` class attribute; each variant maps to its
    # own dataset wrapper.
    extras_names_planned = ()
    if cfg.model.name == "vjepa2_hand_aux":
        extras_names_planned = VJepa2HandAuxClassifier.needs_extras
    elif cfg.model.name == "vjepa2_vmae_future":
        extras_names_planned = VJepa2VmaeFutureClassifier.needs_extras

    def _make_dataset(root, samples, transform=None, clip_transform=None, aux_frames=0):
        kwargs = dict(
            root_dir=root,
            num_frames=int(cfg.dataset.num_frames),
            transform=transform,
            clip_transform=clip_transform,
            sample_list=samples,
            num_aux_frames=aux_frames,
        )
        if extras_names_planned == ("hand",):
            split_key = "train" if root == train_dir else "val"
            cache_path = cfg.dataset.get(f"hand_cache_{split_key}")
            if cache_path is None:
                cache_path = Path(cfg.dataset.get("hand_cache_dir", "cache/hand_features")) / f"{split_key}.parquet"
            return VideoFrameDatasetWithHand(hand_cache_path=cache_path, **kwargs)
        if extras_names_planned == ("vmae_future",):
            split_key = "train" if root == train_dir else "val"
            cache_path = cfg.dataset.get(f"vmae_cache_{split_key}")
            if cache_path is None:
                cache_path = (
                    Path(cfg.dataset.get("vmae_cache_dir", "cache/vmae_future"))
                    / f"{split_key}.parquet"
                )
            return VideoFrameDatasetWithVmaeCache(vmae_cache_path=cache_path, **kwargs)
        return VideoFrameDataset(**kwargs)

    if use_strong_aug:
        train_clip_transform = build_strong_clip_transform(
            image_size=input_image_size, use_imagenet_norm=use_imagenet_norm
        )
        train_dataset = _make_dataset(
            train_dir, train_samples,
            clip_transform=train_clip_transform, aux_frames=num_aux_frames,
        )
    else:
        train_dataset = _make_dataset(
            train_dir, train_samples,
            transform=train_transform, aux_frames=num_aux_frames,
        )
    val_dataset = _make_dataset(val_root_dir, val_samples, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=False,
        num_workers=int(cfg.training.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(cfg).to(device)
    # Per-class train sample counts: needed by balanced_ce (always) and by
    # focal with focal_alpha=='balanced'. Cheap (~one int per sample) so we
    # build it unconditionally and let the factory ignore it when unused.
    class_counts = [0] * int(cfg.model.num_classes)
    for _path, lbl in train_samples:
        class_counts[int(lbl)] += 1
    loss_fn = build_loss(cfg, class_counts=class_counts, device=device)

    amp_enabled = bool(cfg.training.get("amp", False)) and device.type == "cuda"
    weight_decay = float(cfg.training.get("weight_decay", 0.0))
    warmup_epochs = int(cfg.training.get("warmup_epochs", 0))
    grad_clip = float(cfg.training.get("grad_clip", 0.0))

    # Optimizer: AdamW (default, with optional LLRD), or SGD-momentum (TSM-ResNet recipe).
    optimizer_name = str(cfg.training.get("optimizer", "adamw")).lower()
    llrd = float(cfg.training.get("llrd", 0.0))
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(cfg.training.lr),
            momentum=float(cfg.training.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=bool(cfg.training.get("nesterov", False)),
        )
        print(f"[train] SGD optimizer (lr={cfg.training.lr}, momentum={cfg.training.get('momentum', 0.9)})")
    elif llrd > 0.0:
        head_lr_mult = float(cfg.training.get("head_lr_mult", 1.0))
        groups = build_llrd_param_groups(
            model,
            base_lr=float(cfg.training.lr),
            decay_rate=llrd,
            weight_decay=weight_decay,
            head_lr_mult=head_lr_mult,
        )
        optimizer = torch.optim.AdamW(groups)
        mult_str = f", head_lr_mult={head_lr_mult}" if head_lr_mult != 1.0 else ""
        print(f"[train] AdamW + LLRD (decay={llrd}{mult_str}): {len(groups)} param groups")
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg.training.lr),
            weight_decay=weight_decay,
        )

    total_steps = int(cfg.training.epochs) * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        remaining = max(1, total_steps - warmup_steps)
        progress = (step - warmup_steps) / remaining
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = GradScaler(device=device.type) if amp_enabled else None

    ema_decay = float(cfg.training.get("ema_decay", 0.0))
    ema = ModelEMA(model, decay=ema_decay, device=device) if ema_decay > 0 else None
    if ema is not None:
        print(f"[train] EMA enabled (decay={ema_decay})")

    best_val_accuracy = 0.0
    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    last_path = checkpoint_path.with_name(checkpoint_path.stem + "_last" + checkpoint_path.suffix)

    init_wandb(cfg, default_run_name=checkpoint_path.stem)

    # --- resume from last.pt if present and config matches ---
    cfg_hash = make_resume_hash(cfg)
    start_epoch = 0
    resume_enabled = bool(cfg.training.get("resume", True))
    if resume_enabled and last_path.exists():
        print(f"[train] found resume file: {last_path}")
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state.get("cfg_hash") != cfg_hash:
            raise RuntimeError(
                f"Resume aborted: config hash mismatch.\n"
                f"  saved:   {state.get('cfg_hash')}\n"
                f"  current: {cfg_hash}\n"
                f"To start fresh, either delete {last_path} or pass training.resume=false."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        if ema is not None and state.get("ema") is not None:
            ema.load_state_dict(state["ema"])
        start_epoch = int(state["epoch"])
        best_val_accuracy = float(state.get("best_val_accuracy", 0.0))
        if "rng" in state:
            restore_rng_state(state["rng"])
        print(f"[train] resuming from epoch {start_epoch + 1}/{cfg.training.epochs} (best so far {best_val_accuracy:.4f})")
    elif not resume_enabled and last_path.exists():
        print(f"[train] training.resume=false → ignoring {last_path}")

    mixup_alpha = float(cfg.training.get("mixup_alpha", 0.0))

    aux_weight = float(cfg.training.get("aux_weight", 0.0))
    # Dict-style aux weights (new style, used by models returning aux_loss dicts).
    # Read top-level cfg.aux_weights; cap each at 0.15 per project rule.
    aux_weights_dict: Optional[Dict[str, float]] = None
    raw_dict = cfg.get("aux_weights", None)
    if raw_dict is not None:
        aux_weights_dict = {}
        for k, v in raw_dict.items():
            w = float(v)
            if w > 0.15:
                print(f"[train] aux_weights.{k}={w} exceeds project cap 0.15; clamping.")
                w = 0.15
            aux_weights_dict[k] = w
    for epoch in range(start_epoch, int(cfg.training.epochs)):
        label = f"[{epoch + 1}/{cfg.training.epochs}]"
        train_loss, train_ce, train_aux, train_acc = train_one_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
            device,
            scheduler=scheduler,
            scaler=scaler,
            amp=amp_enabled,
            grad_clip=grad_clip,
            epoch_label=label,
            mixup_alpha=mixup_alpha,
            ema=ema,
            aux_weight=aux_weight,
            aux_weights_dict=aux_weights_dict,
        )
        eval_model = ema.module if ema is not None else model
        val_loss, val_acc = evaluate_epoch(
            eval_model, val_loader, loss_fn, device, amp=amp_enabled, epoch_label=label
        )

        aux_summary = f" aux {train_aux:.4f}" if train_aux > 0.0 else ""
        print(
            f"Epoch {epoch + 1}/{cfg.training.epochs} | "
            f"train loss {train_loss:.4f} (ce {train_ce:.4f}{aux_summary}) "
            f"acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )
        log_payload = {
            "train/loss": train_loss,
            "train/ce_loss": train_ce,
            "train/acc": train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch": epoch + 1,
        }
        if train_aux > 0.0:
            log_payload["train/aux_loss"] = train_aux
        wandb_log(
            log_payload,
            step=epoch + 1,
        )

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            payload: Dict[str, Any] = {
                "model_state_dict": (
                    ema.module.state_dict() if ema is not None else model.state_dict()
                ),
                "model_name": cfg.model.name,
                "num_classes": int(cfg.model.num_classes),
                "pretrained": use_imagenet_norm,
                "num_frames": int(cfg.dataset.num_frames),
                "val_accuracy": val_acc,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            if cfg.model.name == "cnn_lstm":
                payload["lstm_hidden_size"] = int(
                    cfg.model.get("lstm_hidden_size", 512)
                )

            atomic_torch_save(payload, checkpoint_path)
            print(
                f"  Saved new best model to {checkpoint_path} (val acc={val_acc:.4f})"
            )

        # Per-epoch resumable snapshot (full state, atomic, overwritten).
        atomic_torch_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "ema": ema.state_dict() if ema is not None else None,
                "epoch": epoch + 1,
                "cfg_hash": cfg_hash,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "rng": capture_rng_state(),
                "best_val_accuracy": best_val_accuracy,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
            },
            last_path,
        )

    print(f"Done. Best validation accuracy: {best_val_accuracy:.4f}")
    wandb_log({"val/best_acc": best_val_accuracy})
    finish_wandb()


if __name__ == "__main__":
    main()
