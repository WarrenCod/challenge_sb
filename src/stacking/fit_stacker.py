"""Fit a logistic regression stacker on cached val predictions from N models.

Reads cached softmax outputs from src/stacking/cache_predictions.py (val split,
labels included), constructs features from them, evaluates via 5-fold
stratified CV against the simple-average baseline, then refits on the full val
set and persists the model via joblib.

Run from the repo root::

    python src/stacking/fit_stacker.py \
        stacking.cache_dir=stacking_cache \
        stacking.base_models='[best_vjepa2_l_256_probe_val.npz,best_vjepa2_anticipator_val.npz,best_vjepa2_static_specialist_val.npz]' \
        stacking.out_path=stacking_cache/stacker.joblib \
        stacking.feature_mode=concat_probs

Feature modes (stacking.feature_mode):
    concat_probs:               (N, M * C) — raw softmax concatenated
    concat_logits:              (N, M * C) — log(probs + 1e-9), often more linear
    interaction:                (N, (M + C(M,2)) * C) — concat_probs + pair products of softmax
    concat_logits_interaction:  (N, (M + C(M,2)) * C) — concat_logits + pair products
    per_class:                  one binary OvR LR per class; class c sees (N, M)
    auto:                       sweep {concat_probs, concat_logits, interaction,
                                concat_logits_interaction} via 5-fold CV; pick best.

Regularization (stacking.C):
    float:  fixed C
    auto:   sweep C in {0.1, 0.3, 1.0, 3.0, 10.0} under the chosen feature_mode;
            pick best CV.

The persisted .joblib carries enough metadata for predict_stacker.py to refuse
mis-ordered test caches: base_model_files, class_order, feature_mode, C,
cv_seed, num_models.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Any, Dict, List, Optional, Tuple, Union

import hydra
import joblib
import numpy as np
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, ListConfig
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

# Sweep grids for auto-tuning.
ALL_FEATURE_MODES = ("concat_probs", "concat_logits", "interaction", "concat_logits_interaction")
C_SWEEP = (0.1, 0.3, 1.0, 3.0, 10.0)
CV_SEED = 0


def _resolve_under_launch_dir(p_str: str) -> Path:
    p = Path(p_str)
    if not p.is_absolute():
        p = Path(get_original_cwd()) / p
    return p


def _load_cache(p: Path) -> Dict[str, Any]:
    data = np.load(p, allow_pickle=False)
    out = {
        "probs": data["probs"].astype(np.float64),
        "video_ids": data["video_ids"],
        "class_order": data["class_order"],
        "labels": data["labels"] if "labels" in data.files else None,
        "config_hash": (
            str(data["config_hash"].item())
            if data["config_hash"].dtype.kind == "U"
            else ""
        ),
    }
    return out


def _pair_products(prob_stack: np.ndarray) -> np.ndarray:
    """For each unordered pair (i, j) with i < j, return element-wise products.

    Returns (N, num_pairs * C). Pairs are emitted in lexicographic order
    (combinations(range(M), 2)) — predict_stacker.py asserts the same.
    """
    N, M, C = prob_stack.shape
    pairs = list(combinations(range(M), 2))
    if not pairs:
        return np.zeros((N, 0), dtype=prob_stack.dtype)
    out = np.empty((N, len(pairs), C), dtype=prob_stack.dtype)
    for k, (i, j) in enumerate(pairs):
        out[:, k] = prob_stack[:, i] * prob_stack[:, j]
    return out.reshape(N, len(pairs) * C)


def _build_features(prob_stack: np.ndarray, mode: str) -> np.ndarray:
    """prob_stack: (N, M, C). Returns concatenated feature matrix for non-
    per_class modes; returns prob_stack unchanged for per_class."""
    N, M, C = prob_stack.shape
    if mode == "concat_probs":
        return prob_stack.reshape(N, M * C)
    if mode == "concat_logits":
        return np.log(prob_stack + 1e-9).reshape(N, M * C)
    if mode == "interaction":
        base = prob_stack.reshape(N, M * C)
        return np.concatenate([base, _pair_products(prob_stack)], axis=1)
    if mode == "concat_logits_interaction":
        base = np.log(prob_stack + 1e-9).reshape(N, M * C)
        return np.concatenate([base, _pair_products(prob_stack)], axis=1)
    if mode == "per_class":
        return prob_stack
    raise ValueError(f"Unknown stacking.feature_mode {mode!r}")


def _fit_multinomial(
    X: np.ndarray, y: np.ndarray, C: float, class_weight
) -> LogisticRegression:
    return LogisticRegression(
        max_iter=1000,
        C=C,
        solver="lbfgs",
        multi_class="multinomial",
        class_weight=class_weight,
        n_jobs=1,
    ).fit(X, y)


def _fit_per_class(
    prob_stack: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    C: float,
    class_weight,
) -> List[Optional[LogisticRegression]]:
    """One binary LR per class. Returns list[num_classes] with None for absent classes."""
    models: List[Optional[LogisticRegression]] = []
    for c in range(num_classes):
        yc = (y == c).astype(np.int64)
        if yc.sum() == 0:
            models.append(None)
            continue
        Xc = prob_stack[:, :, c]
        models.append(
            LogisticRegression(
                max_iter=1000,
                C=C,
                solver="lbfgs",
                class_weight=class_weight,
                n_jobs=1,
            ).fit(Xc, yc)
        )
    return models


def _predict_per_class(
    models: List[Optional[LogisticRegression]], prob_stack: np.ndarray
) -> np.ndarray:
    N = prob_stack.shape[0]
    C = len(models)
    out = np.full((N, C), -np.inf, dtype=np.float64)
    for c, m in enumerate(models):
        if m is None:
            continue
        out[:, c] = m.predict_proba(prob_stack[:, :, c])[:, 1]
    return out


def _multinomial_predict(
    model: LogisticRegression, X: np.ndarray, num_classes: int
) -> Tuple[np.ndarray, np.ndarray]:
    proba = model.predict_proba(X)
    if not np.array_equal(model.classes_, np.arange(num_classes)):
        full = np.zeros((proba.shape[0], num_classes), dtype=np.float64)
        full[:, model.classes_] = proba
        proba = full
    return proba, proba.argmax(axis=1)


def _cv_eval(
    prob_stack: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    feature_mode: str,
    C: float,
    class_weight,
    seed: int = CV_SEED,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """5-fold stratified CV. Returns (cv_acc, baseline_acc, pc_total, pc_stacker, pc_baseline)."""
    N = len(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_stacker: List[float] = []
    fold_baseline: List[float] = []
    pc_total = np.zeros(num_classes, dtype=np.int64)
    pc_stacker = np.zeros(num_classes, dtype=np.int64)
    pc_baseline = np.zeros(num_classes, dtype=np.int64)

    for tr_idx, va_idx in skf.split(np.arange(N), y):
        if feature_mode == "per_class":
            models = _fit_per_class(prob_stack[tr_idx], y[tr_idx], num_classes, C, class_weight)
            scores = _predict_per_class(models, prob_stack[va_idx])
            preds = scores.argmax(axis=1)
        else:
            X_tr = _build_features(prob_stack[tr_idx], feature_mode)
            X_va = _build_features(prob_stack[va_idx], feature_mode)
            lr = _fit_multinomial(X_tr, y[tr_idx], C, class_weight)
            _, preds = _multinomial_predict(lr, X_va, num_classes)

        baseline_preds = prob_stack[va_idx].mean(axis=1).argmax(axis=1)
        fold_stacker.append(float((preds == y[va_idx]).mean()))
        fold_baseline.append(float((baseline_preds == y[va_idx]).mean()))
        for c in range(num_classes):
            mask = y[va_idx] == c
            n_c = int(mask.sum())
            if n_c == 0:
                continue
            pc_total[c] += n_c
            pc_stacker[c] += int(((preds == c) & mask).sum())
            pc_baseline[c] += int(((baseline_preds == c) & mask).sum())

    return (
        float(np.mean(fold_stacker)),
        float(np.mean(fold_baseline)),
        pc_total,
        pc_stacker,
        pc_baseline,
    )


def _select_feature_mode(
    prob_stack: np.ndarray, y: np.ndarray, num_classes: int, C: float, class_weight
) -> Tuple[str, Dict[str, float]]:
    """Sweep all 4 multinomial modes; pick the highest CV. Returns (winner, all_scores)."""
    scores: Dict[str, float] = {}
    print("\nfeature_mode=auto: sweeping all 4 multinomial modes (5-fold CV)...")
    for m in ALL_FEATURE_MODES:
        cv, _, _, _, _ = _cv_eval(prob_stack, y, num_classes, m, C, class_weight)
        scores[m] = cv
        print(f"  {m:<28}  cv={cv:.4f}")
    winner = max(scores, key=lambda k: scores[k])
    print(f"  -> picked feature_mode={winner} (cv={scores[winner]:.4f})")
    return winner, scores


def _select_C(
    prob_stack: np.ndarray, y: np.ndarray, num_classes: int, feature_mode: str, class_weight
) -> Tuple[float, Dict[float, float]]:
    """Sweep C in C_SWEEP under the given feature_mode; pick best."""
    scores: Dict[float, float] = {}
    print(f"\nC=auto: sweeping {list(C_SWEEP)} under feature_mode={feature_mode}...")
    for C in C_SWEEP:
        cv, _, _, _, _ = _cv_eval(prob_stack, y, num_classes, feature_mode, float(C), class_weight)
        scores[C] = cv
        print(f"  C={C:>5}  cv={cv:.4f}")
    winner = max(scores, key=lambda k: scores[k])
    print(f"  -> picked C={winner} (cv={scores[winner]:.4f})")
    return winner, scores


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    cache_dir = _resolve_under_launch_dir(str(cfg.stacking.cache_dir))
    base_models = list(cfg.stacking.base_models)
    if len(base_models) < 2:
        raise SystemExit(
            f"Stacker needs >= 2 base models; got {base_models}. "
            "Pass stacking.base_models='[a_val.npz,b_val.npz,...]'."
        )

    cache_paths = []
    for name in base_models:
        p = Path(name)
        if not p.is_absolute():
            p = cache_dir / p
        if not p.is_file():
            raise SystemExit(f"Cache not found: {p}")
        cache_paths.append(p)
    caches = [_load_cache(p) for p in cache_paths]

    # ---------- alignment / safety checks ----------
    ref_ids = caches[0]["video_ids"]
    for i, c in enumerate(caches[1:], start=1):
        if not np.array_equal(c["video_ids"], ref_ids):
            raise SystemExit(
                f"video_ids mismatch between {cache_paths[0]} and {cache_paths[i]}. "
                "Re-cache them with the same split and (if any) test_manifest."
            )
    ref_co = caches[0]["class_order"]
    for i, c in enumerate(caches[1:], start=1):
        if not np.array_equal(c["class_order"], ref_co):
            raise SystemExit(
                f"class_order mismatch between {cache_paths[0]} and {cache_paths[i]}. "
                "Stacking misaligned class indices would silently corrupt predictions — refusing."
            )
    for i, c in enumerate(caches):
        if c["labels"] is None:
            raise SystemExit(
                f"{cache_paths[i]} has no 'labels' field — fit_stacker needs "
                "val caches (stacking.split=val). Use predict_stacker.py for test caches."
            )
    y = caches[0]["labels"]
    for i, c in enumerate(caches[1:], start=1):
        if not np.array_equal(c["labels"], y):
            raise SystemExit(
                f"labels mismatch between {cache_paths[0]} and {cache_paths[i]} — "
                "caches must be from the same val split."
            )

    num_classes = int(ref_co.shape[0])
    M = len(caches)
    N = len(y)
    prob_stack = np.stack([c["probs"] for c in caches], axis=1)  # (N, M, C)
    print(f"Stacking {M} models on {N} val samples, {num_classes} classes.")
    for p, c in zip(cache_paths, caches):
        print(f"  - {p.name}  cfg_hash={c['config_hash']}")

    raw_mode = str(cfg.stacking.feature_mode)
    raw_C = cfg.stacking.get("C", 1.0)
    cw_cfg = cfg.stacking.get("class_weight", None)
    cw = None if cw_cfg in (None, "null", "None", "") else cw_cfg

    # ---------- auto-select feature_mode and/or C ----------
    feature_mode_scores: Optional[Dict[str, float]] = None
    C_scores: Optional[Dict[float, float]] = None

    feature_mode = raw_mode
    if raw_mode == "auto":
        # Use C=1.0 as the proxy when picking feature_mode (avoids combinatorial sweep).
        proxy_C = 1.0 if str(raw_C) == "auto" else float(raw_C)
        feature_mode, feature_mode_scores = _select_feature_mode(
            prob_stack, y, num_classes, proxy_C, cw
        )

    if str(raw_C) == "auto":
        if feature_mode == "per_class":
            print("\nNote: C=auto with per_class is per-binary-LR; using default sweep on the multinomial proxy.")
        Cval, C_scores = _select_C(prob_stack, y, num_classes, feature_mode, cw)
    else:
        Cval = float(raw_C)

    feature_dim_msg = ""
    if feature_mode == "interaction":
        feature_dim_msg = f" (feature_dim={M * num_classes + (M * (M - 1) // 2) * num_classes})"
    elif feature_mode == "concat_logits_interaction":
        feature_dim_msg = f" (feature_dim={M * num_classes + (M * (M - 1) // 2) * num_classes})"
    print(
        f"\n5-fold stratified CV (feature_mode={feature_mode}{feature_dim_msg}, "
        f"C={Cval}, class_weight={cw}, cv_seed={CV_SEED})..."
    )

    cv_acc, base_acc, pc_total, pc_stacker, pc_baseline = _cv_eval(
        prob_stack, y, num_classes, feature_mode, Cval, cw
    )

    # Re-run fold-by-fold print with the final settings.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.arange(N), y), start=1):
        if feature_mode == "per_class":
            models = _fit_per_class(prob_stack[tr_idx], y[tr_idx], num_classes, Cval, cw)
            scores = _predict_per_class(models, prob_stack[va_idx])
            preds = scores.argmax(axis=1)
        else:
            X_tr = _build_features(prob_stack[tr_idx], feature_mode)
            X_va = _build_features(prob_stack[va_idx], feature_mode)
            lr = _fit_multinomial(X_tr, y[tr_idx], Cval, cw)
            _, preds = _multinomial_predict(lr, X_va, num_classes)
        baseline_preds = prob_stack[va_idx].mean(axis=1).argmax(axis=1)
        acc_s = float((preds == y[va_idx]).mean())
        acc_b = float((baseline_preds == y[va_idx]).mean())
        print(
            f"  fold {fold}: stacker={acc_s:.4f}  avg-baseline={acc_b:.4f}  "
            f"delta={acc_s - acc_b:+.4f}"
        )

    print(
        f"\nCV mean: stacker={cv_acc:.4f}  avg-baseline={base_acc:.4f}  "
        f"delta={cv_acc - base_acc:+.4f}"
    )
    if cv_acc < base_acc:
        print(
            "WARNING: stacker CV accuracy is BELOW the simple-average baseline. "
            "The meta-classifier is overfitting val noise. Try feature_mode=auto "
            "+ C=auto, or stacking.class_weight=balanced."
        )

    # ---------- per-class diff table ----------
    print("\nPer-class accuracy (over the 5 CV folds), sorted by stacker-baseline gain:")
    rows: List[Tuple[int, int, float, float, float]] = []
    for c in range(num_classes):
        if pc_total[c] == 0:
            continue
        s = pc_stacker[c] / pc_total[c]
        b = pc_baseline[c] / pc_total[c]
        rows.append((c, int(pc_total[c]), s, b, s - b))
    rows.sort(key=lambda x: -x[4])
    print(f"  {'cls':>3} {'n':>5}  {'stacker':>8} {'avg':>8}  {'delta':>9}")
    for c, n_c, s, b, d in rows:
        marker = "  *" if abs(d) > 0.05 else ""
        print(f"  [{c:>2}] {n_c:>5}  {s:>8.3f} {b:>8.3f}  {d:>+9.4f}{marker}")

    # ---------- final fit on full val ----------
    print("\nRefitting on full val set for the persisted stacker...")
    if feature_mode == "per_class":
        final_model: Union[LogisticRegression, List[Optional[LogisticRegression]]] = (
            _fit_per_class(prob_stack, y, num_classes, Cval, cw)
        )
    else:
        X_full = _build_features(prob_stack, feature_mode)
        final_model = _fit_multinomial(X_full, y, Cval, cw)
        n_features = X_full.shape[1]
        if n_features > 2000:
            print(
                f"WARNING: feature_dim={n_features} is large for {N} samples. "
                "Consider increasing C regularization or dropping a model."
            )

    # ---------- persist ----------
    out_path = _resolve_under_launch_dir(str(cfg.stacking.out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "sklearn_model": final_model,
        "feature_mode": feature_mode,
        "base_model_files": [Path(n).name for n in base_models],
        "class_order": ref_co,
        "num_classes": num_classes,
        "num_models": M,
        "C": Cval,
        "class_weight": cw,
        "cv_accuracy": cv_acc,
        "baseline_accuracy": base_acc,
        "cv_seed": CV_SEED,
        # Sweep results (None if not autoselected) for reproducibility & inspection.
        "feature_mode_sweep": feature_mode_scores,
        "C_sweep": C_scores,
    }
    joblib.dump(payload, out_path)
    print(f"\nSaved stacker: {out_path}")
    print(
        f"  feature_mode={feature_mode}  C={Cval}  num_models={M}  "
        f"num_classes={num_classes}  cv_acc={cv_acc:.4f}  baseline_acc={base_acc:.4f}"
    )


if __name__ == "__main__":
    main()
