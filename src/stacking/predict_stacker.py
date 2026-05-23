"""Apply a fitted stacker to cached test predictions; write a Kaggle submission.

Reads the stacker .joblib from fit_stacker.py, loads N test caches (one per
base model), runs predict_proba in the saved feature_mode, and writes:
  - dataset.submission_output (.csv) — video_name,predicted_class
  - <submission>.npz                  — stacker's full softmax for re-ensembling

Run from the repo root::

    python src/stacking/predict_stacker.py \
        stacking.stacker_path=stacking_cache/stacker.joblib \
        stacking.cache_dir=stacking_cache \
        stacking.base_models='[best_vjepa2_l_256_probe_test.npz,best_vjepa2_anticipator_test.npz,best_vjepa2_static_specialist_test.npz]' \
        dataset.submission_output=submissions/stacked.csv

The order of stacking.base_models MUST match the order used at fit time
(except for the _val.npz / _test.npz suffix). The script hard-fails on
mis-order or class_order mismatch — silently misaligning class indices is
the single worst bug in stacking. Feature_mode (including interaction
modes) is read from the .joblib; pair ordering is guaranteed identical
across fit and predict via the combinations(range(M), 2) contract.
"""

from __future__ import annotations

import csv
import sys
from itertools import combinations
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Dict, List, Optional

import hydra
import joblib
import numpy as np
from hydra.utils import get_original_cwd
from omegaconf import DictConfig
from sklearn.linear_model import LogisticRegression


def _resolve_under_launch_dir(p_str: str) -> Path:
    p = Path(p_str)
    if not p.is_absolute():
        p = Path(get_original_cwd()) / p
    return p


def _load_cache(p: Path) -> Dict[str, np.ndarray]:
    data = np.load(p, allow_pickle=False)
    return {
        "probs": data["probs"].astype(np.float64),
        "video_ids": data["video_ids"],
        "class_order": data["class_order"],
    }


def _base_stem(name: str) -> str:
    """Stem ignoring _val.npz / _test.npz so fit-time order checks against test caches."""
    n = Path(name).name
    for suf in ("_val.npz", "_test.npz"):
        if n.endswith(suf):
            return n[: -len(suf)]
    return n.rsplit(".", 1)[0]


def _pair_products(prob_stack: np.ndarray) -> np.ndarray:
    """Same pair ordering as fit_stacker._pair_products — combinations(range(M), 2)."""
    N, M, C = prob_stack.shape
    pairs = list(combinations(range(M), 2))
    if not pairs:
        return np.zeros((N, 0), dtype=prob_stack.dtype)
    out = np.empty((N, len(pairs), C), dtype=prob_stack.dtype)
    for k, (i, j) in enumerate(pairs):
        out[:, k] = prob_stack[:, i] * prob_stack[:, j]
    return out.reshape(N, len(pairs) * C)


def _build_features(prob_stack: np.ndarray, mode: str) -> np.ndarray:
    """Mirror of fit_stacker._build_features."""
    N, M, C = prob_stack.shape
    if mode == "concat_probs":
        return prob_stack.reshape(N, M * C)
    if mode == "concat_logits":
        return np.log(prob_stack + 1e-9).reshape(N, M * C)
    if mode == "interaction":
        return np.concatenate([prob_stack.reshape(N, M * C), _pair_products(prob_stack)], axis=1)
    if mode == "concat_logits_interaction":
        return np.concatenate(
            [np.log(prob_stack + 1e-9).reshape(N, M * C), _pair_products(prob_stack)], axis=1
        )
    if mode == "per_class":
        return prob_stack
    raise ValueError(f"Unknown feature_mode {mode!r}")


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


def _multinomial_predict_proba(
    model: LogisticRegression, X: np.ndarray, num_classes: int
) -> np.ndarray:
    proba = model.predict_proba(X)
    if not np.array_equal(model.classes_, np.arange(num_classes)):
        full = np.zeros((proba.shape[0], num_classes), dtype=np.float64)
        full[:, model.classes_] = proba
        proba = full
    return proba


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    stacker_path = _resolve_under_launch_dir(str(cfg.stacking.stacker_path))
    if not stacker_path.is_file():
        raise SystemExit(f"Stacker not found: {stacker_path}")
    payload = joblib.load(stacker_path)

    cache_dir = _resolve_under_launch_dir(str(cfg.stacking.cache_dir))
    supplied = list(cfg.stacking.base_models)
    if len(supplied) != int(payload["num_models"]):
        raise SystemExit(
            f"Stacker was fit with {payload['num_models']} models; got {len(supplied)} test caches."
        )

    saved_files = list(payload["base_model_files"])
    for i, (saved, supp) in enumerate(zip(saved_files, supplied)):
        if _base_stem(saved) != _base_stem(supp):
            raise SystemExit(
                f"Test cache position {i}: stacker was fit with {saved!r} but you supplied "
                f"{supp!r}. Stacker columns are positional — mismatched order would silently "
                "misalign class indices."
            )

    cache_paths: List[Path] = []
    for name in supplied:
        p = Path(name)
        if not p.is_absolute():
            p = cache_dir / p
        if not p.is_file():
            raise SystemExit(f"Test cache not found: {p}")
        cache_paths.append(p)

    caches = [_load_cache(p) for p in cache_paths]

    ref_ids = caches[0]["video_ids"]
    for i, c in enumerate(caches[1:], start=1):
        if not np.array_equal(c["video_ids"], ref_ids):
            raise SystemExit(
                f"video_ids mismatch between {cache_paths[0]} and {cache_paths[i]}. "
                "Re-cache them against the same test split / manifest."
            )
    ref_co = caches[0]["class_order"]
    if not np.array_equal(ref_co, payload["class_order"]):
        raise SystemExit(
            "class_order in test caches differs from stacker's class_order — refusing."
        )
    for i, c in enumerate(caches[1:], start=1):
        if not np.array_equal(c["class_order"], ref_co):
            raise SystemExit(
                f"class_order mismatch between {cache_paths[0]} and {cache_paths[i]}."
            )

    num_classes = int(ref_co.shape[0])
    M = len(caches)
    N = ref_ids.shape[0]
    mode = payload["feature_mode"]
    print(f"Stacking {M} test caches: N={N} clips, num_classes={num_classes}, feature_mode={mode}")
    for p in cache_paths:
        print(f"  - {p.name}")

    prob_stack = np.stack([c["probs"] for c in caches], axis=1)  # (N, M, C)
    model = payload["sklearn_model"]

    if mode == "per_class":
        proba = _predict_per_class(model, prob_stack)
        safe = np.where(np.isneginf(proba), 0.0, proba)
        row_sums = safe.sum(axis=1, keepdims=True)
        row_sums[row_sums <= 0] = 1.0
        proba = safe / row_sums
    else:
        X = _build_features(prob_stack, mode)
        proba = _multinomial_predict_proba(model, X, num_classes)

    preds = proba.argmax(axis=1)
    final_class = ref_co[preds]

    out_csv = _resolve_under_launch_dir(str(cfg.dataset.submission_output))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting submission CSV: {out_csv}")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        for vid, c in zip(ref_ids, final_class):
            w.writerow([str(vid), int(c)])
    print(f"Wrote {len(preds)} rows to {out_csv}")

    npz_path = out_csv.with_suffix(".npz")
    np.savez_compressed(
        npz_path,
        probs=proba.astype(np.float32),
        video_ids=np.array(ref_ids, dtype="U64"),
        class_order=ref_co,
    )
    print(f"Wrote stacker softmax: {npz_path}  shape={proba.shape}")


if __name__ == "__main__":
    main()
