"""Greedy forward selection over available base-model caches.

Starts from the single best model (by individual val accuracy on the cache),
then iteratively adds the model that yields the largest CV improvement when
plugged into the stacker. Stops when no remaining addition improves CV by
at least min_gain.

Run from the repo root::

    python src/stacking/forward_select.py \
        stacking.cache_dir=stacking_cache \
        stacking.base_models='[a_val.npz,b_val.npz,c_val.npz,d_val.npz,e_val.npz]' \
        stacking.out_path=stacking_cache/stacker_fwd.joblib \
        stacking.feature_mode=concat_probs

Optional overrides:
    stacking.min_gain=0.001   # stop when no addition beats this CV gain
    stacking.C=auto           # sweep C on the selected subset's final fit
    stacking.feature_mode=auto  # let the final fit pick the best mode

The greedy selection itself runs with a fixed feature_mode and C (auto is NOT
applied per-step — it would be O(steps * modes * C-values) which is wasteful).
Auto applies only to the FINAL refit on the chosen subset.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Any, Dict, List, Optional, Tuple

import hydra
import joblib
import numpy as np
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

from stacking.fit_stacker import (
    ALL_FEATURE_MODES,
    CV_SEED,
    C_SWEEP,
    _build_features,
    _cv_eval,
    _fit_multinomial,
    _fit_per_class,
    _load_cache,
    _select_C,
    _select_feature_mode,
)


def _resolve_under_launch_dir(p_str: str) -> Path:
    p = Path(p_str)
    if not p.is_absolute():
        p = Path(get_original_cwd()) / p
    return p


def _individual_val_acc(probs: np.ndarray, labels: np.ndarray) -> float:
    return float((probs.argmax(axis=1) == labels).mean())


def _greedy_select(
    caches: List[Dict[str, Any]],
    names: List[str],
    feature_mode: str,
    C: float,
    class_weight,
    min_gain: float,
) -> Tuple[List[int], List[float]]:
    """Returns (selected_indices_in_input_order, cv_history_per_step)."""
    M = len(caches)
    y = caches[0]["labels"]
    num_classes = int(caches[0]["class_order"].shape[0])

    individual_acc = [_individual_val_acc(c["probs"], y) for c in caches]
    seed_idx = int(np.argmax(individual_acc))
    selected = [seed_idx]

    print(f"\nStep 0 (seed): best individual is {names[seed_idx]}  acc={individual_acc[seed_idx]:.4f}")
    print("  (CV with a single model = its individual accuracy; no stacker yet.)")
    cv_history = [individual_acc[seed_idx]]

    while len(selected) < M:
        candidates = [i for i in range(M) if i not in selected]
        step_results: List[Tuple[int, float]] = []

        for cand in candidates:
            trial = selected + [cand]
            prob_stack = np.stack([caches[i]["probs"] for i in trial], axis=1)
            cv_acc, _, _, _, _ = _cv_eval(
                prob_stack, y, num_classes, feature_mode, C, class_weight
            )
            step_results.append((cand, cv_acc))

        step_results.sort(key=lambda x: -x[1])
        best_cand, best_cv = step_results[0]
        gain = best_cv - cv_history[-1]
        step_num = len(selected)
        print(f"\nStep {step_num}: candidates ranked by CV:")
        for cand, cv in step_results[:5]:
            marker = "  *" if cand == best_cand else ""
            print(f"  + {names[cand]:<48}  cv={cv:.4f}  gain={cv - cv_history[-1]:+.4f}{marker}")
        if len(step_results) > 5:
            print(f"  (+{len(step_results) - 5} more)")

        if gain < min_gain:
            print(
                f"  -> no remaining model improves CV by >= {min_gain:.4f}; stopping. "
                f"(best candidate gain was {gain:+.4f})"
            )
            break

        selected.append(best_cand)
        cv_history.append(best_cv)
        print(f"  -> added {names[best_cand]} (CV {cv_history[-2]:.4f} -> {best_cv:.4f}, +{gain:.4f})")

    return selected, cv_history


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    cache_dir = _resolve_under_launch_dir(str(cfg.stacking.cache_dir))
    base_models = list(cfg.stacking.base_models)
    if len(base_models) < 2:
        raise SystemExit(f"forward_select needs >= 2 candidate caches; got {base_models}.")

    cache_paths: List[Path] = []
    for name in base_models:
        p = Path(name)
        if not p.is_absolute():
            p = cache_dir / p
        if not p.is_file():
            raise SystemExit(f"Cache not found: {p}")
        cache_paths.append(p)
    caches = [_load_cache(p) for p in cache_paths]
    names = [p.name for p in cache_paths]

    # ---------- alignment checks ----------
    ref_ids = caches[0]["video_ids"]
    ref_co = caches[0]["class_order"]
    for i, c in enumerate(caches[1:], start=1):
        if not np.array_equal(c["video_ids"], ref_ids):
            raise SystemExit(f"video_ids mismatch: {cache_paths[0]} vs {cache_paths[i]}")
        if not np.array_equal(c["class_order"], ref_co):
            raise SystemExit(f"class_order mismatch: {cache_paths[0]} vs {cache_paths[i]}")
    for i, c in enumerate(caches):
        if c["labels"] is None:
            raise SystemExit(f"{cache_paths[i]} has no 'labels' — need val caches.")
    y_ref = caches[0]["labels"]
    for i, c in enumerate(caches[1:], start=1):
        if not np.array_equal(c["labels"], y_ref):
            raise SystemExit(f"labels mismatch: {cache_paths[0]} vs {cache_paths[i]}")

    # ---------- greedy selection ----------
    # Use a fixed feature_mode/C for the per-step ranking (auto is reserved for the final fit).
    sel_feature_mode = str(cfg.stacking.get("select_feature_mode", "concat_probs"))
    sel_C = float(cfg.stacking.get("select_C", 1.0))
    cw_cfg = cfg.stacking.get("class_weight", None)
    cw = None if cw_cfg in (None, "null", "None", "") else cw_cfg
    min_gain = float(cfg.stacking.get("min_gain", 0.001))

    print(f"Greedy forward selection over {len(caches)} candidate caches.")
    print(f"  selection feature_mode={sel_feature_mode}  C={sel_C}  min_gain={min_gain}")
    for n in names:
        print(f"  - {n}")

    selected, cv_history = _greedy_select(
        caches, names, sel_feature_mode, sel_C, cw, min_gain
    )

    print("\n" + "=" * 64)
    print(f"Selected {len(selected)} models (in selection order):")
    for step, idx in enumerate(selected):
        print(f"  {step + 1}. {names[idx]}   (cv after add = {cv_history[step]:.4f})")
    print("=" * 64)

    # ---------- final refit (with optional auto) ----------
    raw_mode = str(cfg.stacking.feature_mode)
    raw_C = cfg.stacking.get("C", 1.0)
    sel_caches = [caches[i] for i in selected]
    sel_names = [names[i] for i in selected]
    sel_prob_stack = np.stack([c["probs"] for c in sel_caches], axis=1)
    num_classes = int(sel_caches[0]["class_order"].shape[0])

    print("\nFinal refit on the selected subset:")
    feature_mode_scores: Optional[Dict[str, float]] = None
    C_scores: Optional[Dict[float, float]] = None
    final_mode = raw_mode if raw_mode != "auto" else None
    if raw_mode == "auto":
        proxy_C = 1.0 if str(raw_C) == "auto" else float(raw_C)
        final_mode, feature_mode_scores = _select_feature_mode(
            sel_prob_stack, y_ref, num_classes, proxy_C, cw
        )
    if str(raw_C) == "auto":
        final_C, C_scores = _select_C(sel_prob_stack, y_ref, num_classes, final_mode, cw)
    else:
        final_C = float(raw_C)

    cv_acc, base_acc, *_ = _cv_eval(
        sel_prob_stack, y_ref, num_classes, final_mode, final_C, cw
    )
    print(f"\nFinal: feature_mode={final_mode}  C={final_C}  CV={cv_acc:.4f}  baseline={base_acc:.4f}")

    if final_mode == "per_class":
        final_model = _fit_per_class(sel_prob_stack, y_ref, num_classes, final_C, cw)
    else:
        X_full = _build_features(sel_prob_stack, final_mode)
        final_model = _fit_multinomial(X_full, y_ref, final_C, cw)

    out_path = _resolve_under_launch_dir(str(cfg.stacking.out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "sklearn_model": final_model,
        "feature_mode": final_mode,
        "base_model_files": sel_names,
        "class_order": ref_co,
        "num_classes": num_classes,
        "num_models": len(sel_caches),
        "C": final_C,
        "class_weight": cw,
        "cv_accuracy": cv_acc,
        "baseline_accuracy": base_acc,
        "cv_seed": CV_SEED,
        "feature_mode_sweep": feature_mode_scores,
        "C_sweep": C_scores,
        "forward_select_history": cv_history,
        "forward_select_candidates": names,
        "forward_select_min_gain": min_gain,
    }
    joblib.dump(payload, out_path)
    print(f"\nSaved forward-selected stacker: {out_path}")


if __name__ == "__main__":
    main()
