"""Leave-one-out CV ablation: does dropping any single base model help?

Stand-alone (no Hydra) — loads cached val .npz files directly. Use after
re-caching to decide whether to keep all N models in the stack or drop one.

Usage from repo root::

    python src/stacking/loo_ablation.py
"""

from __future__ import annotations

import os
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


CACHE_DIR = "/Data/challenge_sb/challenge_sb/stacking_cache"
MODELS = [
    "best_vjepa2_l_256_probe_val.npz",
    "best_vjepa2_anticipator_val.npz",
    "best_vjepa2_static_specialist_val.npz",
    "vjepa2_focal_specialist_val.npz",
]
C = 1.0
N_SPLITS = 5
SEED = 42


def load_caches():
    loaded = {}
    for m in MODELS:
        d = np.load(os.path.join(CACHE_DIR, m), allow_pickle=False)
        loaded[m] = {"probs": d["probs"], "labels": d["labels"], "video_ids": d["video_ids"]}
    ref_ids = loaded[MODELS[0]]["video_ids"]
    ref_lab = loaded[MODELS[0]]["labels"]
    for m in MODELS[1:]:
        assert (loaded[m]["video_ids"] == ref_ids).all(), f"video_ids mismatch in {m}"
        assert (loaded[m]["labels"] == ref_lab).all(), f"labels mismatch in {m}"
    return loaded, ref_lab


def cv_eval(subset, loaded, labels):
    probs = [loaded[m]["probs"] for m in subset]
    X = np.concatenate(probs, axis=1)  # concat_probs feature mode
    avg = np.mean(probs, axis=0)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    stack_accs, avg_accs = [], []
    for tr, te in skf.split(X, labels):
        m = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", n_jobs=-1).fit(X[tr], labels[tr])
        stack_accs.append((m.predict(X[te]) == labels[te]).mean())
        avg_accs.append((avg[te].argmax(1) == labels[te]).mean())
    return float(np.mean(stack_accs)), float(np.mean(avg_accs))


def short(name: str) -> str:
    return name.replace("best_vjepa2_", "").replace("vjepa2_", "").replace("_val.npz", "")


def main():
    loaded, labels = load_caches()
    print(f"Loaded {len(MODELS)} caches, {len(labels)} val samples\n")

    print(f"{'subset':50s}  {'stack':>7}  {'avg':>7}  {'delta':>8}")
    print("-" * 80)
    # Full N
    s, a = cv_eval(MODELS, loaded, labels)
    print(f"{'FULL (' + str(len(MODELS)) + ')':50s}  {s:.4f}  {a:.4f}  {s-a:+.4f}")
    full_stack = s

    # LOO
    loo_results = []
    for drop in MODELS:
        sub = [m for m in MODELS if m != drop]
        s, a = cv_eval(sub, loaded, labels)
        loo_results.append((drop, s, a))
        label = f"drop {short(drop)} ({len(sub)})"
        marker = "  ***" if s > full_stack else ""
        print(f"{label:50s}  {s:.4f}  {a:.4f}  {s-a:+.4f}{marker}")

    # Also try pairs (drop 2 of 4) for completeness
    print()
    print(f"Drop-2 combinations (top stacker CV):")
    print(f"{'subset':50s}  {'stack':>7}  {'avg':>7}  {'delta':>8}")
    print("-" * 80)
    pair_results = []
    for drop_pair in combinations(MODELS, 2):
        sub = [m for m in MODELS if m not in drop_pair]
        s, a = cv_eval(sub, loaded, labels)
        pair_results.append((drop_pair, s, a))
    pair_results.sort(key=lambda x: -x[1])
    for drop_pair, s, a in pair_results:
        names = ",".join(short(m) for m in drop_pair)
        marker = "  ***" if s > full_stack else ""
        print(f"{'drop ' + names:50s}  {s:.4f}  {a:.4f}  {s-a:+.4f}{marker}")

    print()
    best_loo = max(loo_results, key=lambda x: x[1])
    print(f"Best LOO subset: drop {short(best_loo[0])}  →  CV {best_loo[1]:.4f}")
    print(f"Full 4-model    : CV {full_stack:.4f}")
    if best_loo[1] > full_stack:
        print(f"WINNER: drop {short(best_loo[0])} (gain {best_loo[1]-full_stack:+.4f})")
    else:
        print("WINNER: keep all 4 models (no LOO subset improved CV)")


if __name__ == "__main__":
    main()
