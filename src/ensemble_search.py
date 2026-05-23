"""Find the best ensemble weights for {exp3a, exp3c, exp4a, exp4b} on val.

Loads the TTA=1 val softmax probs dumped by ``dump_probs_tta1.py`` and reports:

  - each single model's val top-1 (sanity vs the headline notes)
  - uniform mean of probs (the obvious baseline)
  - val-tuned weights via a coarse simplex grid, then SLSQP refine over the
    continuous simplex (optimistic — same set tuned + reported)
  - honest 2-fold val: tune on one half, score on the held-out half, both
    directions; this number isn't inflated by the search itself

Run:  uv run python src/ensemble_search.py

Side effects: writes ``submissions/ensemble_3a3c4a4b_weights.json`` with the
chosen weight vectors (uniform, 2-fold-best, SLSQP) so ``ensemble_submit.py``
can pick them up without re-running the search.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

OUT = Path("submissions")
LABELS = np.load(OUT / "val_tta1.labels.npy")

MEMBERS = {
    "exp3a": "exp3a_vivit_pairwise_multiclip_val_tta1.probs.npy",
    "exp3c": "exp3c_kbig_2cross_recipe_val_tta1.probs.npy",
    "exp4a": "exp4a_vitb_st_perceiver_val_tta1.probs.npy",
    "exp4b": "exp4b_vitb_st_antioverfit_val_tta1.probs.npy",
}

NAMES = list(MEMBERS.keys())


def acc(probs: np.ndarray, labels: np.ndarray | None = None) -> float:
    y = LABELS if labels is None else labels
    return float((probs.argmax(1) == y).mean())


def weighted(ps: list[np.ndarray], w) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    out = np.zeros_like(ps[0], dtype=np.float64)
    for wi, p in zip(w, ps):
        out += wi * p
    return out


def grid_simplex(n: int, step: int):
    """All weight vectors on the n-simplex with `step` subdivisions.

    For n=4, step=40 yields C(43, 3) = 12341 vertices — small enough to
    enumerate, fine-grained enough to seed a continuous refine.
    """
    for combo in itertools.combinations_with_replacement(range(n), step):
        w = np.zeros(n)
        for c in combo:
            w[c] += 1
        yield w / step


def best_weighted_grid(ps: list[np.ndarray], step: int):
    """Top simplex vertex by val top-1."""
    best_a, best_w = -1.0, None
    for w in grid_simplex(len(ps), step):
        a = acc(weighted(ps, w))
        if a > best_a:
            best_a, best_w = a, w
    return best_a, best_w


def slsqp_refine(ps: list[np.ndarray], w0: np.ndarray, labels: np.ndarray | None = None):
    """Continuous refinement on the simplex starting from `w0`.

    Argmax accuracy is non-smooth, so we minimize the negative log-likelihood
    of the blended probs at the true class — a smooth proxy that's monotone in
    the same direction. Reports the resulting top-1 (not the NLL) at the end.
    """
    y = LABELS if labels is None else labels
    n = len(ps)
    stacked = np.stack(ps, axis=0)  # (n, N, K)
    idx = np.arange(stacked.shape[1])

    def neg_log_lik(w):
        w = np.clip(w, 0.0, None)
        s = w.sum()
        if s <= 1e-12:
            return 1e9
        w = w / s
        p = np.einsum("i,inj->nj", w, stacked)
        true_p = p[idx, y]
        return -np.log(np.clip(true_p, 1e-12, 1.0)).mean()

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    bnds = [(0.0, 1.0)] * n
    res = minimize(neg_log_lik, w0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-7, "disp": False})
    w = np.clip(res.x, 0.0, None)
    w = w / max(w.sum(), 1e-12)
    return acc(weighted(ps, w), labels=y), w


def honest_2fold(ps: list[np.ndarray], step: int, seed: int = 0):
    """Tune weights on one val half, score the held-out half (both directions).

    Returns (mean held-out top-1, average weight vector across the two folds).
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(LABELS))
    half = len(idx) // 2
    folds = [idx[:half], idx[half:]]
    accs, ws = [], []
    for tune_idx, test_idx in (folds, folds[::-1]):
        best_a, best_w = -1.0, None
        for w in grid_simplex(len(ps), step):
            p = weighted([pp[tune_idx] for pp in ps], w)
            a = float((p.argmax(1) == LABELS[tune_idx]).mean())
            if a > best_a:
                best_a, best_w = a, w
        # refine on the tune fold with SLSQP
        ps_tune = [pp[tune_idx] for pp in ps]
        _ref_a, ref_w = slsqp_refine(ps_tune, best_w, labels=LABELS[tune_idx])
        p_test = weighted([pp[test_idx] for pp in ps], ref_w)
        accs.append(float((p_test.argmax(1) == LABELS[test_idx]).mean()))
        ws.append(ref_w)
    return float(np.mean(accs)), np.mean(np.stack(ws, axis=0), axis=0)


def fmt_w(names, w):
    return ", ".join(f"{n}={ww:.3f}" for n, ww in zip(names, w))


def main() -> None:
    probs = {k: np.load(OUT / v) for k, v in MEMBERS.items()}
    n_val = LABELS.shape[0]
    n_cls = next(iter(probs.values())).shape[1]
    print(f"val N={n_val}  K={n_cls}  members={NAMES}\n")

    print("== single-model val top-1 (sanity check) ==")
    singles = {k: acc(probs[k]) for k in probs}
    for k in NAMES:
        print(f"  {k}: {singles[k]:.4f}")
    best_single_name = max(singles, key=singles.get)
    best_single = singles[best_single_name]
    print(f"  -> best single = {best_single_name} {best_single:.4f}\n")

    ps = [probs[n] for n in NAMES]

    # 1. uniform
    uni_w = np.ones(len(ps)) / len(ps)
    uni_a = acc(weighted(ps, uni_w))
    print(f"== uniform mean ==\n  acc={uni_a:.4f}  ({(uni_a-best_single)*100:+.2f} pp)\n")

    # 2. honest 2-fold (the trustworthy gain estimator)
    print("== honest 2-fold (tune one half / score the other, both ways) ==")
    h2_a, h2_w = honest_2fold(ps, step=20)
    print(f"  held-out acc={h2_a:.4f}  ({(h2_a-best_single)*100:+.2f} pp)")
    print(f"  avg weights  : {fmt_w(NAMES, h2_w)}\n")

    # 3. full-val grid + SLSQP refine (optimistic but tight)
    print("== full-val grid (step=40) + SLSQP refine (optimistic) ==")
    grid_a, grid_w = best_weighted_grid(ps, step=40)
    print(f"  grid best   : acc={grid_a:.4f}  ({(grid_a-best_single)*100:+.2f} pp)")
    print(f"               [{fmt_w(NAMES, grid_w)}]")
    slsqp_a, slsqp_w = slsqp_refine(ps, grid_w)
    print(f"  SLSQP refine: acc={slsqp_a:.4f}  ({(slsqp_a-best_single)*100:+.2f} pp)")
    print(f"               [{fmt_w(NAMES, slsqp_w)}]\n")

    # Persist chosen weights for ensemble_submit.py
    out = {
        "members": NAMES,
        "n_val": n_val,
        "best_single": {"name": best_single_name, "val_acc": best_single},
        "uniform":   {"weights": uni_w.tolist(),   "val_acc": uni_a},
        "honest_2fold": {"weights": h2_w.tolist(), "heldout_acc": h2_a},
        "grid_best": {"weights": grid_w.tolist(), "val_acc": grid_a, "step": 40},
        "slsqp_refine":  {"weights": slsqp_w.tolist(), "val_acc": slsqp_a},
    }
    out_path = OUT / "ensemble_3a3c4a4b_weights.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
