"""7-model ensemble {exp3a, exp3c, exp4a, exp4b, exp3r, exp3v, exp4c} at TTA=1.

Extends the 6-model leader (src/ensemble_6model_tta1.py, honest 2-fold 0.5333)
with **exp4c_distill_b_plus_s** — the cross-backbone KD model that took the
single-model real-val ceiling from 0.4971 (exp4a) to 0.5106. Same honest
2-fold + grid-best methodology, step=15 on the 7-simplex (C(21,6) = 54 264
vertices, comparable to the 6-simplex step=20 used by the 6-model script).
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path("submissions")
LABELS = np.load(OUT / "val_tta1.labels.npy")

NAMES = ["exp3a", "exp3c", "exp4a", "exp4b", "exp3r", "exp3v", "exp4c"]
VAL_PROBS = {
    "exp3a": "exp3a_vivit_pairwise_multiclip_val_tta1.probs.npy",
    "exp3c": "exp3c_kbig_2cross_recipe_val_tta1.probs.npy",
    "exp4a": "exp4a_vitb_st_perceiver_val_tta1.probs.npy",
    "exp4b": "exp4b_vitb_st_antioverfit_val_tta1.probs.npy",
    "exp3r": "videomae_exp3r_best_snapshot_val_tta1.probs.npy",
    "exp3v": "videomae_exp3v_val_tta1.probs.npy",
    "exp4c": "exp4c_distill_b_plus_s_val_tta1.probs.npy",
}
TEST_PROBS = {
    "exp3a": "exp3a_vivit_pairwise_multiclip_test_tta1.probs.npy",
    "exp3c": "exp3c_kbig_2cross_recipe_test_tta1.probs.npy",
    "exp4a": "exp4a_vitb_st_perceiver_test_tta1.probs.npy",
    "exp4b": "exp4b_vitb_st_antioverfit_test_tta1.probs.npy",
    "exp3r": "videomae_exp3r_best_snapshot_test_tta1.probs.npy",
    "exp3v": "videomae_exp3v_test_tta1.probs.npy",
    "exp4c": "exp4c_distill_b_plus_s_test_tta1.probs.npy",
}
TEST_NAMES_FILE = OUT / "test_tta1.names.txt"
WEIGHTS_FILE = OUT / "ensemble_3a3c4a4b3r3v4c_tta1_weights.json"

GRID_STEP = 15  # 7-simplex: C(21,6) = 54 264 vertices.


def acc(probs, labels=None):
    y = LABELS if labels is None else labels
    return float((probs.argmax(1) == y).mean())


def weighted(ps, w):
    w = np.asarray(w, dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    out = np.zeros_like(ps[0], dtype=np.float64)
    for wi, p in zip(w, ps):
        out += wi * p
    return out


def grid_simplex(n, step):
    for combo in itertools.combinations_with_replacement(range(n), step):
        w = np.zeros(n)
        for c in combo:
            w[c] += 1
        yield w / step


def best_weighted_grid(ps, step, labels=None):
    y = LABELS if labels is None else labels
    best_a, best_w = -1.0, None
    for w in grid_simplex(len(ps), step):
        p = weighted(ps, w)
        a = float((p.argmax(1) == y).mean())
        if a > best_a:
            best_a, best_w = a, w
    return best_a, best_w


def honest_2fold(ps, step, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(LABELS))
    half = len(idx) // 2
    folds = [idx[:half], idx[half:]]
    accs, ws = [], []
    for tune_idx, test_idx in (folds, folds[::-1]):
        ps_tune = [pp[tune_idx] for pp in ps]
        _, w_best = best_weighted_grid(ps_tune, step=step, labels=LABELS[tune_idx])
        p_test = weighted([pp[test_idx] for pp in ps], w_best)
        accs.append(float((p_test.argmax(1) == LABELS[test_idx]).mean()))
        ws.append(w_best)
    return float(np.mean(accs)), np.mean(np.stack(ws, axis=0), axis=0)


def write_csv(names, preds, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["video_name", "predicted_class"])
        for n, p in zip(names, preds):
            wr.writerow([n, int(p)])


def fmt_w(w):
    return ", ".join(f"{n}={ww:.3f}" for n, ww in zip(NAMES, w))


def main():
    probs = {k: np.load(OUT / v) for k, v in VAL_PROBS.items()}
    ps = [probs[n] for n in NAMES]
    print(f"val N={LABELS.shape[0]}  K={ps[0].shape[1]}  members={NAMES}  grid_step={GRID_STEP}\n")

    singles = {n: acc(probs[n]) for n in NAMES}
    best_single_name = max(singles, key=singles.get)
    best_single = singles[best_single_name]
    print("== single-model val top-1 ==")
    for n in NAMES:
        print(f"  {n}: {singles[n]:.4f}")
    print(f"  -> best single = {best_single_name} {best_single:.4f}\n")

    uni_w = np.ones(len(ps)) / len(ps)
    uni_a = acc(weighted(ps, uni_w))
    print(f"== uniform mean ==\n  acc={uni_a:.4f}  ({(uni_a-best_single)*100:+.2f} pp)\n")

    print(f"== honest 2-fold (step={GRID_STEP}) ==")
    h2_a, h2_w = honest_2fold(ps, step=GRID_STEP, seed=0)
    print(f"  held-out acc={h2_a:.4f}  ({(h2_a-best_single)*100:+.2f} pp)")
    print(f"  avg weights  : {fmt_w(h2_w)}\n")

    print(f"== full-val grid-best (step={GRID_STEP}, optimistic) ==")
    grid_a, grid_w = best_weighted_grid(ps, step=GRID_STEP)
    print(f"  acc={grid_a:.4f}  ({(grid_a-best_single)*100:+.2f} pp)")
    print(f"  weights      : {fmt_w(grid_w)}\n")

    cfg = {
        "members": NAMES,
        "n_val": int(LABELS.shape[0]),
        "singles": singles,
        "best_single": {"name": best_single_name, "val_acc": best_single},
        "uniform":      {"weights": uni_w.tolist(),  "val_acc": uni_a},
        "honest_2fold": {"weights": h2_w.tolist(),   "heldout_acc": h2_a, "step": GRID_STEP},
        "grid_best":    {"weights": grid_w.tolist(), "val_acc": grid_a,   "step": GRID_STEP},
    }
    WEIGHTS_FILE.write_text(json.dumps(cfg, indent=2))
    print(f"wrote {WEIGHTS_FILE}\n")

    test_names = TEST_NAMES_FILE.read_text().splitlines()
    test_p = [np.load(OUT / TEST_PROBS[n]) for n in NAMES]
    for tp in test_p:
        if tp.shape[0] != len(test_names):
            raise RuntimeError(f"test prob rows {tp.shape[0]} != names {len(test_names)}")

    for tag, w, fname in (
        ("uniform",      uni_w,  "ensemble_3a3c4a4b3r3v4c_tta1_uniform.csv"),
        ("honest_2fold", h2_w,   "ensemble_3a3c4a4b3r3v4c_tta1_2fold.csv"),
        ("grid_best",    grid_w, "ensemble_3a3c4a4b3r3v4c_tta1_gridbest.csv"),
    ):
        blended = weighted(test_p, w)
        preds = blended.argmax(axis=1)
        path = OUT / fname
        write_csv(test_names, preds, path)
        print(f"[{tag}] {fmt_w(w)}  ->  {path}")


if __name__ == "__main__":
    main()
