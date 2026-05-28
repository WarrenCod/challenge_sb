"""
Confusion matrix of the current best ensemble on the honest 6745-sample val.

Ensemble: 6-model {exp3a, exp4a, exp4b, exp3r, exp3v, exp4c} with the honest
2-fold weights from `submissions/ensemble_3a4a4b3r3v4c_tta1_weights.json`
(held-out acc 0.5371 — current Jabiru high).

Uses the cached val prob arrays under `submissions/*_val_tta1.probs.npy` and the
shared label array `submissions/val_tta1.labels.npy`. No model load required.

Writes:
  - confusion_ensemble_best.csv : 33x33 raw counts
  - confusion_ensemble_best.png : row-normalised heatmap
And prints per-class recall, top off-diagonal confusions, and a focused look at
the known SSv2 failure clusters from `notes/confusion_analysis_exp2m_exp3a.md`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parent.parent
SUB = REPO / "submissions"
VAL_ROOT = REPO / "processed_data" / "val"

WEIGHTS_JSON = SUB / "ensemble_3a4a4b3r3v4c_tta1_weights.json"

MEMBERS = {
    "exp3a": "exp3a_vivit_pairwise_multiclip_val_tta1.probs.npy",
    "exp4a": "exp4a_vitb_st_perceiver_val_tta1.probs.npy",
    "exp4b": "exp4b_vitb_st_antioverfit_val_tta1.probs.npy",
    "exp3r": "videomae_exp3r_best_snapshot_val_tta1.probs.npy",
    "exp3v": "videomae_exp3v_val_tta1.probs.npy",
    "exp4c": "exp4c_distill_b_plus_s_val_tta1.probs.npy",
}

# Failure-mode clusters carried in memory (see project_confusion_failure_modes).
PRETEND_PAIRS = [(14, 11), (11, 14), (16, 22), (22, 16), (17, 29), (29, 17),
                 (15, 13), (13, 15)]
TIME_REV_PAIRS = [(3, 32), (32, 3), (0, 10), (10, 0), (1, 31), (31, 1),
                  (28, 22), (22, 28)]
SPATIAL_PAIRS = [(20, 21), (21, 20), (20, 23), (23, 20), (21, 23), (23, 21),
                 (20, 24), (24, 20)]


def class_names() -> list[str]:
    names = ["?"] * 33
    for d in sorted(VAL_ROOT.iterdir()):
        if not d.is_dir():
            continue
        idx, *rest = d.name.split("_", 1)
        if idx.isdigit() and rest:
            names[int(idx)] = rest[0]
    return names


def load_ensemble_probs() -> tuple[np.ndarray, np.ndarray, dict]:
    weights_meta = json.loads(WEIGHTS_JSON.read_text())
    members = weights_meta["members"]
    assert members == list(MEMBERS.keys()), (members, list(MEMBERS.keys()))
    w = np.asarray(weights_meta["honest_2fold"]["weights"], dtype=np.float64)
    assert abs(w.sum() - 1.0) < 1e-6, w.sum()

    labels = np.load(SUB / "val_tta1.labels.npy")
    probs = np.zeros((labels.shape[0], 33), dtype=np.float64)
    for wi, (_, fname) in zip(w, MEMBERS.items()):
        probs += wi * np.load(SUB / fname)
    return probs, labels, weights_meta


def confusion(labels: np.ndarray, preds: np.ndarray, K: int = 33) -> np.ndarray:
    cm = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    return cm


def heatmap_png(cm: np.ndarray, names: list[str], out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_xticks(range(33))
    ax.set_yticks(range(33))
    tick_labels = [f"{i:02d} {n[:24]}" for i, n in enumerate(names)]
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(tick_labels, fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025, label="row-normalised count (recall on diag)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def describe_pairs(cm: np.ndarray, pairs: list[tuple[int, int]],
                   names: list[str], header: str) -> None:
    print(f"\n{header}")
    row = cm.sum(axis=1)
    seen = set()
    for t, p in pairs:
        if (t, p) in seen:
            continue
        seen.add((t, p))
        if row[t] == 0:
            continue
        rate = cm[t, p] / row[t]
        print(f"  {t:2d} {names[t][:30]:30s} -> {p:2d} {names[p][:30]:30s}"
              f"  {cm[t, p]:3d} / {row[t]:3d}  ({rate:.2%})")


def main() -> None:
    probs, labels, meta = load_ensemble_probs()
    preds = probs.argmax(axis=1)
    acc = (preds == labels).mean()
    print(f"Ensemble: 6-model {{exp3a, exp4a, exp4b, exp3r, exp3v, exp4c}}")
    print(f"Weights (honest 2-fold, step={meta['honest_2fold']['step']}): "
          + ", ".join(f"{m}={w:.3f}" for m, w in
                      zip(meta['members'], meta['honest_2fold']['weights'])))
    print(f"Val samples: {labels.shape[0]}  top-1 acc: {acc:.4f}  "
          f"(weights-JSON reports {meta['honest_2fold']['heldout_acc']:.4f} "
          f"held-out)")

    top5 = np.argsort(probs, axis=1)[:, -5:]
    top5_hit = (top5 == labels[:, None]).any(axis=1).mean()
    print(f"Top-5 acc: {top5_hit:.4f}")

    cm = confusion(labels, preds)
    names = class_names()

    cm_csv = REPO / "confusion_ensemble_best.csv"
    np.savetxt(cm_csv, cm, fmt="%d", delimiter=",")
    print(f"\nRaw CM written: {cm_csv}")

    png = REPO / "confusion_ensemble_best.png"
    heatmap_png(cm, names, png,
                f"6-model ensemble  val acc {acc:.4f}  (top-5 {top5_hit:.4f})")
    print(f"Heatmap written: {png}")

    row = cm.sum(axis=1)
    rec = np.divide(np.diag(cm), row, out=np.zeros(33, dtype=float),
                    where=row > 0)
    order = np.argsort(rec)
    print("\nPer-class recall, sorted ascending (worst first):")
    for c in order:
        if row[c] == 0:
            continue
        print(f"  {c:2d} {names[c][:48]:48s}  recall {rec[c]:.3f}  n={int(row[c])}")

    print("\nTop 20 off-diagonal confusions:")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off.ravel())[::-1][:20]
    for idx in flat:
        t, p = divmod(int(idx), 33)
        if off[t, p] == 0:
            break
        rate = off[t, p] / row[t] if row[t] else 0.0
        print(f"  {t:2d} {names[t][:30]:30s} -> {p:2d} {names[p][:30]:30s}"
              f"  {int(off[t, p]):3d}  ({rate:.2%} of true {t})")

    describe_pairs(cm, PRETEND_PAIRS, names,
                   "Pretend-vs-real cluster (9/11/14, 16/22, 17/29, 13/15):")
    describe_pairs(cm, TIME_REV_PAIRS, names,
                   "Time-reversal cluster (fold/unfold, open/close, cover/uncover, in/out):")
    describe_pairs(cm, SPATIAL_PAIRS, names,
                   "Spatial-relation cluster (put behind / in-front / next-to / onto):")

    # Overall: fraction of total errors that fall into a known cluster bucket.
    bucket = {
        "pretend_vs_real": PRETEND_PAIRS,
        "time_reversal":   TIME_REV_PAIRS,
        "spatial_relation": SPATIAL_PAIRS,
    }
    total_err = int(off.sum())
    print(f"\nTotal val errors: {total_err}  (top-1 acc {1 - total_err / labels.size:.4f})")
    print("Share of errors absorbed by known clusters:")
    for k, pairs in bucket.items():
        n = sum(int(cm[t, p]) for t, p in set(pairs))
        print(f"  {k:18s} {n:4d}  ({n / total_err:.2%} of all errors)")


if __name__ == "__main__":
    main()
