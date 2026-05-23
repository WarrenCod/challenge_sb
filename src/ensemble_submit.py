"""Blend test-set probs from 4 ckpts using weights from ensemble_search.py.

Reads:
    submissions/<exp>_test_tta1.probs.npy  for exp in {3a, 3c, 4a, 4b}
    submissions/test_tta1.names.txt        (shared, written by dump_probs_tta1)
    submissions/ensemble_3a3c4a4b_weights.json  (written by ensemble_search.py)

Writes one CSV per available weight scheme:
    submissions/ensemble_3a3c4a4b_tta1_uniform.csv
    submissions/ensemble_3a3c4a4b_tta1_2fold.csv
    submissions/ensemble_3a3c4a4b_tta1_slsqp.csv

Each is in the standard ``video_name,predicted_class`` format.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path("submissions")
TEST_PROBS = {
    "exp3a": "exp3a_vivit_pairwise_multiclip_test_tta1.probs.npy",
    "exp3c": "exp3c_kbig_2cross_recipe_test_tta1.probs.npy",
    "exp4a": "exp4a_vitb_st_perceiver_test_tta1.probs.npy",
    "exp4b": "exp4b_vitb_st_antioverfit_test_tta1.probs.npy",
}
NAMES_FILE = OUT / "test_tta1.names.txt"
WEIGHTS_FILE = OUT / "ensemble_3a3c4a4b_weights.json"


def _load_names() -> list[str]:
    return NAMES_FILE.read_text().splitlines()


def _blend(probs_list: list[np.ndarray], weights: list[float]) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    out = np.zeros_like(probs_list[0], dtype=np.float64)
    for wi, p in zip(w, probs_list):
        out += wi * p
    return out


def _write_csv(names: list[str], preds: np.ndarray, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["video_name", "predicted_class"])
        for n, p in zip(names, preds):
            wr.writerow([n, int(p)])
    print(f"wrote {path}  rows={len(names)}")


def main() -> None:
    names = _load_names()
    cfg = json.loads(WEIGHTS_FILE.read_text())
    members = cfg["members"]  # ['exp3a','exp3c','exp4a','exp4b']

    # Load test probs in the SAME order as members.
    probs = []
    for m in members:
        arr = np.load(OUT / TEST_PROBS[m])
        if arr.shape[0] != len(names):
            raise RuntimeError(
                f"{m}: probs rows {arr.shape[0]} != names {len(names)}"
            )
        probs.append(arr)
    print(f"loaded test probs: N={probs[0].shape[0]}  K={probs[0].shape[1]}  members={members}")

    schemes = [
        ("uniform",      "ensemble_3a3c4a4b_tta1_uniform.csv"),
        ("honest_2fold", "ensemble_3a3c4a4b_tta1_2fold.csv"),
        ("grid_best",    "ensemble_3a3c4a4b_tta1_gridbest.csv"),
        ("slsqp_refine", "ensemble_3a3c4a4b_tta1_slsqp.csv"),
    ]
    for key, fname in schemes:
        entry = cfg.get(key)
        if entry is None:
            print(f"skip {key}: not in weights JSON")
            continue
        w = entry["weights"]
        blended = _blend(probs, w)
        preds = blended.argmax(axis=1)
        wtxt = ", ".join(f"{m}={ww:.3f}" for m, ww in zip(members, w))
        print(f"[{key}]  weights: {wtxt}")
        _write_csv(names, preds, OUT / fname)


if __name__ == "__main__":
    main()
