"""Repeated cross-validation of the line policy (three_zone), on the scores of a fixed model.

Why: VisA has only 100 defective images per category, and the val/test halves give 50 each. The thresholds are
extremes of the calibration scores (lowest defect, highest good part), so one 50/50 split is a noisy estimate of
what happens on new parts: pcb1 had 0 missed defects on val and 3 of 50 on test. Every defective image of VisA has
already been seen (in val or in test), so a fresh, never-seen test set does not exist. The honest replacement is to
pool val and test, and repeat many stratified splits: thresholds on the calibration folds, counts on the held-out
fold. The model is not refitted or re-chosen here; only the thresholds move.

A useful rule of thumb: with n calibration defects, a new defect falls below the lowest of them with probability
about 1 / (n + 1). So "zero missed" on calibration means roughly 2% missed on new parts with n = 50, 1% with n = 100.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import three_zone, three_zone_thresholds


def pool(npz_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Scores and labels of val and test together, from the .{name}-scores.npz written by run_knn."""
    z = np.load(npz_path)
    return np.r_[z["val_labels"], z["test_labels"]].astype(int), np.r_[z["val"], z["test"]].astype(float)


def folds(labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Stratified fold index of each image."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(labels), dtype=int)
    for lab in (0, 1):
        idx = np.flatnonzero(labels == lab)
        rng.shuffle(idx)
        out[idx] = np.arange(len(idx)) % k
    return out


def cross_validate(labels, scores, k: int = 5, repeats: int = 50) -> dict:
    """Pooled rates over all held-out folds and repeats, plus the 5th-95th percentile of the per-repeat rates."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    per = {"missed_rate": [], "good_rejected_rate": [], "review_rate": []}
    tot = {"missed_defects": 0, "defects": 0, "good_rejected": 0, "good": 0, "review": 0, "parts": 0}
    for rep in range(repeats):
        f = folds(labels, k, rep)
        r = {"missed_defects": 0, "defects": 0, "good_rejected": 0, "good": 0, "review": 0, "parts": 0}
        for i in range(k):
            cal, ev = f != i, f == i
            o = three_zone(labels[ev], scores[ev], *three_zone_thresholds(labels[cal], scores[cal]))
            for key in ("missed_defects", "defects", "good_rejected", "good"):
                r[key] += o[key]
            r["review"] += o["review_defects"] + o["review_good"]
            r["parts"] += int(ev.sum())
        for key in tot:
            tot[key] += r[key]
        per["missed_rate"].append(r["missed_defects"] / r["defects"])
        per["good_rejected_rate"].append(r["good_rejected"] / r["good"])
        per["review_rate"].append(r["review"] / r["parts"])
    out = {"k": k, "repeats": repeats, "defects": int((labels == 1).sum()), "good": int((labels == 0).sum()),
           "calibration_defects": int(round((labels == 1).sum() * (k - 1) / k)),
           "missed_rate": tot["missed_defects"] / tot["defects"],
           "good_rejected_rate": tot["good_rejected"] / tot["good"],
           "review_rate": tot["review"] / tot["parts"]}
    for key, vals in per.items():
        out[f"{key}_p05"], out[f"{key}_p95"] = (float(v) for v in np.percentile(vals, [5, 95]))
    return out
