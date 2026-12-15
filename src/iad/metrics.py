"""Metrics, computed the same way for every method.

- image AUROC: does the score rank defective images above good ones (threshold-free);
- pixel AUROC: does the map rank defect pixels above the others;
- at the threshold chosen on *val* (best F1), on *test*: missed defects (false negatives) and good parts rejected
  (false positives), the two errors a production line counts.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(labels, scores) -> float:
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def pixel_auroc(masks: list[np.ndarray], maps: list[np.ndarray], max_pixels: int = 4_000_000, seed: int = 0) -> float:
    y = np.concatenate([m.ravel() for m in masks])
    s = np.concatenate([a.ravel() for a in maps])
    if y.size > max_pixels:                  # a fixed random subset keeps memory low; the estimate barely moves
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        y, s = y[idx], s[idx]
    return float(roc_auc_score(y, s))


def best_f1_threshold(labels, scores) -> float:
    """Threshold with the best F1 on the given (validation) data; ties go to the higher threshold."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    best_t, best_f1 = float(scores.max()), -1.0
    for t in np.unique(scores):
        pred = scores >= t
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 >= best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def at_threshold(labels, scores, threshold: float) -> dict:
    labels, scores = np.asarray(labels), np.asarray(scores)
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    tn = int((~pred & (labels == 0)).sum())
    return {
        "threshold": float(threshold),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "missed_defects": fn, "defects": tp + fn,
        "good_rejected": fp, "good": fp + tn,
        "miss_rate": fn / max(tp + fn, 1),
        "false_reject_rate": fp / max(fp + tn, 1),
    }
