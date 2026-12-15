"""Metrics, computed the same way for every method.

- image AUROC: does the score rank defective images above good ones (threshold-free);
- pixel AUROC: does the map rank defect pixels above the others;
- at the threshold chosen on *val* (best F1), on *test*: missed defects (false negatives) and good parts rejected
  (false positives), the two errors a production line counts;
- v2, the line policy: zero defects accepted on val, a manual-review band for the uncertain parts (three_zone).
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


def three_zone_thresholds(labels, scores) -> tuple[float, float]:
    """Line policy chosen on val: nothing defective passes, a person checks the uncertain parts.

    accept below t_accept = the lowest score of a defective val image (no val defect is accepted);
    reject automatically at or above t_reject = just above the highest score of a good val image (no val good part
    is thrown away without a check); between the two, the part goes to manual review. If the two classes are fully
    separated on val, the band is empty and t_accept = t_reject = the midpoint."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    lo = float(scores[labels == 1].min())
    hi = float(np.nextafter(scores[labels == 0].max(), np.inf))
    if lo >= hi:
        mid = (lo + hi) / 2
        return mid, mid
    return lo, hi


def three_zone(labels, scores, t_accept: float, t_reject: float) -> dict:
    """Counts on (test) data: accepted defects are the misses; review is the share sent to a person."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    acc, rej = scores < t_accept, scores >= t_reject
    rev = ~acc & ~rej
    d, g = labels == 1, labels == 0
    return {
        "t_accept": float(t_accept), "t_reject": float(t_reject),
        "missed_defects": int((acc & d).sum()), "defects": int(d.sum()),
        "good_rejected": int((rej & g).sum()), "good": int(g.sum()),
        "review_defects": int((rev & d).sum()), "review_good": int((rev & g).sum()),
        "review_rate": float(rev.mean()),
        "good_accepted_auto": int((acc & g).sum()),
    }
