"""Investigation of pcb1 in v2: does position-aware scoring cut manual review without letting more defects through?

Idea. On aligned products (PCBs in a fixture) the anomaly map of a good part is not flat: edges, connectors and
reflections score high on every good part, in the same places. The image score is the maximum of the map, so those
places can push good parts into the review band. Subtracting the typical map of good parts, position by position,
should leave the defects and remove the "always warm" places.

Honest evaluation. Every image of VisA has already been seen, so the variants are fixed here in advance and all of them
are reported, not only the best:
  max       the v2 score: maximum of the map (reference)
  pos_mean  maximum of (map - mean map of good parts)
  pos_z     maximum of (map - mean) / (std + median std), a per-position z-score
The mean and std are computed inside the repeated cross-validation, on the good parts of the calibration folds only;
the thresholds come from the same folds; counts are on the held-out fold. The model is not refitted.
A variant that only helps pcb1 is not a finding: it is then checked on categories not used to design it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .cv import folds
from .metrics import three_zone, three_zone_thresholds

VARIANTS = ("max", "pos_mean", "pos_z")


def dump_maps(root: str, name: str, model_dir: str = "models", out_dir: str = "results", device: str = "",
              batch_size: int = 4, factor: int = 4, log=print) -> Path:
    """Anomaly maps of val and test for a saved knn model, at 1/factor of the input size (float16, ~15 MB)."""
    import cv2
    import torch

    from . import data, knn
    from .images import load_rgb, to_tensor_batch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state_path = Path(model_dir) / f"{name}.pt"
    model = knn.load(state_path, device)
    category = torch.load(state_path, map_location="cpu").get("category") or name.split("-")[0]
    split = data.splits(root, category)
    out = {}
    for part in ("val", "test"):
        samples, maps = split[part], []
        for i in range(0, len(samples), batch_size):
            x = to_tensor_batch([load_rgb(s.image, model.shape) for s in samples[i:i + batch_size]])
            with torch.no_grad():
                _, m = model(torch.from_numpy(x).to(device))
            for a in m.cpu().numpy():
                h, w = a.shape
                maps.append(cv2.resize(a, (w // factor, h // factor), interpolation=cv2.INTER_AREA).astype(np.float16))
            log(f"{part} {min(i + batch_size, len(samples))}/{len(samples)}")
        out[part], out[f"{part}_labels"] = np.stack(maps), np.array([s.label for s in samples])
    path = Path(out_dir) / f".{name}-maps.npz"
    np.savez_compressed(path, **out)
    return path


def pool_maps(npz_path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(npz_path)
    return np.r_[z["val_labels"], z["test_labels"]].astype(int), np.concatenate([z["val"], z["test"]]).astype(np.float32)


def reference(good_maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std map of good parts, lightly smoothed so that small shifts of the part do not matter."""
    import cv2
    mean, std = good_maps.mean(0), good_maps.std(0)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 2)
    return blur(mean), blur(std)


def score(maps: np.ndarray, variant: str, ref: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    if variant == "max":
        return maps.reshape(len(maps), -1).max(1)
    mean, std = ref
    if variant == "pos_mean":
        r = maps - mean
    elif variant == "pos_z":
        r = (maps - mean) / (std + np.median(std))
    else:
        raise ValueError(f"unknown variant {variant}")
    return r.reshape(len(r), -1).max(1)


def cross_validate_variant(labels, maps, variant: str, k: int = 5, repeats: int = 50) -> dict:
    """Same protocol as cv.cross_validate, but the reference maps also come from the calibration folds only."""
    labels = np.asarray(labels)
    tot = {"missed_defects": 0, "defects": 0, "good_rejected": 0, "good": 0, "review": 0, "parts": 0}
    per = {"missed_rate": [], "good_rejected_rate": [], "review_rate": []}
    for rep in range(repeats):
        f = folds(labels, k, rep)
        r = dict.fromkeys(tot, 0)
        for i in range(k):
            cal, ev = f != i, f == i
            ref = reference(maps[cal & (labels == 0)]) if variant != "max" else None
            s_cal, s_ev = score(maps[cal], variant, ref), score(maps[ev], variant, ref)
            o = three_zone(labels[ev], s_ev, *three_zone_thresholds(labels[cal], s_cal))
            for key in ("missed_defects", "defects", "good_rejected", "good"):
                r[key] += o[key]
            r["review"] += o["review_defects"] + o["review_good"]
            r["parts"] += int(ev.sum())
        for key in tot:
            tot[key] += r[key]
        per["missed_rate"].append(r["missed_defects"] / r["defects"])
        per["good_rejected_rate"].append(r["good_rejected"] / r["good"])
        per["review_rate"].append(r["review"] / r["parts"])
    out = {"variant": variant, "k": k, "repeats": repeats,
           "missed_rate": tot["missed_defects"] / tot["defects"], "good_rejected_rate": tot["good_rejected"] / tot["good"],
           "review_rate": tot["review"] / tot["parts"]}
    for key, vals in per.items():
        out[f"{key}_p05"], out[f"{key}_p95"] = (float(v) for v in np.percentile(vals, [5, 95]))
    return out
