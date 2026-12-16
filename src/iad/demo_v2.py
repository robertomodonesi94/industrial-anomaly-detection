"""v2 results of the demo examples, computed offline with the full model (DINOv2-B, 672 px, kNN memory bank).

The v2 model is too heavy for the browser (ViT-B on about 1500 patches, a memory bank of 240-480 MB), so the Space
shows its output for the fixed examples as images, next to the v1 model that runs live. The thresholds are the
three-zone ones fitted on val; the examples come from test, so they did not set the thresholds.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ZONES = {"accept": "OK", "review": "MANUAL CHECK", "reject": "DEFECT"}


def zone(score: float, t_accept: float, t_reject: float) -> str:
    return "accept" if score < t_accept else "reject" if score >= t_reject else "review"


def overlay(rgb: np.ndarray, amap: np.ndarray, t_reject: float) -> np.ndarray:
    """BGR uint8: blue = the image's median level, red = its peak or t_reject if the peak stays below it."""
    lo, hi = float(np.median(amap)), max(float(amap.max()), t_reject)
    v = np.clip((amap - lo) / max(hi - lo, 1e-9), 0, 1)
    heat = cv2.applyColorMap((255 * v).astype(np.uint8), cv2.COLORMAP_JET)
    bgr = cv2.cvtColor((255 * rgb).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(bgr, 0.55, heat, 0.45, 0)


def build(out: str | Path, examples: list[dict], samples: dict, model_dir: str | Path = "models",
          results_dir: str | Path = "results", name: str = "knn-dinov2_b-672", max_side: int = 640) -> list[dict]:
    """Adds v2 fields to each example dict and writes examples/{file stem}-v2.jpg. samples: file -> data.Sample."""
    import torch

    from . import knn
    from .images import load_rgb, to_tensor_batch
    out = Path(out)
    torch.set_grad_enabled(False)
    for cat in sorted({e["category"] for e in examples}):
        line = json.loads((Path(results_dir) / f"{cat}-{name}.json").read_text(encoding="utf-8"))["val"]["line"]
        model = knn.load(Path(model_dir) / f"{cat}-{name}.pt")
        for ex in (e for e in examples if e["category"] == cat):
            rgb = load_rgb(samples[ex["file"]].image, model.shape)
            score, amap = model(torch.from_numpy(to_tensor_batch([rgb])))
            score, amap = float(score[0]), amap[0].numpy()
            img = overlay(rgb, amap, line["t_reject"])
            scale = max_side / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            file = ex["file"].rsplit(".", 1)[0] + "-v2.jpg"
            cv2.imwrite(str(out / "examples" / file), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            z = zone(score, line["t_accept"], line["t_reject"])
            ex["v2"] = {"file": file, "score": round(score, 3), "t_accept": round(line["t_accept"], 3),
                        "t_reject": round(line["t_reject"], 3), "zone": z, "decision": ZONES[z]}
            print(cat, ex["file"], ex["label"], ex["v2"]["decision"], ex["v2"]["score"], flush=True)
    return examples
