"""Assemble the static Hugging Face Space: the page in demo/, onnxruntime-web, the INT8 models and example images.
With v2=True the examples also carry the output of the v2 model, computed here (see demo_v2.py).

The model runs in the visitor's browser (WebAssembly), so the Space needs no server and no paid plan.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import cv2
import requests

from . import data

ORT_VERSION = "1.31.1"
ORT_INTEGRITY = "sha512-5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
ORT_FILES = ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")

SPACE_README = """---
title: Industrial anomaly detection (VisA)
emoji: 🔍
colorFrom: gray
colorTo: red
sdk: static
pinned: false
license: mit
short_description: VisA inspection, v1 PatchCore live in browser, v2 DINOv2 kNN
---

Visual inspection trained only on good parts of VisA. v1 (PatchCore, ONNX INT8) runs in the browser with
onnxruntime-web; v2 (DINOv2-B features, kNN memory bank, three-zone line policy) is shown for the examples, computed
offline with the same model. Code, protocol and results: https://github.com/robertomodonesi94/industrial-anomaly-detection

VisA images © Amazon, CC BY 4.0 (Zou et al., "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection
and Segmentation", ECCV 2022). DINOv2: Apache 2.0, © Meta. onnxruntime-web: MIT, © Microsoft. Demo code: MIT.
"""


def fetch_ort(dest: Path) -> None:
    """onnxruntime-web from the npm registry, checked against the published integrity hash."""
    url = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
    blob = requests.get(url, timeout=120).content
    digest = "sha512-" + base64.b64encode(hashlib.sha512(blob).digest()).decode()
    if digest != ORT_INTEGRITY:
        raise ValueError("onnxruntime-web archive does not match the npm integrity hash")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        for name in ORT_FILES:
            (dest / name).write_bytes(t.extractfile(f"package/dist/{name}").read())


def pick_examples(root: str, category: str, n_good: int = 2, n_bad: int = 3) -> list[data.Sample]:
    """A fixed handful of test images: the first good and defective ones in file-name order."""
    test = sorted(data.splits(root, category)["test"], key=lambda s: s.image.name)
    return [s for s in test if s.label == 0][:n_good] + [s for s in test if s.label == 1][:n_bad]


def build(root: str, out: str | Path, model_dir: str | Path = "models", demo_dir: str | Path = "demo",
          max_side: int = 640, v2: bool = True) -> Path:
    out, model_dir, demo_dir = Path(out), Path(model_dir), Path(demo_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    (out / "examples").mkdir()
    for f in ("index.html", "app.js", "style.css"):
        shutil.copy(demo_dir / f, out / f)
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    fetch_ort(out / "ort")

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    for cat, m in manifest.items():
        shutil.copy(model_dir / m["onnx"], out / "models" / m["onnx"])
        m["mb"] = round((model_dir / m["onnx"]).stat().st_size / 1e6)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    examples, samples = [], {}
    for cat in manifest:
        for i, s in enumerate(pick_examples(root, cat)):
            img = cv2.imread(str(s.image))
            scale = max_side / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            label = "defect" if s.label else "good"
            name = f"{cat}-{label}-{i}.jpg"
            cv2.imwrite(str(out / "examples" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            examples.append({"file": name, "category": cat, "label": label, "source": s.image.name})
            samples[name] = s
    if v2:
        from .demo_v2 import build as build_v2
        build_v2(out, examples, samples, model_dir)
    (out / "examples" / "examples.json").write_text(json.dumps(examples, indent=1), encoding="utf-8")
    return out
