"""Inference with onnxruntime only (no torch): what the API, the demo and the container use.

models/manifest.json lists, for each category, the ONNX file and the decision threshold chosen on the validation half.
"""
from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np

from .images import decode_rgb, to_tensor_batch


class Inspector:
    def __init__(self, model_dir: str | Path = "models", threads: int = 0):
        self.dir = Path(model_dir)
        self.threads = threads
        manifest = self.dir / "manifest.json"
        self.manifest: dict = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}

    @property
    def categories(self) -> list[str]:
        return sorted(self.manifest)

    @cache  # noqa: B019 - one session per category for the life of the process
    def _session(self, category: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if self.threads:
            so.intra_op_num_threads = self.threads
        return ort.InferenceSession(str(self.dir / self.manifest[category]["onnx"]), so,
                                    providers=["CPUExecutionProvider"])

    def inspect(self, category: str, image: bytes | np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
        if category not in self.manifest:
            raise KeyError(category)
        size = int(self.manifest[category].get("size", 256))
        rgb = decode_rgb(image, size) if isinstance(image, (bytes, bytearray)) else image
        score, amap = self._session(category).run(None, {"image": to_tensor_batch([rgb])})
        score, amap = float(np.ravel(score)[0]), np.squeeze(amap)
        t = float(self.manifest[category]["threshold"])
        y, x = np.unravel_index(int(amap.argmax()), amap.shape)
        result = {"category": category, "score": round(score, 4), "threshold": round(t, 4), "defective": score >= t,
                  "peak": {"x": int(x), "y": int(y), "of": list(amap.shape)}}
        return result, rgb, amap
