"""Image and mask loading at the working resolution, shared by every method."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet statistics of the pretrained backbone
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _hw(size: int | tuple[int, int]) -> tuple[int, int]:
    return (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))


def _to_rgb(bgr: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    h, w = _hw(size)
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def load_rgb(path: str | Path, size: int | tuple[int, int] = SIZE) -> np.ndarray:
    """H x W x 3 float32 in [0, 1]; size = side of a square, or (H, W)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return _to_rgb(bgr, size)


def image_hw(path: str | Path) -> tuple[int, int]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr.shape[0], bgr.shape[1]


def decode_rgb(data: bytes, size: int | tuple[int, int] = SIZE) -> np.ndarray:
    """Same as load_rgb, from encoded bytes (API uploads)."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("not an image")
    return _to_rgb(bgr, size)


def load_mask(path: str | Path | None, size: int = SIZE) -> np.ndarray:
    """H x W uint8 in {0, 1}; all zeros for normal images."""
    if path is None:
        return np.zeros((size, size), np.uint8)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def to_tensor_batch(images: list[np.ndarray]) -> np.ndarray:
    """N x 3 x H x W float32, normalised for the ImageNet backbone."""
    x = (np.stack(images) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32)


def overlay(rgb: np.ndarray, amap: np.ndarray, threshold: float, alpha: float = 0.45) -> np.ndarray:
    """Heat map over the image, as uint8 RGB. Blue = the image's typical level (its median), red = its peak, or the
    decision threshold when the peak stays below it (a good part then shows no red at all)."""
    lo = float(np.median(amap))
    hi = max(float(amap.max()), threshold)
    rel = np.clip((amap - lo) / max(hi - lo, 1e-9), 0, 1)
    heat = cv2.applyColorMap((rel * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (np.clip((1 - alpha) * rgb + alpha * heat, 0, 1) * 255).astype(np.uint8)
