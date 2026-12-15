"""Classical baseline, no learning beyond statistics: a per-pixel model of the good parts.

Each training image is blurred and converted to Lab; for every pixel and channel we keep the mean and the standard
deviation over the good images. A new image gets, at each pixel, the largest z-score over the three channels, smoothed;
the image score is the maximum of that map. It works when parts sit in the same place in every image (aligned boards)
and fails when they move or vary (capsules, cashews): that contrast is the point of the comparison with PatchCore.
"""
from __future__ import annotations

import cv2
import numpy as np


class PixelGaussian:
    def __init__(self, blur: int = 5, smooth_sigma: float = 4.0, eps: float = 0.02):
        self.blur, self.smooth_sigma, self.eps = blur, smooth_sigma, eps
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def _features(self, rgb: np.ndarray) -> np.ndarray:
        img = cv2.GaussianBlur(rgb, (self.blur, self.blur), 0)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
        return lab / np.array([100.0, 128.0, 128.0], np.float32)     # channels on comparable scales

    def fit(self, images: list[np.ndarray]) -> "PixelGaussian":
        # running sums: the training set does not need to fit in memory twice
        n, s, s2 = 0, None, None
        for rgb in images:
            f = self._features(rgb).astype(np.float64)
            s = f if s is None else s + f
            s2 = f * f if s2 is None else s2 + f * f
            n += 1
        self.mean = (s / n).astype(np.float32)
        self.std = np.sqrt(np.maximum(s2 / n - (s / n) ** 2, 0)).astype(np.float32)
        return self

    def predict(self, rgb: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.abs(self._features(rgb) - self.mean) / (self.std + self.eps)
        amap = cv2.GaussianBlur(z.max(axis=2), (0, 0), self.smooth_sigma)
        return float(amap.max()), amap
