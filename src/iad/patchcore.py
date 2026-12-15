"""PatchCore (Roth et al., CVPR 2022) through the anomalib implementation, driven directly with our splits.

Training = one pass of the good images through a frozen ImageNet backbone (wide_resnet50_2, layers 2 and 3), patch
features kept in a memory bank, reduced by greedy coreset selection. Score of a new image = distance of its most
unusual patch to the nearest patch of the bank; the map = the same distance for every patch, upsampled.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from .images import to_tensor_batch


def build(backbone: str = "wide_resnet50_2", layers: tuple[str, ...] = ("layer2", "layer3"), num_neighbors: int = 9):
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    return PatchcoreModel(layers=list(layers), backbone=backbone, pre_trained=True, num_neighbors=num_neighbors)


def batches(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


@torch.no_grad()
def fit(model, images: list[np.ndarray], coreset_ratio: float = 0.01, batch_size: int = 16, seed: int = 0):
    torch.manual_seed(seed)                       # the coreset starts from a random patch
    model.train()
    for chunk in batches(images, batch_size):
        model(torch.from_numpy(to_tensor_batch(chunk)))
    model.subsample_embedding(coreset_ratio)
    model.eval()
    return model


@torch.no_grad()
def predict(model, images: list[np.ndarray], batch_size: int = 16) -> tuple[list[float], list[np.ndarray]]:
    model.eval()
    scores: list[float] = []
    maps: list[np.ndarray] = []
    for chunk in batches(images, batch_size):
        out = model(torch.from_numpy(to_tensor_batch(chunk)))
        scores += out.pred_score.flatten().tolist()
        maps += [m.squeeze().numpy() for m in out.anomaly_map]
    return scores, maps
