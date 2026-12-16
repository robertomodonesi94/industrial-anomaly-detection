"""Patch nearest-neighbour anomaly detection with a choice of frozen backbone (v2 of the method).

Same idea as PatchCore: features of every patch of the good images go into a memory bank (reduced by greedy coreset
selection), and the anomaly of a new patch is its distance to the nearest patch of the bank. Differences from the
anomalib model used in v1:
- the backbone is a parameter: `wrn50` (PatchCore's wide_resnet50_2, layers 2+3, 3x3 local averaging) or DINOv2
  ViT-S/14 or ViT-B/14 (`dinov2_s`, `dinov2_b`; the AnomalyDINO idea), all frozen and loaded with timm;
- images keep their aspect ratio (VisA images are about 1.4:1; squeezing them to a square loses small defects);
- one torch module holds backbone, bank, distance, upsampling and blur, so the same object runs on GPU for
  training and exports to ONNX for CPU and browser inference.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BACKBONES = {
    "wrn50": "wide_resnet50_2.tv_in1k",
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_l": "vit_large_patch14_dinov2.lvd142m",
}
MULTIPLE = 56          # input sides are multiples of 56 = lcm(14, 8): whole ViT patches and CNN strides


def input_shape(height: int, width: int, long_side: int) -> tuple[int, int]:
    """(H, W) with the image's aspect ratio, the long side = long_side, both multiples of MULTIPLE."""
    scale = long_side / max(height, width)
    h = max(MULTIPLE, round(height * scale / MULTIPLE) * MULTIPLE)
    w = max(MULTIPLE, round(width * scale / MULTIPLE) * MULTIPLE)
    return h, w


def gaussian_kernel(sigma: float) -> torch.Tensor:
    radius = math.ceil(3 * sigma)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    return (k[:, None] * k[None, :])[None, None]


class Backbone(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        import timm
        self.name = name
        if name == "wrn50":
            self.net = timm.create_model(BACKBONES[name], pretrained=True, features_only=True, out_indices=(2, 3))
        else:
            self.net = timm.create_model(BACKBONES[name], pretrained=True, num_classes=0, dynamic_img_size=True)
        self.net.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """N x 3 x H x W (ImageNet-normalised) -> N x C x h x w patch features."""
        if self.name == "wrn50":
            f2, f3 = self.net(x)
            f2 = F.avg_pool2d(f2, 3, 1, 1)
            f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat([f2, f3], 1)
        n, _, h, w = x.shape
        t = self.net.forward_features(x)[:, self.net.num_prefix_tokens:]
        return t.transpose(1, 2).reshape(n, -1, h // 14, w // 14)


class KnnModel(nn.Module):
    """forward(images) -> (image scores N, anomaly maps N x H x W). Image score = max of the smoothed map."""

    def __init__(self, backbone: str = "wrn50", shape: tuple[int, int] = (448, 616), sigma: float = 4.0):
        super().__init__()
        self.backbone_name, self.shape, self.sigma = backbone, tuple(shape), sigma
        self.net = Backbone(backbone)
        self.register_buffer("bank", torch.zeros(0))
        self.register_buffer("blur", gaussian_kernel(sigma))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def nearest(self, q: torch.Tensor, chunk: int = 0) -> torch.Tensor:
        """Distance of every row of q (M x C) to its nearest bank row. Matmul form: exportable to ONNX.
        Queries go in chunks so the distance matrix stays near 1 GB whatever the bank size."""
        chunk = chunk or max(64, int(2.5e8 // max(1, self.bank.shape[0])))
        b2 = (self.bank ** 2).sum(1)
        out = []
        for i in range(0, q.shape[0], chunk):
            qi = q[i:i + chunk]
            d2 = (qi ** 2).sum(1, keepdim=True) + b2[None, :] - 2 * qi @ self.bank.T
            out.append(d2.min(1).values.clamp_min(0).sqrt())
        return torch.cat(out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.features(x)
        n, c, h, w = f.shape
        d = self.nearest(f.permute(0, 2, 3, 1).reshape(-1, c), chunk=h * w * n if torch.onnx.is_in_onnx_export() else 0)
        amap = F.interpolate(d.reshape(n, 1, h, w), size=x.shape[-2:], mode="bilinear", align_corners=False)
        pad = self.blur.shape[-1] // 2
        amap = F.conv2d(F.pad(amap, (pad, pad, pad, pad), mode="reflect"), self.blur)[:, 0]
        return amap.flatten(1).max(1).values, amap


def coreset(emb: torch.Tensor, ratio: float, seed: int = 0, proj_dim: int = 128) -> torch.Tensor:
    """Greedy k-center selection (PatchCore), on a random projection of the features for speed."""
    n = emb.shape[0]
    k = max(1, int(n * ratio))
    if k >= n:
        return emb
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(emb.shape[1], proj_dim, generator=g).to(emb.device) / math.sqrt(proj_dim)
    z = emb @ proj
    idx = torch.empty(k, dtype=torch.long)
    idx[0] = int(torch.randint(n, (1,), generator=g))
    mind = torch.full((n,), float("inf"), device=emb.device)
    for i in range(1, k):
        last = z[idx[i - 1]]
        mind = torch.minimum(mind, ((z - last) ** 2).sum(1))
        idx[i] = int(mind.argmax())
    return emb[idx.to(emb.device)]


@torch.no_grad()
def fit(model: KnnModel, batches, coreset_ratio: float, device: str = "cpu", seed: int = 0) -> KnnModel:
    """batches: iterable of N x 3 x H x W float32 numpy arrays of good images."""
    model.to(device).eval()
    feats = []
    for x in batches:
        f = model.features(torch.from_numpy(x).to(device))
        feats.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).half())     # half: the bank of 900 images fits
    emb = torch.cat(feats)
    del feats
    bank = torch.cat([coreset(part.float(), coreset_ratio, seed + i) for i, part in enumerate(emb.split(500_000))])
    model.bank = bank.float()
    return model


@torch.no_grad()
def predict(model: KnnModel, batches, device: str = "cpu") -> tuple[list[float], list[np.ndarray]]:
    model.to(device).eval()
    scores, maps = [], []
    for x in batches:
        s, m = model(torch.from_numpy(x).to(device))
        scores += s.cpu().tolist()
        maps += list(m.cpu().numpy())
    return scores, maps


def save(model: KnnModel, path, **meta) -> None:
    torch.save({"backbone": model.backbone_name, "shape": model.shape, "sigma": model.sigma,
                "bank": model.bank.cpu(), **meta}, path)


def load(path, device: str = "cpu") -> KnnModel:
    state = torch.load(path, map_location="cpu")
    model = KnnModel(state["backbone"], tuple(state["shape"]), state["sigma"])
    model.bank = state["bank"]
    return model.to(device).eval()
