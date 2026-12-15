"""EfficientAD (Batzner et al., WACV 2024) through the anomalib torch model, trained with our own loop and splits.

A pretrained teacher network describes every patch; a student learns to imitate it on good images only, and an
autoencoder learns the global layout. Where the student (local) or the autoencoder (logical) disagrees with the
teacher, the patch is anomalous. Unlike PatchCore this is real training (70,000 steps in the paper, batch 1), so it
runs on a GPU.

Training follows the paper and anomalib's lightning module: Adam (lr 1e-4, weight decay 1e-5), learning rate x0.1 at
95% of the steps, an ImageNette image per step as penalty for the student, teacher outputs standardised with the
channel mean/std of the training images. The map normalisation quantiles are computed on a held-out 10% of the
*training* good images (anomalib uses the validation split for this; here val stays only for the thresholds).
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch


def to_batch(images: list[np.ndarray]) -> torch.Tensor:
    """EfficientAD takes RGB in [0, 1]; the networks apply the ImageNet normalisation themselves."""
    return torch.from_numpy(np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2), dtype=np.float32))


def build(model_size: str = "small"):
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel, EfficientAdModelSize
    size = EfficientAdModelSize.M if model_size.lower().startswith("m") else EfficientAdModelSize.S
    return EfficientAdModel(model_size=size)


def load_teacher(model, model_size: str = "small") -> None:
    from anomalib.data.utils import download_and_extract
    from anomalib.models.image.efficient_ad.lightning_model import WEIGHTS_DOWNLOAD_INFO
    from anomalib.utils.path import get_pretrained_weights_dir
    root = get_pretrained_weights_dir()
    if not (root / "efficientad_pretrained_weights").is_dir():
        download_and_extract(root, WEIGHTS_DOWNLOAD_INFO)          # checks the published hash
    name = "medium" if model_size.lower().startswith("m") else "small"
    path = root / "efficientad_pretrained_weights" / f"pretrained_teacher_{name}.pth"
    model.teacher.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))


def imagenette_loader(root: Path, size: tuple[int, int]):
    from anomalib.data.utils import download_and_extract
    from anomalib.models.image.efficient_ad.lightning_model import IMAGENETTE_DOWNLOAD_INFO
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from torchvision.transforms.v2 import CenterCrop, Compose, RandomGrayscale, Resize, ToTensor
    if not root.is_dir():
        download_and_extract(root, IMAGENETTE_DOWNLOAD_INFO)        # 1.5 GB, hash checked
    tf = Compose([Resize((size[0] * 2, size[1] * 2)), RandomGrayscale(p=0.3), CenterCrop(size), ToTensor()])
    return DataLoader(ImageFolder(str(root), transform=tf), batch_size=1, shuffle=True, num_workers=2,
                      pin_memory=True, drop_last=True)


@torch.no_grad()
def channel_mean_std(model, images: list[np.ndarray], device: str) -> dict[str, torch.Tensor]:
    n, s, s2 = 0, None, None
    for i in range(0, len(images), 16):
        y = model.teacher(to_batch(images[i:i + 16]).to(device))
        if s is None:
            s = torch.zeros(y.shape[1], device=device)
            s2 = torch.zeros(y.shape[1], device=device)
        n += y[:, 0].numel()
        s += y.sum(dim=(0, 2, 3))
        s2 += (y ** 2).sum(dim=(0, 2, 3))
    mean = s / n
    std = torch.sqrt(s2 / n - mean ** 2)
    return {"mean": mean[None, :, None, None], "std": std[None, :, None, None]}


@torch.no_grad()
def map_quantiles(model, images: list[np.ndarray], device: str) -> dict[str, torch.Tensor]:
    st, ae = [], []
    for img in images:
        m_st, m_ae = model.get_maps(to_batch([img]).to(device), normalize=False)
        st.append(m_st.flatten())
        ae.append(m_ae.flatten())
    out = {}
    for key, maps in (("st", st), ("ae", ae)):
        flat = torch.cat(maps)
        if flat.numel() > 16_000_000:
            flat = flat[torch.randperm(flat.numel(), device=flat.device)[:16_000_000]]
        out[f"qa_{key}"] = torch.quantile(flat, 0.9)
        out[f"qb_{key}"] = torch.quantile(flat, 0.995)
    return out


def fit(model, images: list[np.ndarray], steps: int = 70_000, device: str = "cuda", model_size: str = "small",
        imagenette_dir: str | Path = "data/imagenette", seed: int = 0, log=print):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    order = list(range(len(images)))
    rng.shuffle(order)
    n_q = max(1, len(images) // 10)
    quant_imgs = [images[i] for i in order[:n_q]]
    train_imgs = [images[i] for i in order[n_q:]]

    load_teacher(model, model_size)
    model.to(device)
    model.teacher.eval()
    model.mean_std.update(channel_mean_std(model, train_imgs, device))
    size = images[0].shape[:2]
    penalty = imagenette_loader(Path(imagenette_dir), size)
    penalty_it = iter(penalty)

    params = list(model.student.parameters()) + list(model.ae.parameters())
    opt = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=int(0.95 * steps), gamma=0.1)
    data = [to_batch([x]) for x in train_imgs]           # 256 x 256 images: small enough to keep in memory
    model.train()
    model.teacher.eval()
    t0 = time.perf_counter()
    for step in range(steps):
        x = data[rng.randrange(len(data))].to(device, non_blocking=True)
        try:
            xi = next(penalty_it)[0]
        except StopIteration:
            penalty_it = iter(penalty)
            xi = next(penalty_it)[0]
        loss_st, loss_ae, loss_stae = model(batch=x, batch_imagenet=xi.to(device, non_blocking=True))
        loss = loss_st + loss_ae + loss_stae
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 5000 == 0 or step == steps - 1:
            log(f"step {step} loss {loss.item():.4f} ({time.perf_counter() - t0:.0f}s)")
    model.eval()
    model.quantiles.update(map_quantiles(model, quant_imgs, device))
    return model


@torch.no_grad()
def predict(model, images: list[np.ndarray], device: str, batch_size: int = 16) -> tuple[list[float], list[np.ndarray]]:
    model.eval()
    scores, maps = [], []
    for i in range(0, len(images), batch_size):
        out = model(to_batch(images[i:i + batch_size]).to(device))
        scores += out.pred_score.flatten().cpu().tolist()
        maps += [m.squeeze().cpu().numpy() for m in out.anomaly_map]
    return scores, maps
