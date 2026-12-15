"""VisA: download check, extraction, and the fixed splits used by every method.

Splits: the official 1-class split of VisA (split_csv/1cls.csv) gives train (normal images only) and test (normal and
anomalous). The test part is then cut in two halves with a fixed seed: *val* picks thresholds and settings, *test* is
only reported. Every method reads the same lists, so the numbers compare.
"""
from __future__ import annotations

import hashlib
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
TAR = "VisA_20220922.tar"
CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
              "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")
SEED = 0


@dataclass(frozen=True)
class Sample:
    image: Path
    label: int               # 0 normal, 1 anomalous
    mask: Path | None        # pixel mask of the defect (anomalous images only)


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def extract(root: Path) -> None:
    """Extract the VisA archive in root, after checking it is the published file."""
    tar = root / TAR
    if (root / "split_csv" / "1cls.csv").exists():
        return
    if not tar.exists():
        raise FileNotFoundError(f"download {URL} into {root} first")
    if sha256(tar) != SHA256:
        raise ValueError(f"{tar} does not match the published checksum")
    with tarfile.open(tar) as t:
        t.extractall(root, filter="data")      # "data" refuses absolute paths and links outside root


class _Hashing:
    """File-like wrapper that hashes everything read through it."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        block = self.f.read(n)
        self.h.update(block)
        return block


def fetch(root: Path, categories: list[str]) -> None:
    """Stream the archive from URL and extract only split_csv and the given categories (no 1.9 GB file on disk).
    The whole stream is hashed; on a mismatch the extracted files are removed and an error is raised."""
    import shutil
    import urllib.request
    root.mkdir(parents=True, exist_ok=True)
    keep = ("split_csv/", *(f"{c}/" for c in categories))
    with urllib.request.urlopen(URL, timeout=60) as resp:
        src = _Hashing(resp)
        with tarfile.open(fileobj=src, mode="r|") as t:
            for m in t:
                name = m.name.removeprefix("./")
                if name.startswith(keep):
                    t.extract(m, root, filter="data")
        while src.read(1 << 22):
            pass
    if src.h.hexdigest() != SHA256:
        for c in ("split_csv", *categories):
            shutil.rmtree(root / c, ignore_errors=True)
        raise ValueError("the downloaded archive does not match the published checksum")


def official_split(root: Path, category: str) -> dict[str, list[Sample]]:
    """train / test lists of one category, from split_csv/1cls.csv (paths are relative to root)."""
    out: dict[str, list[Sample]] = {"train": [], "test": []}
    lines = (root / "split_csv" / "1cls.csv").read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        obj, split, label, image, mask = (line.split(",") + [""])[:5]
        if obj != category:
            continue
        anomalous = int(label.strip() == "anomaly")
        out[split].append(Sample(root / image, anomalous, root / mask if mask.strip() else None))
    return out


def splits(root: str | Path, category: str, seed: int = SEED) -> dict[str, list[Sample]]:
    """train, val and test lists. val and test are halves of the official test set, stratified by label."""
    root = Path(root)
    base = official_split(root, category)
    val: list[Sample] = []
    test: list[Sample] = []
    for label in (0, 1):
        group = sorted((s for s in base["test"] if s.label == label), key=lambda s: s.image.name)
        random.Random(f"{seed}-{category}-{label}").shuffle(group)
        half = len(group) // 2
        val += group[:half]
        test += group[half:]
    return {"train": sorted(base["train"], key=lambda s: s.image.name), "val": val, "test": test}
