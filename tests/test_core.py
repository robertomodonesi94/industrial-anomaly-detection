"""Tests without the dataset: splits, metrics, baseline on synthetic images."""
import numpy as np

from iad import data, metrics
from iad.baseline import PixelGaussian


def write_fake_visa(root):
    lines = ["object,split,label,image,mask"]
    for i in range(6):
        lines.append(f"pcb1,train,normal,pcb1/Data/Images/Normal/{i:03d}.JPG,")
    for i in range(6, 12):
        lines.append(f"pcb1,test,normal,pcb1/Data/Images/Normal/{i:03d}.JPG,")
    for i in range(4):
        lines.append(f"pcb1,test,anomaly,pcb1/Data/Images/Anomaly/{i:03d}.JPG,pcb1/Data/Masks/Anomaly/{i:03d}.png")
    lines.append("candle,train,normal,candle/Data/Images/Normal/000.JPG,")
    (root / "split_csv").mkdir()
    (root / "split_csv" / "1cls.csv").write_text("\n".join(lines), encoding="utf-8")


def test_splits_are_fixed_disjoint_and_stratified(tmp_path):
    write_fake_visa(tmp_path)
    s = data.splits(tmp_path, "pcb1")
    assert len(s["train"]) == 6 and all(x.label == 0 for x in s["train"])
    assert [x.label for x in s["val"]].count(1) == 2 and [x.label for x in s["test"]].count(1) == 2
    assert not {x.image for x in s["val"]} & {x.image for x in s["test"]}
    assert all(x.mask is not None for x in s["test"] if x.label == 1)
    assert data.splits(tmp_path, "pcb1") == s                     # same seed, same lists


def test_threshold_and_counts():
    labels = [0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.6, 0.5, 0.9]
    t = metrics.best_f1_threshold(labels, scores)
    assert t == 0.5
    m = metrics.at_threshold(labels, scores, t)
    assert m["missed_defects"] == 0 and m["good_rejected"] == 1 and m["defects"] == 2 and m["good"] == 3
    assert metrics.image_auroc(labels, scores) == 5 / 6


def test_baseline_finds_a_synthetic_defect():
    rng = np.random.default_rng(0)
    base = rng.random((64, 64, 3)).astype(np.float32)
    good = [np.clip(base + rng.normal(0, 0.01, base.shape), 0, 1).astype(np.float32) for _ in range(10)]
    model = PixelGaussian(smooth_sigma=1.0).fit(good)
    bad = good[0].copy()
    bad[20:30, 20:30] = 1.0 - bad[20:30, 20:30]
    s_good, _ = model.predict(good[1])
    s_bad, amap = model.predict(bad)
    assert s_bad > 2 * s_good
    y, x = np.unravel_index(amap.argmax(), amap.shape)
    assert 15 <= y <= 35 and 15 <= x <= 35
    mask = np.zeros((64, 64), np.uint8)
    mask[20:30, 20:30] = 1
    assert metrics.pixel_auroc([mask], [amap]) > 0.9
