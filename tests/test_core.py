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


def test_report_marks_the_exported_variant(tmp_path):
    import json

    from iad.report import tables
    test = {"image_auroc": 0.9, "pixel_auroc": 0.95, "missed_defects": 1, "defects": 10, "good_rejected": 2, "good": 10}
    run = {"val": {"image_auroc": 0.8, "pixel_auroc": 0.9}, "test": test, "fit_seconds": 5, "predict_ms_per_image": 7}
    (tmp_path / "pcb1-baseline.json").write_text(json.dumps(run))
    for tag, n in (("", 300), ("-n904", 904)):
        r = {**run, "params": {"n_train": n, "image_size": 256}}
        (tmp_path / f"pcb1-patchcore{tag}.json").write_text(json.dumps(r))
    fmt = {"test": test, "latency_ms": {"mean": 50.0, "p95": 60.0}, "size_mb": 63.1}
    onnx = {"model": "pcb1-patchcore-n904", "threads": 4, "fp32": fmt, "int8": fmt}
    (tmp_path / "pcb1-onnx.json").write_text(json.dumps(onnx))
    md = tables(str(tmp_path))
    assert "| pcb1 | 904 train images, 256 px | 0.900 → **0.900**" in md
    assert "904 images, 256 px (chosen)" in md and "300 images, 256 px |" in md
    assert "| pcb1 | INT8 | 0.900 | 1/10 / 2/10 | 50.0 (60.0) | 63.1 |" in md


def test_three_zone_policy_on_val_and_test():
    yv = [0, 0, 0, 1, 1, 1]
    sv = [1.0, 2.0, 5.0, 4.0, 6.0, 7.0]           # one good part (5.0) scores above a defect (4.0)
    ta, tr = metrics.three_zone_thresholds(yv, sv)
    assert ta == 4.0 and 5.0 < tr < 5.001
    val = metrics.three_zone(yv, sv, ta, tr)
    assert val["missed_defects"] == 0 and val["good_rejected"] == 0
    assert val["review_good"] == 1 and val["review_defects"] == 1
    test = metrics.three_zone([0, 1, 1], [3.0, 3.5, 9.0], ta, tr)
    assert test["missed_defects"] == 1 and test["good_accepted_auto"] == 1 and test["review_rate"] == 0
    assert metrics.three_zone_thresholds([0, 1], [1.0, 3.0]) == (2.0, 2.0)   # separated: one threshold, no band


def test_input_shape_keeps_aspect_and_multiples():
    import pytest
    pytest.importorskip("torch")              # CI installs only the inference extras
    from iad.knn import input_shape
    h, w = input_shape(1070, 1404, 672)
    assert w == 672 and h % 56 == 0 and abs(h / w - 1070 / 1404) < 0.06


def test_cross_validation_of_the_line_policy():
    from iad.cv import cross_validate, folds
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(60, int), np.ones(100, int)]
    f = folds(labels, 5, 0)
    assert all((f[labels == 1] == i).sum() == 20 for i in range(5))
    separated = cross_validate(labels, np.r_[rng.normal(0, 1, 60), rng.normal(10, 1, 100)], k=5, repeats=3)
    assert separated["missed_rate"] == 0 and separated["good_rejected_rate"] == 0 and separated["review_rate"] == 0
    noisy = cross_validate(labels, np.r_[rng.normal(0, 1, 60), rng.normal(1.5, 1, 100)], k=2, repeats=5)
    assert 0 < noisy["review_rate"] < 1 and noisy["missed_rate"] < 0.1


def test_v2_demo_zone_and_overlay():
    from iad.demo_v2 import overlay, zone
    assert [zone(s, 1.0, 2.0) for s in (0.5, 1.0, 1.9, 2.0)] == ["accept", "review", "review", "reject"]
    img = overlay(np.zeros((8, 10, 3), np.float32), np.arange(80, dtype=np.float32).reshape(8, 10), 100.0)
    assert img.shape == (8, 10, 3) and img.dtype == np.uint8


def test_position_scores_remove_a_spot_that_is_hot_on_every_good_part():
    import numpy as np

    from iad.position import cross_validate_variant, score
    rng = np.random.default_rng(0)
    n = 60
    maps = rng.normal(1.0, 0.05, (2 * n, 32, 32)).astype(np.float32)
    maps[:, 4:8, 4:8] += rng.uniform(1.0, 3.0, (2 * n, 1, 1))     # a place that is always warm (e.g. a connector)
    labels = np.r_[np.zeros(n, int), np.ones(n, int)]
    maps[n:, 20:23, 20:23] += 1.5                                   # defects: a smaller bump somewhere else
    assert score(maps[:2], "max").shape == (2,)
    plain = cross_validate_variant(labels, maps, "max", k=5, repeats=5)
    pos = cross_validate_variant(labels, maps, "pos_mean", k=5, repeats=5)
    assert pos["review_rate"] < plain["review_rate"]
    assert pos["missed_rate"] <= plain["missed_rate"] + 0.02
