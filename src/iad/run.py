"""One experiment = one method on one category: fit on train, threshold on val, report on test.

Every run is logged to MLflow (parameters, metrics, the result file, the model) and written to
results/<category>-<method>.json, the file the README tables are built from.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from . import data, metrics
from .images import load_mask, load_rgb


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip()
    except OSError:
        return ""


def at_256(maps: list[np.ndarray]) -> list[np.ndarray]:
    """Pixel metrics always at 256 x 256, so runs at different input sizes compare."""
    import cv2
    return [m if m.shape == (256, 256) else cv2.resize(m.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
            for m in maps]


def evaluate(scores_val, maps_val, scores_test, maps_test, split) -> dict:
    yv = [s.label for s in split["val"]]
    yt = [s.label for s in split["test"]]
    mv = [load_mask(s.mask) for s in split["val"]]
    mt = [load_mask(s.mask) for s in split["test"]]
    maps_val, maps_test = at_256(maps_val), at_256(maps_test)
    t = metrics.best_f1_threshold(yv, scores_val)
    ta, tr = metrics.three_zone_thresholds(yv, scores_val)
    return {
        "val": {"image_auroc": metrics.image_auroc(yv, scores_val), "pixel_auroc": metrics.pixel_auroc(mv, maps_val),
                "line": metrics.three_zone(yv, scores_val, ta, tr)},
        "test": {"image_auroc": metrics.image_auroc(yt, scores_test), "pixel_auroc": metrics.pixel_auroc(mt, maps_test),
                 **metrics.at_threshold(yt, scores_test, t), "line": metrics.three_zone(yt, scores_test, ta, tr)},
    }


def run(root: str, category: str, method: str, out_dir: str = "results", model_dir: str = "models",
        coreset_ratio: float = 0.01, max_train: int = 0, size: int = 256, tag: str = "", backbone: str = "wrn50",
        long_side: int = 672, device: str = "", batch_size: int = 8, model_size: str = "small", steps: int = 70_000,
        log=print) -> dict:
    split = data.splits(root, category)
    train = split["train"][:max_train] if max_train else split["train"]
    log(f"{category}: train {len(train)}, val {len(split['val'])}, test {len(split['test'])}")
    if method == "efficientad":
        return run_efficientad(split, train, category, out_dir, model_dir, size, tag, model_size, steps, device, log)
    if method == "knn":
        return run_knn(split, train, category, out_dir, model_dir, coreset_ratio, tag, backbone, long_side,
                       device, batch_size, log)
    imgs = [load_rgb(s.image, size) for s in train]
    val_imgs = [load_rgb(s.image, size) for s in split["val"]]
    test_imgs = [load_rgb(s.image, size) for s in split["test"]]
    name = f"{category}-{method}" + (f"-{tag}" if tag else "")
    params: dict = {"category": category, "method": method, "image_size": imgs[0].shape[0], "n_train": len(train)}

    t0 = time.perf_counter()
    if method == "baseline":
        from .baseline import PixelGaussian
        model = PixelGaussian().fit(imgs)
        fit_s = time.perf_counter() - t0

        def predict(xs):
            out = [model.predict(x) for x in xs]
            return [o[0] for o in out], [o[1] for o in out]
        params.update(blur=model.blur, smooth_sigma=model.smooth_sigma)
    elif method == "patchcore":
        import torch

        from . import patchcore
        model = patchcore.fit(patchcore.build(), imgs, coreset_ratio=coreset_ratio)
        fit_s = time.perf_counter() - t0
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"memory_bank": model.memory_bank, "category": category, "size": size}, Path(model_dir) / f"{name}.pt")

        def predict(xs):
            return patchcore.predict(model, xs)
        params.update(backbone="wide_resnet50_2", layers="layer2,layer3", coreset_ratio=coreset_ratio,
                      memory_bank=int(model.memory_bank.shape[0]), num_neighbors=9)
    else:
        raise ValueError(method)
    log(f"fit {fit_s:.1f}s")

    scores_val, maps_val = predict(val_imgs)
    t1 = time.perf_counter()
    scores_test, maps_test = predict(test_imgs)
    per_image_ms = 1000 * (time.perf_counter() - t1) / len(test_imgs)

    res = {"params": params, **evaluate(scores_val, maps_val, scores_test, maps_test, split),
           "fit_seconds": round(fit_s, 1), "predict_ms_per_image": round(per_image_ms, 1),
           "cpu": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads", "commit": git_commit()}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"{name}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(Path(out_dir) / f".{name}-test-scores.npz", scores=np.array(scores_test),
                        labels=np.array([s.label for s in split["test"]]))
    log_mlflow(res, out, Path(model_dir) / f"{name}.pt" if method == "patchcore" else None)
    return res


def run_knn(split, train, category, out_dir, model_dir, coreset_ratio, tag, backbone, long_side, device,
            batch_size, log) -> dict:
    """v2: patch kNN with a chosen backbone, aspect ratio kept, GPU when available; images are read batch by batch
    (900 images at 672 px would not fit in memory at once)."""
    import torch

    from . import knn
    from .images import image_hw, to_tensor_batch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    shape = knn.input_shape(*image_hw(train[0].image), long_side)

    def batches(samples):
        for i in range(0, len(samples), batch_size):
            yield to_tensor_batch([load_rgb(s.image, shape) for s in samples[i:i + batch_size]])

    name = f"{category}-knn-{backbone}-{long_side}" + (f"-{tag}" if tag else "")
    model = knn.KnnModel(backbone, shape)
    t0 = time.perf_counter()
    knn.fit(model, batches(train), coreset_ratio, device)
    if device == "cuda":
        torch.cuda.synchronize()
    fit_s = time.perf_counter() - t0
    log(f"fit {fit_s:.1f}s, bank {tuple(model.bank.shape)}, shape {shape}, {device}")
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    knn.save(model, Path(model_dir) / f"{name}.pt", category=category)

    scores_val, maps_val = knn.predict(model, batches(split["val"]), device)
    t1 = time.perf_counter()
    scores_test, maps_test = knn.predict(model, batches(split["test"]), device)
    per_image_ms = 1000 * (time.perf_counter() - t1) / len(split["test"])
    params = {"category": category, "method": "knn", "backbone": backbone, "input_hw": f"{shape[0]}x{shape[1]}",
              "image_size": long_side, "n_train": len(train), "coreset_ratio": coreset_ratio,
              "memory_bank": int(model.bank.shape[0]), "device": device,
              "gpu": torch.cuda.get_device_name() if device == "cuda" else ""}
    res = {"params": params, **evaluate(scores_val, at_256(maps_val), scores_test, at_256(maps_test), split),
           "fit_seconds": round(fit_s, 1), "predict_ms_per_image": round(per_image_ms, 1),
           "cpu": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads", "commit": git_commit()}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"{name}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(Path(out_dir) / f".{name}-scores.npz", val=np.array(scores_val), test=np.array(scores_test),
                        val_labels=np.array([s.label for s in split["val"]]),
                        test_labels=np.array([s.label for s in split["test"]]))
    log_mlflow(res, out, None)
    return res


def run_efficientad(split, train, category, out_dir, model_dir, size, tag, model_size, steps, device, log) -> dict:
    import torch

    from . import efficientad
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    imgs = [load_rgb(s.image, size) for s in train]
    model = efficientad.build(model_size)
    t0 = time.perf_counter()
    efficientad.fit(model, imgs, steps=steps, device=device, model_size=model_size,
                    imagenette_dir=os.environ.get("IAD_IMAGENETTE", "data/imagenette"), log=log)
    fit_s = time.perf_counter() - t0
    name = f"{category}-efficientad-{model_size[0]}" + (f"-{tag}" if tag else "")
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model_size": model_size, "size": size, "category": category},
               Path(model_dir) / f"{name}.pt")
    scores_val, maps_val = efficientad.predict(model, [load_rgb(s.image, size) for s in split["val"]], device)
    test_imgs = [load_rgb(s.image, size) for s in split["test"]]
    t1 = time.perf_counter()
    scores_test, maps_test = efficientad.predict(model, test_imgs, device)
    per_image_ms = 1000 * (time.perf_counter() - t1) / len(test_imgs)
    params = {"category": category, "method": "efficientad", "model_size": model_size, "image_size": size,
              "n_train": len(train), "steps": steps, "device": device,
              "gpu": torch.cuda.get_device_name() if device == "cuda" else ""}
    res = {"params": params, **evaluate(scores_val, maps_val, scores_test, maps_test, split),
           "fit_seconds": round(fit_s, 1), "predict_ms_per_image": round(per_image_ms, 1),
           "cpu": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads", "commit": git_commit()}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"{name}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(Path(out_dir) / f".{name}-scores.npz", val=np.array(scores_val), test=np.array(scores_test),
                        val_labels=np.array([s.label for s in split["val"]]),
                        test_labels=np.array([s.label for s in split["test"]]))
    log_mlflow(res, out, None)
    return res


def log_mlflow(res: dict, result_file: Path, model_file: Path | None) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # no usage reporting
    try:
        import mlflow
    except ImportError:                       # e.g. a Kaggle GPU job: the JSON results are enough there
        return
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("visa-anomaly-detection")
    p = res["params"]
    with mlflow.start_run(run_name=result_file.stem):
        mlflow.log_params(p)
        mlflow.log_metrics({f"{split}_{k}": v for split in ("val", "test") for k, v in res[split].items()
                            if isinstance(v, (int, float))})
        mlflow.log_metrics({"fit_seconds": res["fit_seconds"], "predict_ms_per_image": res["predict_ms_per_image"]})
        mlflow.log_metrics({f"{split}_line_{k}": v for split in ("val", "test")
                            for k, v in res[split].get("line", {}).items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(result_file))
        if model_file is not None and model_file.exists():
            mlflow.log_artifact(str(model_file))
