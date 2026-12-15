"""PatchCore to ONNX (FP32), then INT8 with static quantization of the backbone convolutions, and a CPU benchmark.

The whole model goes into one graph: backbone, patch features, nearest-neighbour search against the memory bank,
score and map. Only the Conv layers are quantized (calibrated on good training images); the distance computation stays
in FP32, because quantizing distances would move the scores the threshold depends on.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from . import data
from .images import SIZE, load_rgb, to_tensor_batch


def load_patchcore(model_file: str | Path):
    import torch

    from . import patchcore
    state = torch.load(model_file, map_location="cpu")
    model = patchcore.build()
    model.memory_bank = state["memory_bank"]
    model.input_size = int(state.get("size", SIZE))
    return model.eval()


def export_onnx(model_file: str | Path, out: str | Path) -> Path:
    import torch

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            r = self.m(x)
            return r.pred_score, r.anomaly_map

    inner = load_patchcore(model_file)
    model = Wrapper(inner).eval()
    x = torch.zeros(1, 3, inner.input_size, inner.input_size)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (x,), str(out), input_names=["image"], output_names=["score", "anomaly_map"],
                      opset_version=17, dynamo=False)
    return out


def quantize_int8(fp32: str | Path, out: str | Path, calib: list[np.ndarray]) -> Path:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, images):
            self.it = iter([{"image": to_tensor_batch([im])} for im in images])

        def get_next(self):
            return next(self.it, None)

    import onnx

    pre = Path(out).with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    # Only the backbone. The Gaussian blur of the anomaly map is a Conv too: calibrated on good images, its INT8 range
    # would clip the map exactly where defects are (found on pcb1: every defect map capped at the same value).
    backbone = [n.name for n in onnx.load(str(pre), load_external_data=False).graph.node
                if n.op_type == "Conv" and "feature_extractor" in n.name]
    quantize_static(str(pre), str(out), Reader(calib), quant_format=QuantFormat.QDQ, nodes_to_quantize=backbone,
                    op_types_to_quantize=["Conv"], activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True)
    pre.unlink(missing_ok=True)
    return Path(out)


def session(path: str | Path, threads: int = 0):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def predict_onnx(sess, images: list[np.ndarray]) -> tuple[list[float], list[np.ndarray]]:
    scores, maps = [], []
    for im in images:
        s, m = sess.run(None, {"image": to_tensor_batch([im])})
        scores.append(float(np.ravel(s)[0]))
        maps.append(np.squeeze(m))
    return scores, maps


def latency_ms(sess, image: np.ndarray, runs: int = 30) -> dict:
    x = {"image": to_tensor_batch([image])}
    for _ in range(3):
        sess.run(None, x)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, x)
        times.append(1000 * (time.perf_counter() - t))
    times.sort()
    return {"mean": round(statistics.mean(times), 1), "p95": round(times[int(0.95 * (len(times) - 1))], 1)}


def run(root: str, category: str, model_dir: str = "models", out_dir: str = "results", n_calib: int = 32,
        threads: int = 0, tag: str = "", log=print) -> dict:
    import torch

    from .run import evaluate
    split = data.splits(root, category)
    name = f"{category}-patchcore" + (f"-{tag}" if tag else "")
    model_file = Path(model_dir) / f"{name}.pt"
    size = int(torch.load(model_file, map_location="cpu").get("size", SIZE))
    fp32 = export_onnx(model_file, Path(model_dir) / f"{category}-fp32.onnx")
    calib = [load_rgb(s.image, size) for s in split["train"][-n_calib:]]   # good images, not the first ones used to fit
    int8 = quantize_int8(fp32, Path(model_dir) / f"{category}-int8.onnx", calib)
    val = [load_rgb(s.image, size) for s in split["val"]]
    test = [load_rgb(s.image, size) for s in split["test"]]
    res: dict = {"category": category, "model": name, "size": size, "threads": threads or os.cpu_count()}
    for name, path in (("fp32", fp32), ("int8", int8)):
        sess = session(path, threads)
        sv, mv = predict_onnx(sess, val)
        st, mt = predict_onnx(sess, test)
        res[name] = {**evaluate(sv, mv, st, mt, split), "latency_ms": latency_ms(sess, test[0]),
                     "size_mb": round(Path(path).stat().st_size / 1e6, 1)}
        log(f"{category} {name}: {json.dumps(res[name]['test'])} {res[name]['latency_ms']} {res[name]['size_mb']} MB")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"{category}-onnx.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    manifest_file = Path(model_dir) / "manifest.json"       # what the API serves: INT8, threshold picked on val
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    manifest[category] = {"onnx": int8.name, "threshold": res["int8"]["test"]["threshold"], "size": size}
    manifest_file.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return res
