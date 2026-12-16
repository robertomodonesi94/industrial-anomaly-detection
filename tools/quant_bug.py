"""Reproduce the INT8 bug of v1: quantize every Conv, blur included, instead of the backbone only.

The Gaussian blur of the anomaly map is a Conv layer. Calibrated on good images only, its INT8 output range stops at
the highest value seen on good parts, so on a defect the map is clipped: many defect maps end at the same maximum
and the image score stops growing with the defect. This script exports both versions and compares them on test.

Usage: python tools/quant_bug.py --root data/visa --category pcb2 [--tag t100]
Needs models/<category>-fp32.onnx from `python -m iad export`.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    from iad import data, metrics
    from iad.export import predict_onnx, session
    from iad.images import load_rgb, to_tensor_batch

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/visa")
    ap.add_argument("--category", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--calib", choices=["last", "first"], default="last",
                    help="calibration images: the last 32 of train (as export does) or the first 32 (inside a --max-train bank)")
    a = ap.parse_args()

    split = data.splits(a.root, a.category)
    fp32 = Path(a.models) / f"{a.category}-fp32.onnx"
    good = Path(a.models) / f"{a.category}-int8.onnx"
    bad = Path(a.models) / f"{a.category}-int8-allconv{'-first' if a.calib == 'first' else ''}.onnx"
    pick = split["train"][-32:] if a.calib == "last" else split["train"][:32]
    calib = [load_rgb(s.image, a.size) for s in pick]

    class Reader(CalibrationDataReader):
        def __init__(self, images):
            self.it = iter([{"image": to_tensor_batch([im])} for im in images])

        def get_next(self):
            return next(self.it, None)

    pre = bad.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(bad), Reader(calib), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"],
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)   # no nodes_to_quantize
    pre.unlink(missing_ok=True)

    test = [load_rgb(s.image, a.size) for s in split["test"]]
    y = np.array([s.label for s in split["test"]])
    res = {"category": a.category, "calibration": a.calib}
    for name, path in (("fp32", fp32), ("int8_backbone_only", good), ("int8_all_conv", bad)):
        scores, maps = predict_onnx(session(path), test)
        peaks = np.array([float(m.max()) for m in maps])
        top = peaks[y == 1].max()
        res[name] = {"image_auroc": round(metrics.image_auroc(y, scores), 4),
                     "defect_peak_median": round(float(np.median(peaks[y == 1])), 2),
                     "good_peak_median": round(float(np.median(peaks[y == 0])), 2),
                     "defect_maps_at_the_same_max": int(np.isclose(peaks[y == 1], top, rtol=1e-3).sum())}
        print(name, res[name])
    Path(a.out, f"{a.category}-quant-bug{'-first' if a.calib == 'first' else ''}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
