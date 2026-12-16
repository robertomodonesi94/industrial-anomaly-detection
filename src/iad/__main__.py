"""python -m iad {extract,run} ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import data


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="iad")
    ap.add_argument("--root", default="data/visa", help="folder with VisA_20220922.tar or its extracted content")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract", help="check the archive checksum and extract it")
    fe = sub.add_parser("fetch", help="stream the archive and extract only some categories (checksum checked)")
    fe.add_argument("--category", action="append", choices=data.CATEGORIES, required=True)
    r = sub.add_parser("run", help="fit on train, threshold on val, report on test")
    r.add_argument("--category", action="append", choices=data.CATEGORIES, required=True)
    r.add_argument("--method", action="append", choices=["baseline", "patchcore", "knn", "efficientad"], required=True)
    r.add_argument("--coreset-ratio", type=float, default=0.01)
    r.add_argument("--max-train", type=int, default=0, help="only the first N training images (quick checks)")
    r.add_argument("--size", type=int, default=256, help="input side in pixels (images are resized to size x size)")
    r.add_argument("--tag", default="", help="suffix of the result and model names, for variants")
    r.add_argument("--backbone", default="wrn50", choices=["wrn50", "dinov2_s", "dinov2_b", "dinov2_l"], help="knn only")
    r.add_argument("--long-side", type=int, default=672, help="knn only: long side in pixels, aspect ratio kept")
    r.add_argument("--device", default="", help="knn only: cuda or cpu (default: cuda if available)")
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--model-size", default="small", choices=["small", "medium"], help="efficientad only")
    r.add_argument("--steps", type=int, default=70_000, help="efficientad only: training steps (paper: 70000)")
    r.add_argument("--out", default="results")
    e = sub.add_parser("export", help="PatchCore to ONNX FP32 and INT8, metrics and CPU latency of both")
    e.add_argument("--category", action="append", choices=data.CATEGORIES, required=True)
    e.add_argument("--threads", type=int, default=0, help="onnxruntime threads (0 = all cores)")
    e.add_argument("--tag", default="", help="export the model saved by `run --tag TAG`")
    e.add_argument("--out", default="results")
    d = sub.add_parser("demo", help="assemble the static Hugging Face Space (model runs in the browser)")
    d.add_argument("--out", default="build/space")
    rp = sub.add_parser("report", help="print the README result tables from results/*.json")
    rp.add_argument("--out", default="results")
    cv = sub.add_parser("cv", help="repeated cross-validation of the line policy on val+test scores of a run")
    cv.add_argument("--name", action="append", required=True, help="result name, e.g. pcb1-knn-dinov2_b-672")
    cv.add_argument("--k", type=int, action="append", help="folds (default: 2 and 5)")
    cv.add_argument("--repeats", type=int, default=50)
    cv.add_argument("--out", default="results")
    po = sub.add_parser("position", help="pcb1 investigation: position-aware scores from saved maps, cross-validated")
    po.add_argument("--name", action="append", required=True, help="knn model name, e.g. pcb1-knn-dinov2_b-672")
    po.add_argument("--dump", action="store_true", help="compute the val/test maps first (needs the model and the data)")
    po.add_argument("--device", default="")
    po.add_argument("--k", type=int, default=5)
    po.add_argument("--repeats", type=int, default=50)
    po.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    if args.cmd == "extract":
        data.extract(Path(args.root))
    elif args.cmd == "fetch":
        data.fetch(Path(args.root), args.category)
    elif args.cmd == "run":
        from .run import run
        for c in args.category:
            for m in args.method:
                res = run(args.root, c, m, out_dir=args.out, coreset_ratio=args.coreset_ratio, max_train=args.max_train,
                          size=args.size, tag=args.tag, backbone=args.backbone, long_side=args.long_side,
                          device=args.device, batch_size=args.batch_size, model_size=args.model_size,
                          steps=args.steps)
                print(json.dumps({"category": c, "method": m, "val": res["val"], "fit_s": res["fit_seconds"],
                                  "ms": res["predict_ms_per_image"]}))
    elif args.cmd == "export":
        from .export import run as export_run
        for c in args.category:
            export_run(args.root, c, out_dir=args.out, threads=args.threads, tag=args.tag)
    elif args.cmd == "demo":
        from .demo_build import build
        print(build(args.root, args.out))
    elif args.cmd == "report":
        from .report import tables
        print(tables(args.out), end="")
    elif args.cmd == "cv":
        from .cv import cross_validate, pool
        for name in args.name:
            labels, scores = pool(Path(args.out) / f".{name}-scores.npz")
            res = {"name": name, "folds": [cross_validate(labels, scores, k, args.repeats) for k in args.k or [2, 5]]}
            (Path(args.out) / f"cv-{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            for f in res["folds"]:
                print(f"{name} k={f['k']} ({f['calibration_defects']} calibration defects): "
                      f"missed {f['missed_rate']:.3f} [{f['missed_rate_p05']:.3f}-{f['missed_rate_p95']:.3f}], "
                      f"good rejected {f['good_rejected_rate']:.3f}, review {f['review_rate']:.3f}")

    elif args.cmd == "position":
        from .position import VARIANTS, cross_validate_variant, dump_maps, pool_maps
        for name in args.name:
            path = Path(args.out) / f".{name}-maps.npz"
            if args.dump or not path.exists():
                dump_maps(args.root, name, out_dir=args.out, device=args.device)
            labels, maps = pool_maps(path)
            res = {"name": name, "variants": [cross_validate_variant(labels, maps, v, args.k, args.repeats) for v in VARIANTS]}
            (Path(args.out) / f"position-{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            for v in res["variants"]:
                print(f"{name} {v['variant']:8} missed {v['missed_rate']:.3f} [{v['missed_rate_p05']:.3f}-"
                      f"{v['missed_rate_p95']:.3f}], good rejected {v['good_rejected_rate']:.3f}, review {v['review_rate']:.3f} "
                      f"[{v['review_rate_p05']:.3f}-{v['review_rate_p95']:.3f}]")

if __name__ == "__main__":
    main()
