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
    r = sub.add_parser("run", help="fit on train, threshold on val, report on test")
    r.add_argument("--category", action="append", choices=data.CATEGORIES, required=True)
    r.add_argument("--method", action="append", choices=["baseline", "patchcore"], required=True)
    r.add_argument("--coreset-ratio", type=float, default=0.01)
    r.add_argument("--max-train", type=int, default=0, help="only the first N training images (quick checks)")
    r.add_argument("--size", type=int, default=256, help="input side in pixels (images are resized to size x size)")
    r.add_argument("--tag", default="", help="suffix of the result and model names, for variants")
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
    args = ap.parse_args(argv)

    if args.cmd == "extract":
        data.extract(Path(args.root))
    elif args.cmd == "run":
        from .run import run
        for c in args.category:
            for m in args.method:
                res = run(args.root, c, m, out_dir=args.out, coreset_ratio=args.coreset_ratio, max_train=args.max_train,
                          size=args.size, tag=args.tag)
                print(json.dumps({"category": c, "method": m, "test": res["test"], "fit_s": res["fit_seconds"],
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


if __name__ == "__main__":
    main()
