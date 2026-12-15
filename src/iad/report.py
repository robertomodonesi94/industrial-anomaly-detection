"""Markdown tables for the README, built only from results/*.json (no number is typed by hand)."""
from __future__ import annotations

import json
from pathlib import Path


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _f(x: float) -> str:
    return f"{x:.3f}"


def tables(out_dir: str = "results") -> str:
    out = Path(out_dir)
    onnx = {p.name.removesuffix("-onnx.json"): _load(p) for p in sorted(out.glob("*-onnx.json"))}
    lines = ["### Test split (reported once; threshold chosen on val)", "",
             "| category | model | image AUROC baseline → PatchCore | pixel AUROC baseline → PatchCore "
             "| missed defects | good parts rejected |",
             "|---|---|---|---|---|---|"]
    for cat, ox in onnx.items():
        base = _load(out / f"{cat}-baseline.json")
        pc = _load(out / f"{ox['model']}.json")
        p = pc["params"]
        t = pc["test"]
        lines.append(f"| {cat} | {p['n_train']} train images, {p['image_size']} px "
                     f"| {_f(base['test']['image_auroc'])} → **{_f(t['image_auroc'])}** "
                     f"| {_f(base['test']['pixel_auroc'])} → **{_f(t['pixel_auroc'])}** "
                     f"| {t['missed_defects']}/{t['defects']} | {t['good_rejected']}/{t['good']} |")

    lines += ["", "### Tuning on val (the test split was not used to choose)", "",
              "| category | variant | val image AUROC | val pixel AUROC | fit (s) | ms / image (PyTorch, CPU) |",
              "|---|---|---|---|---|---|"]
    for cat in onnx:
        for p in sorted(out.glob(f"{cat}-patchcore*.json")):
            r = _load(p)
            pr = r["params"]
            chosen = " (chosen)" if p.stem == onnx[cat]["model"] else ""
            lines.append(f"| {cat} | {pr['n_train']} images, {pr['image_size']} px{chosen} "
                         f"| {_f(r['val']['image_auroc'])} | {_f(r['val']['pixel_auroc'])} "
                         f"| {r['fit_seconds']:.0f} | {r['predict_ms_per_image']:.0f} |")

    lines += ["", "### ONNX on CPU (onnxruntime, test split)", "",
              "| category | format | image AUROC | missed / rejected | latency mean (p95) ms | size MB |",
              "|---|---|---|---|---|---|"]
    for cat, ox in onnx.items():
        for fmt in ("fp32", "int8"):
            r = ox[fmt]
            t = r["test"]
            lines.append(f"| {cat} | {fmt.upper()} | {_f(t['image_auroc'])} "
                         f"| {t['missed_defects']}/{t['defects']} / {t['good_rejected']}/{t['good']} "
                         f"| {r['latency_ms']['mean']} ({r['latency_ms']['p95']}) | {r['size_mb']} |")
    threads = {ox["threads"] for ox in onnx.values()}
    lines += ["", f"Latency: batch 1, {', '.join(map(str, sorted(threads)))} CPU threads, after 3 warm-up runs."]
    return "\n".join(lines) + "\n"
