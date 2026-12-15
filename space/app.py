"""Hugging Face Space: pick a part type, upload a photo (or use an example), see the decision and the heat map.

Runs the same ONNX INT8 models and thresholds as the API (models/manifest.json), on the free CPU of Spaces.
"""
import json
from pathlib import Path

import gradio as gr
import numpy as np

from iad.images import overlay
from iad.serve import Inspector

HERE = Path(__file__).parent
inspector = Inspector(HERE / "models")
EXAMPLES = sorted(str(p) for p in (HERE / "examples").glob("*.png")) if (HERE / "examples").exists() else []
NOTES = json.loads((HERE / "examples" / "notes.json").read_text()) if (HERE / "examples" / "notes.json").exists() else {}


def run(category: str, image: np.ndarray):
    if image is None:
        return None, "Upload an image."
    import cv2
    size = int(inspector.manifest[category].get("size", 256))
    rgb = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    result, rgb, amap = inspector.inspect(category, rgb)
    verdict = "DEFECT" if result["defective"] else "OK"
    text = (f"**{verdict}** — score {result['score']:.2f}, threshold {result['threshold']:.2f} "
            f"(chosen on validation images). Red = above the threshold.")
    return overlay(rgb, amap, result["threshold"]), text


with gr.Blocks(title="Industrial anomaly detection (VisA)") as demo:
    gr.Markdown("# Visual inspection with PatchCore\nTrained only on good parts of the VisA dataset (CC BY 4.0). "
                "ONNX INT8 on CPU. Code and results: "
                "[github.com/robertomodonesi94/industrial-anomaly-detection]"
                "(https://github.com/robertomodonesi94/industrial-anomaly-detection)")
    with gr.Row():
        with gr.Column():
            cat = gr.Dropdown(inspector.categories, value=(inspector.categories or [None])[0], label="Part type")
            img = gr.Image(type="numpy", label="Photo")
            btn = gr.Button("Inspect")
        with gr.Column():
            out_img = gr.Image(label="Heat map")
            out_txt = gr.Markdown()
    if EXAMPLES:
        gr.Examples([[NOTES.get(Path(e).name, {}).get("category", cat.value), e] for e in EXAMPLES], [cat, img])
    btn.click(run, [cat, img], [out_img, out_txt])

if __name__ == "__main__":
    demo.launch()
