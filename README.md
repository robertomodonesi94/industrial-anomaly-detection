# industrial-anomaly-detection

Visual inspection of industrial parts with anomaly detection, trained only on **good** parts:
a classical OpenCV baseline against **PatchCore** (anomalib), experiments in **MLflow**, the model exported to
**ONNX INT8** and served on **CPU** with FastAPI and Docker.

**Live demo:** [huggingface.co/spaces/robertomodonesi/industrial-anomaly-detection](https://huggingface.co/spaces/robertomodonesi/industrial-anomaly-detection):
the ONNX INT8 model runs in your browser (onnxruntime-web), no server.

> Work in progress: first results below; resolution, training size and the INT8 benchmark are still being tuned on
> the validation split.

## Data and protocol

- **VisA** (Amazon, [spot-diff](https://github.com/amazon-science/spot-diff)), licence **CC BY 4.0**. Categories so far:
  `pcb1` (electronics), `capsules` (pharma), `cashew` (food).
- Official 1-class split: train = good images only. The official test set is cut in two stratified halves with a
  fixed seed: **val** chooses thresholds and settings, **test** is only reported.
- Metrics: image AUROC, pixel AUROC, and at the threshold chosen on val (best F1) the two errors a line counts:
  **missed defects** and **good parts rejected**.

## Quick start

```bash
pip install -e ".[train,export,api,dev]"
curl -O https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar   # 1.9 GB, into data/visa
python -m iad --root data/visa extract                  # checks the published SHA-256, then extracts
python -m iad --root data/visa run --category pcb1 --method baseline --method patchcore
python -m iad --root data/visa export --category pcb1   # ONNX FP32 + INT8, metrics and CPU latency of both
uvicorn iad.api:app                                     # POST an image to /inspect/pcb1 or /heatmap/pcb1
```

## Licence

Code: MIT. VisA data: CC BY 4.0, © Amazon; not redistributed here. anomalib: Apache 2.0.
