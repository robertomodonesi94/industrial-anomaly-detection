# industrial-anomaly-detection

Visual inspection of industrial parts with anomaly detection, trained only on **good** parts:
a classical OpenCV baseline against **PatchCore** (anomalib), experiments in **MLflow**, the model exported to
**ONNX INT8** and served on **CPU** with FastAPI and Docker.

**Live demo:** [huggingface.co/spaces/robertomodonesi/industrial-anomaly-detection](https://huggingface.co/spaces/robertomodonesi/industrial-anomaly-detection):
the ONNX INT8 model runs in your browser (onnxruntime-web), no server. The examples are the first test images in
file-name order, not picked by hand, so the demo also shows the model's mistakes (see capsules below).

## Data and protocol

- **VisA** (Amazon, [spot-diff](https://github.com/amazon-science/spot-diff)), licence **CC BY 4.0**. Three categories:
  `pcb1` (electronics), `capsules` (pharma), `cashew` (food).
- Official 1-class split: train = good images only. The official test set is cut in two stratified halves with a
  fixed seed: **val** chooses settings and the threshold, **test** is only reported.
- Metrics: image AUROC, pixel AUROC, and, at the threshold chosen on val (best F1), the two errors a production
  line counts: **missed defects** and **good parts rejected**.
- Baseline: a per-pixel Gaussian in Lab colour space (mean and spread of each pixel over the good images, z-score,
  smoothing). PatchCore: wide_resnet50_2 features (layers 2 and 3), 1% coreset, 9 neighbours.

## Results

#### Test split (reported once; threshold chosen on val)

| category | model | image AUROC baseline → PatchCore | pixel AUROC baseline → PatchCore | missed defects | good parts rejected |
|---|---|---|---|---|---|
| capsules | 300 train images, 384 px | 0.523 → **0.910** | 0.855 → **0.994** | 4/50 | 12/30 |
| cashew | 300 train images, 256 px | 0.671 → **0.952** | 0.876 → **0.994** | 2/50 | 5/25 |
| pcb1 | 904 train images, 256 px | 0.777 → **0.940** | 0.847 → **0.996** | 1/50 | 17/50 |

#### Tuning on val (the test split was not used to choose)

| category | variant | val image AUROC | val pixel AUROC | fit (s) | ms / image (PyTorch, CPU) |
|---|---|---|---|---|---|
| capsules | 542 images, 256 px | 0.719 | 0.985 | 944 | 120 |
| capsules | 300 images, 384 px (chosen) | 0.901 | 0.995 | 1625 | 428 |
| capsules | 300 images, 256 px | 0.789 | 0.979 | 328 | 161 |
| cashew | 300 images, 256 px (chosen) | 0.970 | 0.987 | 316 | 174 |
| pcb1 | 904 images, 256 px (chosen) | 0.961 | 0.995 | 2736 | 214 |
| pcb1 | 300 images, 384 px | 0.919 | 0.978 | 1590 | 419 |
| pcb1 | 300 images, 256 px | 0.916 | 0.981 | 344 | 141 |

#### ONNX on CPU (onnxruntime, test split)

| category | format | image AUROC | missed / rejected | latency mean (p95) ms | size MB |
|---|---|---|---|---|---|
| capsules | FP32 | 0.910 | 4/50 / 12/30 | 282.1 (389.9) | 184.4 |
| capsules | INT8 | 0.915 | 4/50 / 14/30 | 269.7 (283.6) | 110.3 |
| cashew | FP32 | 0.952 | 2/50 / 5/25 | 91.3 (94.4) | 137.2 |
| cashew | INT8 | 0.948 | 4/50 / 6/25 | 54.0 (58.8) | 63.1 |
| pcb1 | FP32 | 0.940 | 1/50 / 17/50 | 152.6 (160.4) | 213.2 |
| pcb1 | INT8 | 0.920 | 3/50 / 11/50 | 109.6 (123.7) | 139.1 |

Latency: batch 1, 4 CPU threads, after 3 warm-up runs.

Each run, with its parameters and metrics, is also logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).
`python -m iad report` rebuilds these tables from `results/*.json`.

In the browser (onnxruntime-web, 1 thread, headless Chromium) one image takes about 1-2 s for pcb1 and cashew and
3-4 s for capsules; the browser and Python scores agree within about 2%.

## What went wrong, and what I changed

1. **INT8 clipped every defect.** In the first INT8 model the anomaly maps of all defective images stopped at
   the same peak, 40.52. The static quantizer had also quantized the Gaussian blur convolution that smooths the anomaly map,
   and its calibration, done on good images only, set a range that cut every higher value. Fix: quantize only
   the backbone convolutions. Map peaks on two pcb1 defects went from 40.52 / 40.52 back to 61.66 / 66.18
   (FP32: 61.12 / 67.18). Lesson: calibrate on good data only if every quantized layer sees the same range on
   defects.
2. **More training images made capsules worse.** With all 542 training images, capsules val image AUROC dropped
   from 0.789 to 0.719, while pcb1 with all 904 images rose from 0.916 to 0.961. I did not find the cause; the
   setting is chosen per category on val, and capsules gained more from a higher resolution (384 px: 0.901).
3. **capsules rejects too many good parts.** At the val threshold, 12 of 30 good test images are rejected, and
   both good examples in the demo are flagged. Each image holds many capsules; my reading, not measured, is that
   normal differences in position and print between them push good images over the threshold. The val half has only 30 good images, so the threshold is noisy; a real
   line would set it on many more good parts, for a target miss rate.
4. **INT8 is not always faster.** INT8 cuts latency by 28-41% on pcb1 and cashew but only by 4% on capsules at
   384 px, where the backbone is no longer the whole cost; my guess, not profiled, is the nearest-neighbour search
   over 2.25 times more patches. INT8 also cost pcb1 two more missed defects (3/50 against 1/50).
5. **The heat map painted the whole board red.** A min-max scale stretches any map to the full colour range,
   good parts included. The map now goes from the image median to the larger of its peak and the threshold, so a
   good part stays cool and only the region above the threshold turns red.

## Limits

- Three categories out of twelve, one seed, test halves of 75-100 images: differences of 0.01-0.02 AUROC are noise.
- The pcb1 model is 139 MB (the memory bank of 904 images), a long first download in the browser demo.
- Latency measured on a 4-core cloud VM, not on edge hardware.

## Quick start

```bash
pip install -e ".[train,export,api,dev]"
curl -O https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar   # 1.9 GB, into data/visa
python -m iad --root data/visa extract                  # checks the published SHA-256, then extracts
python -m iad --root data/visa run --category pcb1 --method baseline
python -m iad --root data/visa run --category pcb1 --method patchcore --tag n904   # all 904 good images, 256 px
python -m iad --root data/visa export --category pcb1 --tag n904   # ONNX FP32 + INT8, metrics, CPU latency
uvicorn iad.api:app                                     # POST an image to /inspect/pcb1 or /heatmap/pcb1
docker build -t iad . && docker run -p 8000:8000 iad    # the same API, onnxruntime only (no torch)
python -m iad --root data/visa demo                     # the static Hugging Face Space, in build/space
```

## Repository

| path | what |
|---|---|
| `src/iad/data.py` | VisA download check, official split, val/test halves |
| `src/iad/baseline.py`, `patchcore.py` | the two methods |
| `src/iad/run.py`, `metrics.py` | fit, threshold on val, metrics on test, MLflow logging |
| `src/iad/export.py` | ONNX export, INT8 static quantization, latency |
| `src/iad/serve.py`, `api.py`, `Dockerfile` | CPU inference service |
| `demo/`, `src/iad/demo_build.py` | browser demo (Hugging Face static Space) |
| `results/` | every run's JSON, source of the tables above |

## Licence

Code: MIT. VisA data: CC BY 4.0, © Amazon; not redistributed here (the demo shows 15 resized test images with
attribution). anomalib: Apache 2.0. onnxruntime-web: MIT.
