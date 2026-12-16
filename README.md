# industrial-anomaly-detection

Visual inspection of industrial parts with anomaly detection, trained only on **good** parts, on three VisA
categories (`pcb1` electronics, `capsules` pharma, `cashew` food).

- **v2 (current):** DINOv2-B patch features and a kNN memory bank at 672 px, trained on a Kaggle T4 GPU, with a
  **three-zone line policy**: OK, manual check, defect. Measured with repeated cross-validation:
  about **1% of defects pass** unnoticed, 1-2% of good parts are thrown away, and the manual-check share is
  16% (cashew), 26% (capsules) and 46% (pcb1).
- **v1:** a classical OpenCV baseline against **PatchCore** (anomalib), experiments in **MLflow**, the model exported
  to **ONNX INT8** and served on **CPU** with FastAPI and Docker. It missed 1-4 defects in 50 and rejected up to a
  third of the good parts: not good enough for a line, hence v2.

**Live demo:** [huggingface.co/spaces/robertomodonesi/industrial-anomaly-detection](https://huggingface.co/spaces/robertomodonesi/industrial-anomaly-detection):
the v1 ONNX INT8 model runs in your browser (onnxruntime-web), no server, also on your own images. For the examples,
the page also shows the v2 output, computed offline with the same model (v2 is too heavy for a browser). The examples
are the first test images in file-name order, not picked by hand, so they show mistakes too: v2 passes one of the
three pcb1 defects (bent pins; the heat map finds them, but the score is just below `t_accept`), rejects one of the two
good capsules images, and sends two of the three cashew defects to manual check.

## v2: results

#### The line policy

A single threshold trades missed defects against good parts thrown away, and v1 lost on both. v2 uses two
thresholds chosen on the calibration data: below `t_accept` (the lowest score of a defective calibration image) the part is OK; at or
above `t_reject` (just above the highest score of a good calibration image) it is rejected; in between, a person
checks it. So on calibration data no defect passes and no good part is thrown away without a check; the cost is the
manual-check share.

#### Main result: repeated cross-validation (DINOv2-B, 672 px)

| category | defects that pass | good parts thrown away | manual check |
|---|---|---|---|
| pcb1 | 1.2% | 1.2% | 46% |
| capsules | 1.2% | 2.0% | 26% |
| cashew | 1.2% | 2.4% | 16% |

Val and test pooled (100 defective and 50-100 good images per category), 5 stratified folds, 50 repeats: thresholds
on 4 folds (80 defects), counts on the fifth. The model is fixed; only the thresholds move. With 2 folds (50
calibration defects, like a single val/test split) the pass rate is 1.5-2.0%. That is the expected order: with n
calibration defects, a new defect falls below the lowest of them with probability about 1/(n+1), so "zero missed"
on calibration cannot promise zero on new parts. Allowing 1 calibration defect below `t_accept` lowers the pcb1
manual check from 46% to 33% at 2.4% passed. `python -m iad cv` reproduces the table from `results/`.

#### Single val/test split (test reported once, after the choice of model on val)

| category | image AUROC v1 → v2 | pixel AUROC v1 → v2 | defects that pass v1 → v2 | good thrown away v1 → v2 | manual check (v2) |
|---|---|---|---|---|---|
| pcb1 | 0.940 → 0.946 | 0.996 → 0.995 | 1/50 → 3/50 | 17/50 → 6/50 | 6% |
| capsules | 0.910 → **0.977** | 0.994 → 0.975 | 4/50 → **0/50** | 12/30 → **2/30** | 17% |
| cashew | 0.952 → **0.982** | 0.994 → 0.997 | 2/50 → **0/50** | 5/25 → **1/25** | 16% |

v1 used one threshold (best F1 on val), v2 the line policy. On pcb1 val was almost perfect (AUROC 0.993, no
defect passed) and test was not: 3 defects passed. 50 defects per half are too few to set the thresholds, which is
why the cross-validation above is the main number. Every defective image of VisA was already in val or in test,
so a fresh test set does not exist.

#### Choosing the model on val (val image AUROC / pixel AUROC / manual check / ms per image on a T4)

| backbone, long side | pcb1 | capsules | cashew |
|---|---|---|---|
| DINOv2-S, 448 px | 0.938 / 0.996 / 64% / 55 | 0.915 / 0.992 / 65% / 39 | 0.970 / 0.997 / 21% / 52 |
| DINOv2-B, 448 px | 0.964 / 0.995 / 45% / 109 | 0.941 / 0.992 / 66% / 81 | 0.979 / 0.996 / 23% / 112 |
| **DINOv2-B, 672 px (chosen)** | **0.993 / 0.998 / 11% / 332** | **0.979 / 0.994 / 21% / 232** | **0.991 / 0.997 / 11% / 334** |
| DINOv2-B, 896 px | 0.982 / 0.998 / 40% / 814 | 0.968 / 0.992 / 36% / 512 | 0.986 / 0.997 / 15% / 819 |
| DINOv2-L, 672 px | 0.991 / 0.997 / 17% / 620 | 0.958 / 0.992 / 29% / 476 | 0.973 / 0.994 / 32% / 701 |
| WideResNet-50, 448 px | 0.995 / 0.999 / 13% / 542 | 0.724 / 0.993 / 72% / 232 | 0.988 / 0.966 / 13% / 365 |
| v1 PatchCore (image AUROC only) | 0.961 | 0.901 | 0.970 |

EfficientAD-S (anomalib model, 70k steps, 256 px) on pcb1: val image AUROC 0.974, pixel AUROC 0.997, manual check
25%, below DINOv2-B 672; the other EfficientAD runs did not fit in the GPU time (see below).

One setting for all three categories: WideResNet-50 is marginally better on pcb1 val (0.995 against 0.993, noise
at 100 images) and fails on capsules. All training images, 10% greedy coreset of the patch features (memory bank:
156k, 83k and 95k patches of 768 values), aspect ratio kept (pcb1 504x672, capsules 448x672, cashew 616x672),
anomaly map smoothed with a Gaussian (sigma 4), image score = map maximum. Latency: Kaggle T4, batch 8, kNN search
included; fit (features of 450-904 images and coreset) 8-16 minutes. The GPU runs are Kaggle jobs launched from
`tools/kaggle_job.py`; every result is in `results/`.

## Checks after v2 (December 2026)

Three follow-up checks, all on CPU (4-core cloud VM); every number is in `results/`.

**1. A category never used before, with few images.** pcb2, first 100 good training images only:

| | val image AUROC | test image AUROC | manual check (test, three zones) | fit | per image |
|---|---|---|---|---|---|
| OpenCV baseline | 0.876 | **0.934** | 74% | 2 s | |
| PatchCore (WideResNet-50, 256 px, 100 images) | 0.862 | 0.882 | 82% | 67 s | 130 ms |

With 100 images PatchCore is below the 40-line baseline on test: the memory bank is too small to cover normal
variation. On pcb1, with all 904 images, it was the other way round (0.961 against 0.78). Export of the pcb2 model:
INT8 is 1.8 times faster (71 to 39 ms) and 3 times smaller (112 to 38 MB) at the same AUROC (0.882 / 0.889), but it
moves the scores of good parts and sends more of them to the manual check (82% to 92%).

**2. Why INT8 clipped the defect maps in v1** (`tools/quant_bug.py`). Quantizing the blur convolution as well as the
backbone does not clip the maps by itself. It clips them when the calibration images are inside the memory bank:
their patches find themselves, so their maps are near zero and the INT8 range of the blur is set far too low.

| model, calibration images | defect maps at the same peak | median peak, defects / good |
|---|---|---|
| pcb1, all 904 images in the bank, calibrated on 32 of them | **50 / 50** | 30.95 / 30.95 |
| pcb2, 100 images in the bank, calibrated on 32 of them | **49 / 50** | 33.05 / 33.05 |
| pcb2, 100 images in the bank, calibrated on 32 others | 1 / 50 | 41.66 / 34.19 |

Image AUROC hardly moves in any of these cases (0.886-0.92): only the maps show the bug. The fix of v1 (backbone
only) stays; the stronger rule is to calibrate on good images the model was not fitted on.

**3. pcb1: can the manual check go down without passing more defects?** On pcb1 70 of the 100 good images have their
map peak in the outer band of the image (the background around the board), against 30 of the 100 defects: the false
alarms come mostly from places that vary a lot between good parts. Three image scores, fixed before looking at the
results (`iad/position.py`): the map maximum (v2), the maximum of the map minus the mean map of good parts, and the
maximum of a per-position z-score (map minus mean, divided by the standard deviation of good parts). The mean and
deviation maps are computed inside the repeated cross-validation, from the good parts of the calibration folds only;
the model is not refitted. All three categories, 5 folds x 50 repeats:

| | missed defects | good parts rejected | manual check |
|---|---|---|---|
| pcb1: max / minus mean / **z-score** | 1.1% / 1.2% / 1.2% | 1.2% / 1.2% / **7.2%** | 46% / 45% / **24%** |
| capsules | 1.2% / 1.2% / 1.1% | 2.0% / 2.1% / **4.6%** | 26% / 44% / **21%** |
| cashew | 1.2% / 1.1% / 1.2% | 2.4% / 2.5% / **8.9%** | 16% / 11% / **4%** |

The z-score moves parts from the manual check to automatic rejection in all three categories, without passing more
defects: on pcb1 it halves the manual check, and 6 more good parts in 100 are thrown away. On this half-defective
mix that is 22 fewer manual checks per 100 parts for 3 more good parts lost. A trade, not a free gain: on a real line,
with few defects, it depends on the cost of a check against the cost of a good part. Subtracting the
mean helps cashew and hurts capsules: dropped. The default stays the map maximum; the z-score is an option. Every
image had already been seen, so these figures carry some selection bias; the same direction in three categories,
two of them not used to design the idea, is the evidence. Not tried: a foreground mask, which would remove the
background directly.

## v1: details

### Data and protocol

- **VisA** (Amazon, [spot-diff](https://github.com/amazon-science/spot-diff)), licence **CC BY 4.0**. Three categories:
  `pcb1` (electronics), `capsules` (pharma), `cashew` (food).
- Official 1-class split: train = good images only. The official test set is cut in two stratified halves with a
  fixed seed: **val** chooses settings and the threshold, **test** is only reported.
- Metrics: image AUROC, pixel AUROC, and, at the threshold chosen on val (best F1), the two errors a production
  line counts: **missed defects** and **good parts rejected**.
- Baseline: a per-pixel Gaussian in Lab colour space (mean and spread of each pixel over the good images, z-score,
  smoothing). PatchCore: wide_resnet50_2 features (layers 2 and 3), 1% coreset, 9 neighbours.

### Results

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

v1:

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

v2:

6. **One test split was too noisy to judge the policy.** pcb1 had no missed defect on val and 3 of 50 on test.
   The thresholds are extremes (lowest defect, highest good part), and an extreme of 50 values moves a lot between
   halves. Fix: repeated cross-validation on val and test pooled, with the model fixed (`iad/cv.py`).
7. **Bigger was not better.** 896 px and DINOv2-L both scored lower on val than DINOv2-B at 672 px, at 2-2.5 times the
   cost. My reading, not tested: DINOv2 sees 14-pixel patches and was trained on smaller images, so at 896 px each
   patch holds less context and the nearest-neighbour distances get noisier.
8. **The CNN that won on pcb1 collapsed on capsules.** WideResNet-50 features: 0.995 on pcb1, 0.724 on capsules. One
   setting for all categories avoids picking per category on 100 val images.
9. **EfficientAD did not fit in the GPU budget.** Training is 70k steps at batch 1: about 4 hours per category for the
   small model and 8.5 for the medium one on a T4. Six runs in one job hit Kaggle's 12-hour limit after the first;
   that one, pcb1 small, was below DINOv2-B on val, so I stopped there.
10. **Out of GPU memory on the largest bank.** The kNN distance matrix of 4096 queries against the 212k-patch bank of
    WideResNet-50 on pcb1 needed 3.25 GB at once. Fix: the query chunk now scales with the bank size, so the matrix
    stays near 1 GB.

## Limits

- Three categories out of twelve, one seed, 100 defective images per category: differences of 0.01-0.02 AUROC are
  noise, and pass rates of about 1% rest on a handful of images.
- pcb1 needs a manual check of almost half the parts to keep the pass rate near 1%: a few defects score like good
  parts and one good part scores like a defect. The per-position z-score halves that check at the cost of more good
  parts rejected (see *Checks after v2*). A better model for pcb1 would have to be chosen with nested
  cross-validation, because every image has now been seen.
- v2 needs a GPU for practical speed and a memory bank of 240-480 MB per category; its CPU latency is not measured.
  The browser demo shows v2 only for the fixed examples.
- v1 latency measured on a 4-core cloud VM, not on edge hardware; the v1 pcb1 model is 139 MB, a long first
  download in the browser demo.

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
# v2 (a GPU is advised; the runs in results/ are Kaggle T4 jobs started with tools/kaggle_job.py)
python -m iad --root data/visa fetch --category pcb1    # streams the archive, extracts one category, checks SHA-256
python -m iad --root data/visa run --category pcb1 --method knn --backbone dinov2_b --long-side 672 --coreset-ratio 0.1
python -m iad cv --name pcb1-knn-dinov2_b-672           # cross-validation of the line policy on val+test scores
python -m iad --root data/visa position --name pcb1-knn-dinov2_b-672 --device cpu   # position-aware scores, cross-validated
python tools/quant_bug.py --root data/visa --category pcb1   # INT8 with the blur quantized too: the v1 bug
```

## Repository

| path | what |
|---|---|
| `src/iad/data.py` | VisA download check, official split, val/test halves |
| `src/iad/baseline.py`, `patchcore.py` | the two v1 methods |
| `src/iad/knn.py`, `efficientad.py` | v2: DINOv2 / WideResNet kNN, EfficientAD training loop |
| `src/iad/run.py`, `metrics.py` | fit, thresholds on val, metrics on test, line policy, MLflow logging |
| `src/iad/cv.py` | repeated cross-validation of the line policy |
| `src/iad/position.py`, `tools/quant_bug.py` | checks after v2: position-aware scores, the INT8 clipping bug |
| `tools/kaggle_job.py` | runs on a Kaggle GPU: push a job, poll it, fetch its results |
| `src/iad/export.py` | ONNX export, INT8 static quantization, latency |
| `src/iad/serve.py`, `api.py`, `Dockerfile` | CPU inference service |
| `demo/`, `src/iad/demo_build.py`, `demo_v2.py` | browser demo (Hugging Face static Space), v2 example outputs |
| `results/` | every run's JSON, source of the tables above |

## Licence

Code: MIT. VisA data: CC BY 4.0, © Amazon; not redistributed here (the demo shows 15 resized test images with
attribution). anomalib: Apache 2.0. DINOv2 weights: Apache 2.0, via timm. onnxruntime-web: MIT.
