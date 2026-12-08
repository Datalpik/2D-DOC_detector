# 2D-DOC detector (YOLO fine-tuning)

Fine-tune a **locally stored, pretrained Ultralytics YOLO detection checkpoint** to detect
**2D-DOC** codes (French visible electronic seals, Data Matrix ECC200) on PDF pages and scanned
document images. The model returns a bounding box and a confidence score per code.

> **Scope: detection only.** This project locates codes. It does **not** decode the Data Matrix and
> does **not** verify the 2D-DOC signature. A detection does not guarantee that the code is
> decodable (blur, low resolution, damage) or valid. Decoding/verification belong to a separate step
> that you run on the detected crops.

> **Status.** The infrastructure is complete and unit-tested, and an end-to-end smoke test has run
> on synthetic data with an *untrained* network. **No trained 2D-DOC model and no performance figure is
> shipped.** You must provide a real annotated dataset and the pretrained weights, then train and
> evaluate yourself.

## Contents

1. [Requirements and installation](#1-requirements-and-installation)
2. [Local weights (no downloads)](#2-local-weights-no-downloads)
3. [Dataset preparation and validation](#3-dataset-preparation-and-validation)
4. [Training](#4-training)
5. [Augmentation](#5-augmentation)
6. [Evaluation](#6-evaluation)
7. [Inference on a PDF or an image](#7-inference-on-a-pdf-or-an-image)
8. [Tiled inference for small codes](#8-tiled-inference-for-small-codes)
9. [Tests and smoke test](#9-tests-and-smoke-test)
10. [Project layout](#10-project-layout)
11. [Design notes and assumptions](#11-design-notes-and-assumptions)
12. [Limitations](#12-limitations)

## 1. Requirements and installation

* Python **3.11+** (developed and tested on 3.13), Windows/Linux/macOS.
* A CUDA GPU is recommended for training; CPU works for small experiments and inference.

```bash
python -m venv .venv
# Linux/macOS:  source .venv/bin/activate
# Windows:      .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch **first** following <https://pytorch.org/get-started/locally/>
(e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`), then run
`pip install -r requirements.txt`. Check with `python -c "import torch; print(torch.cuda.is_available())"`.

Versions the project was developed and tested with: ultralytics 8.4.230, torch 2.15.0 (CPU),
PyMuPDF 1.28, OpenCV, NumPy 2.4, Matplotlib 3.11. The exact versions of every run are written to
`training_config.json` (see below).

Internet access is only needed for `pip install`. Afterwards, loading, training, evaluation and
inference are fully offline: the code sets `YOLO_OFFLINE=1` before Ultralytics is imported, never
downloads weights, and loads every checkpoint from the exact path you give it.

## 2. Local weights (no downloads)

You download the pretrained checkpoint **manually** and place it where `configs/training.yaml` says:

```yaml
model:
  weights: weights/yolo26n.pt      # any detection checkpoint supported by your Ultralytics version
  image_size: 1024
```

Before training, the checkpoint is verified: it must exist, be a non-empty readable `.pt` file, load with the
installed Ultralytics, and be a **detection** model. Otherwise the run stops with an explanatory message,
for example:

```
ERROR | Checkpoint not found: .../weights/yolo26n.pt
This project never downloads weights. Download the file manually, place it at that
location (or change the path in the YAML configuration / command line) and retry.
```

* The default is `yolo26n.pt` (nano, lightweight, suited to one GPU). YOLO26 requires a recent Ultralytics
  (the installed 8.4.230 ships the YOLO26 definitions). To use another family/size (e.g. `yolo11n.pt`,
  `yolo26s.pt`) just change `model.weights`. **Nothing is substituted silently.**
* If a checkpoint is incompatible with your Ultralytics release you get an error naming the cause;
  upgrade Ultralytics (`pip install -U ultralytics`) or use a matching checkpoint.
* Evaluation and inference accept only **fine-tuned 2D-DOC checkpoints** (one class named `2d_doc`),
  i.e. the `best.pt` / `last.pt` written by training; passing the COCO-pretrained file is rejected.
* All checkpoint paths are configurable: `model.weights` (training),
  `checkpoint` in `configs/inference.yaml`, or `--weights` / `--checkpoint` on the command line.

## 3. Dataset preparation and validation

See [`dataset/README.md`](dataset/README.md) for the detailed annotation guide. In short:

```
dataset/images/{train,val,test}/*.png|jpg|tif      dataset/labels/{train,val,test}/*.txt
```

Each label line is `0 x_center y_center width height` (normalised to 0-1); pages without a code get an
**empty** label file (negatives are essential and are never discarded).

Render PDFs to page images with the same renderer used for inference:

```bash
python scripts/pdf_to_images.py --input raw_pdfs/ --output to_annotate/ --dpi 300
```

Validate before every training run:

```bash
python -m src.dataset.validate_dataset --config configs/dataset.yaml --json-report outputs/validation.json
```

It checks label files (existence, 5 values, class ids, ranges, boxes inside the image), reports corrupt
images, accepts empty labels, and detects exact duplicates and near-duplicates (difference hash), flagging
**leakage across train/val/test**. Exit code: `0` OK, `1` errors found, `2` configuration problem.

## 4. Training

```bash
# 1) check checkpoint + dataset + effective arguments without training
python -m src.training.train --config configs/training.yaml --dry-run

# 2) fine-tune
python -m src.training.train --config configs/training.yaml

# overrides from the command line
python -m src.training.train --config configs/training.yaml --epochs 50 --batch-size 4 --imgsz 1280 --device 0 --lr0 0.0005
python -m src.training.train --config configs/training.yaml --weights weights/yolo26s.pt --name exp_s

# resume an interrupted run (latest last.pt of output.project/output.name*, or give a path)
python -m src.training.train --config configs/training.yaml --resume
python -m src.training.train --config configs/training.yaml --resume runs/2d_doc/fine_tuning/weights/last.pt
```

Configurable (YAML `configs/training.yaml` or CLI): weights, image size, epochs, batch size, learning rates,
optimizer (AdamW by default; an explicit optimizer is needed for `lr0` to be honoured), early-stopping
`patience`, device (`auto` = first GPU else CPU), workers, seed, AMP (GPU only), `close_mosaic`.

Outputs in `runs/2d_doc/fine_tuning/` (`fine_tuning2`, ... if the directory exists, unless `--exist-ok`):

| File | Content |
| --- | --- |
| `weights/best.pt`, `weights/last.pt` | checkpoints. `best` is selected on the **validation** split |
| `results.csv`, plots | per-epoch losses and validation metrics |
| `training_config.json` | effective config, all Ultralytics arguments, pretrained checkpoint info, **software versions** |
| `training_summary.json` | best epoch and best validation metrics |
| `train.log` | log file |

Early stopping uses Ultralytics' `patience` on the validation fitness. The test split is never read during training.

`--resume` only works for an **interrupted** run (its `last.pt` still holds optimizer and epoch state; verified with a simulated
interruption). The `last.pt` of a run that finished or early-stopped is rejected with an explanation, because Ultralytics would otherwise
silently start an unrelated run on its default `coco8` dataset (and try to download it). To keep training from finished weights, start a
new run with `--weights <path/to/last.pt>`.

## 5. Augmentation

Two layers, both configured in the `augmentation:` section of `configs/training.yaml`:

1. **Geometric, handled by Ultralytics (boxes are transformed together with the image):**
   rotation ±5° (scan skew), translation ±10 %, scale 0.7-1.3, low-probability mosaic (0.3), with
   `perspective`, `shear`, flips, `mixup` and `erasing` set to 0. Rationale: documents are almost
   upright; mirroring does not occur in practice (and would mirror the code); perspective/random
   erasing/aggressive crops can destroy the Data Matrix module structure; heavy mosaic shrinks
   already small targets.
2. **Photometric / acquisition quality (`src/training/augmentations.py`):**
   contrast and brightness, slight Gaussian blur (3×3 only), JPEG artefacts (quality 40-90), mild
   Gaussian noise, resolution loss (down- then up-scaling by 0.6-0.9). These transformations never move
   pixels, so bounding boxes stay exactly aligned. They are injected into the Ultralytics pipeline just
   before the final format step (and re-installed after `close_mosaic` rebuilds it).

Disable everything for controlled experiments:

```bash
python -m src.training.train --config configs/training.yaml --no-augmentation
# or in YAML:  augmentation: { enabled: false }
# or only the custom layer:  augmentation: { photometric: { enabled: false } }
```

## 6. Evaluation

Evaluate the **fine-tuned** checkpoint once on the **held-out test split**:

```bash
python -m src.evaluation.evaluate --checkpoint runs/2d_doc/fine_tuning/weights/best.pt --output-dir eval_results
python -m src.evaluation.evaluate --checkpoint best.pt --conf 0.10 --iou 0.7 --match-iou 0.5
python -m src.evaluation.evaluate --checkpoint best.pt --tiling --tile-size 1024 --overlap 0.3
python -m src.evaluation.evaluate --checkpoint best.pt --split val        # for tuning thresholds/hyper-parameters
```

* `--conf`: operating confidence threshold (precision/recall/F1, FP/FN counts). Lower it to favour recall.
* `--iou`: NMS IoU threshold inside the model; `--match-iou`: IoU needed to count a detection as correct (default 0.5).
* mAP@0.5 and mAP@0.5:0.95 are computed over the full confidence ranking (`evaluation.map_conf`, default 0.001),
  independently of `--conf`, with a COCO-style 101-point AP implemented in `src/utils/metrics.py`
  (single class). They may differ slightly from the numbers printed by Ultralytics' own validator.

Outputs in `eval_results/`: `metrics.json`, `per_page.csv`, and galleries
`gallery_correct_detections.png`, `gallery_missed_codes.png`, `gallery_false_positives.png`,
`gallery_difficult_{low_resolution,rotated,faint,compressed}.png`
(green = correct, red = false positive, dashed orange = missed ground truth).

`metrics.json` includes precision, recall, F1, mAP50, mAP50-95, **FP per page, FN per page**, number of missed
codes, negative pages with a false alarm, inference time per page (mean/median/p95/max, model + tiling +
preprocessing, excluding PDF rendering and a warm-up call), recall per difficulty tag, and a recall /
FP-per-page sweep over confidence thresholds. A summary line warns whenever a code was missed, because
missing a real 2D-DOC is the costly failure.

Difficulty tags are **heuristics** (thresholds in `configs/inference.yaml`): small page or small code
(`low_resolution`), estimated skew ≥ 3° (`rotated`), low grey-level contrast inside the box (`faint`),
JPEG 8×8 blocking (`compressed`). Treat them as triage aids, not ground truth.

**Rule:** the test split is not used for hyper-parameter tuning, threshold selection or model selection.
Use `--split val` for those, then report the test results once. The script logs a warning to remind you.

## 7. Inference on a PDF or an image

```bash
# PDF: every page is rendered (300 DPI by default) and analysed
python -m src.inference.predict --input document.pdf --checkpoint runs/2d_doc/fine_tuning/weights/best.pt --output-dir outputs

# single image (PNG/JPEG/TIFF; multipage TIFF supported)
python -m src.inference.predict --input page.png --checkpoint best.pt --conf 0.15

# folder, specific pages, other DPI, optional enhancement (all off by default)
python -m src.inference.predict --input scans/ --pages 1,3-5 --dpi 200 --clahe --deskew
# scanned PDFs made of one full-page image: use the embedded raster instead of re-rendering
python -m src.inference.predict --input scan.pdf --use-embedded-images
```

Per input file it writes `outputs/<name>.json` and one annotated JPEG per page. A hand-written **illustration of the schema**
(not real model output) is in [`examples/example_output.json`](examples/example_output.json):

```json
{
  "input_filename": "invoice_2024_03.pdf",
  "model": {"checkpoint": "runs/2d_doc/fine_tuning/weights/best.pt", "sha256_16": "..."},
  "pages": [{
    "page_number": 1, "image_width": 2480, "image_height": 3508,
    "detections": [{"bbox": [1912.4, 2870.1, 2301.8, 3259.6], "confidence": 0.9132, "class_id": 0, "class_name": "2d_doc"}]
  }]
}
```

**Coordinate convention:** top-left origin, `bbox = [x_min, y_min, x_max, y_max]` in pixels of the original page image
(the PDF page rendered at `dpi`, or the input raster). With optional deskew, boxes are mapped back through the
inverse transform (the returned box is the axis-aligned enclosure of the mapped corners). Tile offsets are added
back before merging. Model identification is the checkpoint path, size, modification time and a SHA-256 prefix.

Python API:

```python
from src.inference.predict import Detector, TilingConfig
from src.preprocessing.pdf_reader import iter_pdf_pages

det = Detector("runs/2d_doc/fine_tuning/weights/best.pt", imgsz=1024, conf=0.2, tiling=TilingConfig(enabled=True))
for page in iter_pdf_pages("document.pdf", dpi=300):
    result = det.detect_page(page)
    print(page.page_number, [(d.bbox, d.confidence) for d in result.detections])
```

## 8. Tiled inference for small codes

A code that covers 1 cm of an A4 page is ~118 px at 300 DPI (2480×3508 px) but ~35 px after YOLO resizes the page to 1024 px.
Options: raise `image_size` (train *and* infer), and/or enable **tiling** (`--tiling`, or `tiling.enabled: true`):

* The page is cut into overlapping tiles (`tile_size`, `overlap`; default 1024 px, 25 %); each tile is run at native resolution.
* Detections are shifted back to page coordinates; tiles flush against page borders so codes near the edge are not cut.
* Boxes touching an *inner* tile boundary (possibly cut codes) are dropped (`drop_border_boxes`); they are found whole
  by the neighbouring tile thanks to the overlap, which must be larger than the largest expected code.
* A full-page pass is added (`include_full_page`) to catch codes larger than a tile.
* All detections are merged with NMS (`merge_iou`, plus a containment test) to avoid duplicates.

Train on data whose scale matches what the model will see at inference (tiles or full-page), and compare tiled vs full-page on the
**validation** split before choosing. Tiling multiplies inference time by the number of tiles and can add false positives.

## 9. Tests and smoke test

```bash
python -m pytest -q                 # unit tests: no network, no pretrained weights, no GPU
python scripts/smoke_test.py        # end-to-end plumbing check (see below)
```

Unit tests cover PDF rendering, preprocessing and coordinate mapping, label validation (including corrupt images, duplicates and
leakage), box conversion/IoU/NMS/AP, tiling and merging, inference JSON output, checkpoint verification, augmentation
and evaluation aggregation.

`scripts/smoke_test.py` fabricates a tiny **synthetic** dataset and an **untrained** YOLO26n checkpoint built from the Ultralytics YAML
(no download), then runs validate → train (1 epoch, CPU) → evaluate → predict (PDF with tiling, image). It proves the pipeline runs;
its metrics are meaningless (zeros are expected) and say nothing about real performance.

## 10. Project layout

```
configs/            dataset.yaml  training.yaml  inference.yaml
dataset/            README.md (annotation guide); put images/ and labels/ here
examples/           example_output.json (schema illustration)
scripts/            pdf_to_images.py  smoke_test.py
src/preprocessing/  pdf_reader.py (PDF/image loading)  image_processing.py (enhancement + coordinate mapping)
src/dataset/        validate_dataset.py
src/training/       train.py  augmentations.py
src/evaluation/     evaluate.py
src/inference/      predict.py (full-page and tiled inference, JSON export)
src/utils/          common.py  metrics.py  model_io.py (local checkpoint checks)  visualization.py
tests/              pytest suite
weights/            put pretrained .pt files here (git-ignored)
```

## 11. Design notes and assumptions

* Single class `2d_doc`; images are loaded as 8-bit BGR; grayscale/16-bit/alpha inputs are normalised.
* Preprocessing is **off by default** (the raw image is the baseline). Enhancement never changes image size.
  Use the same options at training-data creation and inference time if you enable them.
* PDF pages are rendered with PyMuPDF (RGB, no alpha) at the requested DPI; pixmaps cover the whole page, so sizes can differ by 1 px
  from `pt × dpi/72`. Direct extraction of embedded images is optional and applied only to pages that are exactly one upright full-page
  raster; otherwise rendering is used. Embedded extraction yields the scan's own pixel grid (its DPI, not `--dpi`), so train and infer with the same choice.
* Ultralytics' automatic checks that could go online are disabled (`YOLO_OFFLINE=1`). Its AMP check builds a model from the YAML
  and downloads nothing. Plot fonts, if missing locally, may make Ultralytics try to fetch them; set `training.plots: false` to avoid it on a
  machine without internet access.
* Where the pretrained architecture has a different class count (80 → 1), Ultralytics re-initialises the detection head; this is
  standard fine-tuning behaviour and the other layers keep the pretrained weights.

## 12. Limitations

* No dataset, trained model or accuracy figure is provided; performance on your documents is unknown until you train and evaluate.
* Detection does not imply decodability or authenticity.
* Difficulty tags and the blockiness/skew estimators are approximations.
* Deskew via projection profile can fail on pages with little text or large graphics; it is optional and off by default.
* The metrics implementation is single-class and independent of Ultralytics' validator; small numeric differences are expected.
* Tiled inference was verified with unit tests and a synthetic smoke test, not on real high-resolution scans.
* Evaluation processes one image at a time, loading each image fully into memory.
