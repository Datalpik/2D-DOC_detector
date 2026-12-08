# Dataset preparation and annotation guide

The dataset itself is **not** included. Put your data here, in YOLO detection format:

```
dataset/
├── images/
│   ├── train/    *.png | *.jpg | *.jpeg | *.tif | *.tiff
│   ├── val/
│   └── test/     held-out: never used for training, tuning or model selection
└── labels/
    ├── train/    one .txt per image, same file stem
    ├── val/
    └── test/
```

`configs/dataset.yaml` describes the dataset (one class, `0: 2d_doc`). Its `path` is resolved
relative to that YAML file (`../dataset`).

## Label format

One line per 2D-DOC, `class_id x_center y_center width height`, all coordinates **normalised to [0, 1]**
by the image width/height, origin at the top-left corner:

```
0 0.812500 0.903000 0.110000 0.078000
```

* `class_id` is always `0` (`2d_doc`).
* The box must tightly enclose the whole visible code, including its outer modules (the solid
  L-shaped finder pattern and the alternating clock track), and must not include surrounding text.
* A page with **no** 2D-DOC gets an **empty** `.txt` file. Never delete negative pages: they teach
  the model what *not* to detect (logos, other barcodes, stamps, tables, photos).
* Several codes on one page: one line each.
* Do not extend a box outside the image; the validator rejects such boxes.

## Building the dataset

1. **Render PDFs to images** at the DPI you will use in production (default 300), with the same
   renderer that inference uses, so that training and deployment pixel statistics match:
   ```bash
   python scripts/pdf_to_images.py --input raw_pdfs/ --output to_annotate/ --dpi 300
   ```
   Then copy the annotated images and labels into the split folders.
2. **Annotate** with any tool that exports YOLO format (Label Studio, CVAT, Roboflow, labelImg).
   Draw one rectangle per code and use the single class `2d_doc`.
3. **Split by document, not by page.** All pages (and all re-scans / copies) of one document must be
   in the same split, otherwise near-identical pages leak between train and test and metrics become
   optimistic. Keep the test split representative of real deployment conditions (scanners, DPI,
   paper quality, compression).
4. **Cover the variability** you expect: small and large codes, rotations, positions near page edges,
   faint/low-contrast prints, low resolution, JPEG artefacts, and plenty of negative pages
   (typically a substantial share of the dataset).
5. **Validate** before training:
   ```bash
   python -m src.dataset.validate_dataset --config configs/dataset.yaml --json-report outputs/validation.json
   ```

## What the validator checks

| Check | Result |
| --- | --- |
| Image without label file | error |
| Label file without image | warning |
| Line without exactly 5 numeric values / NaN | error |
| Invalid class id | error |
| Coordinates or size outside [0, 1], width/height ≤ 0, box leaving the image | error |
| Empty label file | accepted (negative page) |
| Corrupt/unreadable image | error |
| Identical images (SHA-256) inside a split | warning |
| Identical images across splits | **error (leakage)** |
| Near-identical images (difference hash) across splits | warning (potential leakage) |
| Split with no negative pages | warning |

Near-duplicate detection is a heuristic (difference hash): review its findings manually; it cannot
know that two *different* pages belong to the same source document.

## Image size and small codes

YOLO resizes the input to `model.image_size` (default 1024). On a 300 DPI A4 page (2480×3508) a code
of 1 cm (≈118 px) shrinks to ≈ 35 px at 1024 px. If your codes are small, train/evaluate with a
larger `image_size` and/or use tiled inference (see README).
