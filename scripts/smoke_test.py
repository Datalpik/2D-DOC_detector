"""End-to-end SMOKE TEST of the pipeline plumbing (NOT a performance experiment).

It fabricates, under ``smoke_data/``:
  * a tiny synthetic dataset (random Data-Matrix-like squares on text-like pages, plus negatives),
  * an UNTRAINED YOLO26n checkpoint built from the Ultralytics YAML (no download), standing in for
    the pretrained weights you would normally download manually.
It then runs: validate -> train (1-2 epochs, CPU) -> evaluate -> predict on a PDF and an image.

The resulting metrics are meaningless (random data, 1-2 epochs from random weights); the only goal
is to prove that every stage runs and that the files/JSON are produced.

    python scripts/smoke_test.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.utils.model_io  # noqa: E402,F401  (offline mode)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.dataset.validate_dataset import main as validate_main  # noqa: E402
from src.evaluation.evaluate import main as evaluate_main  # noqa: E402
from src.inference.predict import main as predict_main  # noqa: E402
from src.training.train import main as train_main  # noqa: E402
from src.utils.common import setup_logging  # noqa: E402
from src.utils.metrics import xyxy_to_yolo  # noqa: E402

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf


def fake_data_matrix(size: int, rng: np.random.Generator) -> np.ndarray:
    """Black/white module grid with a solid L-shaped finder pattern (looks like ECC200 at a glance)."""
    n = 14
    cell = max(2, size // n)
    grid = rng.integers(0, 2, (n, n)).astype(np.uint8)
    grid[:, 0] = 1
    grid[-1, :] = 1
    grid[0, ::2] = 1
    grid[::2, -1] = 1
    code = np.kron(grid, np.ones((cell, cell), np.uint8))
    img = np.where(code == 1, 0, 255).astype(np.uint8)
    return cv2.cvtColor(np.pad(img, 4, constant_values=255), cv2.COLOR_GRAY2BGR)


def make_page(rng: np.random.Generator, positive: bool, w: int = 640, h: int = 900):
    img = np.full((h, w, 3), 255, np.uint8)
    for y in range(40, h - 40, 22):
        cv2.line(img, (40, y), (int(rng.integers(w // 2, w - 40)), y), (40, 40, 40), 2)
    boxes: list[list[float]] = []
    if positive:
        size = int(rng.integers(60, 110))
        code = fake_data_matrix(size, rng)
        ch, cw = code.shape[:2]
        x = int(rng.integers(10, w - cw - 10))
        y = int(rng.integers(10, h - ch - 10))
        img[y : y + ch, x : x + cw] = code
        boxes.append([x, y, x + cw, y + ch])
    return img, boxes


def build_dataset(root: Path, n_train: int, n_val: int, n_test: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            positive = i % 3 != 2  # about one third negatives
            img, boxes = make_page(rng, positive)
            cv2.imwrite(str(root / "images" / split / f"{split}_{i:03d}.jpg"), img)
            lines = [
                "0 " + " ".join(f"{v:.6f}" for v in xyxy_to_yolo(b, img.shape[1], img.shape[0])) for b in boxes
            ]
            (root / "labels" / split / f"{split}_{i:03d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def build_untrained_checkpoint(path: Path) -> None:
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel("yolo26n.yaml", nc=80, verbose=False)  # built from YAML: no download
    model.names = {i: f"coco_{i}" for i in range(80)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model, "train_args": {}, "version": "smoke-untrained"}, path)


def make_pdf(path: Path, rng: np.random.Generator) -> None:
    img, _ = make_page(rng, True, 1240, 1754)
    png = path.with_suffix(".png")
    cv2.imwrite(str(png), img)
    doc = pymupdf.open()
    for _ in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, filename=str(png))
    doc.save(str(path))
    doc.close()
    png.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=str(ROOT / "smoke_data"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--keep", action="store_true", help="Keep a previous workdir instead of recreating it.")
    args = ap.parse_args()
    setup_logging()
    work = Path(args.workdir)
    if work.exists() and not args.keep:
        shutil.rmtree(work, ignore_errors=True)  # cloud-sync folders (OneDrive) may briefly lock files
    work.mkdir(parents=True, exist_ok=True)

    ds = work / "dataset"
    build_dataset(ds, 12, 6, 6)
    (work / "dataset.yaml").write_text(yaml.safe_dump({
        "path": str(ds), "train": "images/train", "val": "images/val", "test": "images/test", "names": {0: "2d_doc"},
    }))
    weights = work / "weights" / "untrained_yolo26n.pt"
    build_untrained_checkpoint(weights)
    pdf = work / "sample.pdf"
    make_pdf(pdf, np.random.default_rng(5))

    cfg = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())
    cfg["model"].update(weights=str(weights), image_size=args.imgsz)
    cfg["training"].update(epochs=args.epochs, batch_size=4, workers=0, device="cpu", patience=5, close_mosaic=0,
                           plots=False)
    cfg["dataset"]["config"] = str(work / "dataset.yaml")
    cfg["output"].update(project=str(work / "runs"), name="smoke", exist_ok=True)
    (work / "training.yaml").write_text(yaml.safe_dump(cfg))

    steps: list[tuple[str, int]] = []

    def step(name: str, code: int) -> None:
        steps.append((name, code))
        if code != 0:
            print(f"SMOKE TEST FAILED at step '{name}' (exit code {code})")
            sys.exit(1)

    step("validate_dataset", validate_main(["--config", str(work / "dataset.yaml"), "--no-near-duplicates"]))
    step("train", train_main(["--config", str(work / "training.yaml")]))
    best = work / "runs" / "smoke" / "weights" / "best.pt"
    last = work / "runs" / "smoke" / "weights" / "last.pt"
    assert best.is_file() and last.is_file(), "best.pt / last.pt were not produced"
    step("evaluate", evaluate_main(["--dataset", str(work / "dataset.yaml"), "--checkpoint", str(best), "--imgsz",
                                    str(args.imgsz), "--device", "cpu", "--conf", "0.05", "--output-dir",
                                    str(work / "eval")]))
    step("predict_pdf", predict_main(["--input", str(pdf), "--checkpoint", str(best), "--imgsz", str(args.imgsz),
                                      "--device", "cpu", "--conf", "0.01", "--dpi", "100", "--tiling", "--tile-size",
                                      "640", "--output-dir", str(work / "pred")]))
    step("predict_image", predict_main(["--input", str(ds / "images" / "test" / "test_000.jpg"), "--checkpoint",
                                        str(best), "--imgsz", str(args.imgsz), "--device", "cpu", "--conf", "0.01",
                                        "--output-dir", str(work / "pred")]))

    metrics = json.loads((work / "eval" / "metrics.json").read_text())
    pred = json.loads((work / "pred" / "sample_pdf.json").read_text())
    assert pred["page_count"] == 2 and "model" in pred and "pages" in pred
    print("\nSMOKE TEST PASSED: every stage ran. Outputs in", work)
    print("(metrics from this run are meaningless: random weights, 1 epoch, synthetic data)")
    print("  eval keys:", sorted(k for k in metrics if k in ("precision", "recall", "f1", "mAP50", "mAP50_95")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
