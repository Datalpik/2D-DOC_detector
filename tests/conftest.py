"""Shared fixtures: tiny synthetic PDFs / images / datasets (no network, no model)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)


def make_page_image(w: int = 320, h: int = 240, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    for y in range(20, h - 20, 18):  # fake text lines
        cv2.line(img, (20, y), (int(rng.integers(w // 2, w - 20)), y), (30, 30, 30), 2)
    return img


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    """Two-page PDF (300x400 pt): page 1 with text, page 2 with a filled black square."""
    path = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=300, height=400)
    p1.insert_text((40, 60), "Hello 2D-DOC", fontsize=18)
    p2 = doc.new_page(width=300, height=400)
    p2.draw_rect(pymupdf.Rect(100, 100, 200, 200), color=(0, 0, 0), fill=(0, 0, 0))
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture()
def scan_pdf(tmp_path: Path) -> Path:
    """One-page PDF that is a single full-page embedded raster."""
    img = make_page_image(600, 800)
    png = tmp_path / "scan.png"
    write_png(png, img)
    path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_image(page.rect, filename=str(png))
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture()
def mini_dataset(tmp_path: Path) -> Path:
    """Valid dataset: images/labels for train/val/test, with positives and negatives."""
    root = tmp_path / "dataset"
    for split, seed in (("train", 1), ("val", 2), ("test", 3)):
        for i in range(2):
            img = make_page_image(seed=seed * 10 + i)
            write_png(root / "images" / split / f"{split}_{i}.png", img)
            lbl = root / "labels" / split / f"{split}_{i}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("0 0.5 0.5 0.2 0.2\n" if i == 0 else "")  # i==1 is a negative page
    return root
