"""Inference output formatting, tiling, merging and coordinate back-mapping (stub model, no weights)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.inference.predict import (
    Detection,
    Detector,
    PageResult,
    TilingConfig,
    build_output,
    collect_inputs,
    compute_tiles,
    merge_detections,
    parse_pages,
    process_file,
    touches_inner_tile_edge,
)
from src.preprocessing.image_processing import PreprocessConfig
from src.utils.common import ProjectError
from tests.conftest import make_page_image


class StubDetector(Detector):
    """Detector whose model is replaced by a callable ``fn(image) -> (boxes, scores)``."""

    def __init__(self, fn, tiling=None, preprocess=None, conf=0.25):
        self.fn = fn
        self.calls: list[tuple[int, int]] = []
        self.imgsz, self.conf, self.iou, self.max_det, self.device = 1024, conf, 0.7, 100, "cpu"
        self.tiling = tiling or TilingConfig()
        self.preprocess = preprocess or PreprocessConfig()
        self.identity = {"checkpoint": "stub.pt", "sha256_16": "0" * 16}

    def _predict(self, images, conf, iou):
        out = []
        for im in images:
            self.calls.append(im.shape[:2])
            b, s = self.fn(im)
            keep = np.asarray(s) >= conf
            out.append((np.asarray(b, float).reshape(-1, 4)[keep], np.asarray(s, float)[keep]))
        return out


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #


def test_compute_tiles_cover_page_with_overlap():
    tiles = compute_tiles(2500, 1800, 1024, 0.25)
    cover = np.zeros((1800, 2500), bool)
    for x1, y1, x2, y2 in tiles:
        assert 0 <= x1 < x2 <= 2500 and 0 <= y1 < y2 <= 1800
        assert x2 - x1 <= 1024 and y2 - y1 <= 1024
        cover[y1:y2, x1:x2] = True
    assert cover.all()
    xs = sorted({t[0] for t in tiles})
    assert all(b - a <= 768 for a, b in zip(xs, xs[1:]))  # stride <= tile*(1-overlap)


def test_small_page_is_single_tile():
    assert compute_tiles(500, 400, 1024, 0.25) == [(0, 0, 500, 400)]


def test_code_smaller_than_overlap_fully_inside_some_tile():
    tiles = compute_tiles(3000, 3000, 1000, 0.3)
    for cx in range(0, 2751, 97):  # slide a 250px code across the page (always fully on the page)
        for cy in (0, 1450, 2750):
            assert any(t[0] <= cx and cx + 250 <= t[2] and t[1] <= cy and cy + 250 <= t[3] for t in tiles)


def test_touches_inner_tile_edge():
    tile = (1000, 0, 2000, 1000)
    assert touches_inner_tile_edge(np.array([1000, 100, 1100, 200]), tile, 3000, 3000)  # left edge is inner
    assert not touches_inner_tile_edge(np.array([1200, 0, 1300, 100]), tile, 3000, 3000)  # top edge = page edge
    assert touches_inner_tile_edge(np.array([1900, 100, 2000, 200]), tile, 3000, 3000)  # right edge is inner
    assert not touches_inner_tile_edge(np.array([2900, 100, 3000, 200]), (2000, 0, 3000, 1000), 3000, 3000)


def test_merge_detections_removes_duplicates():
    boxes = np.array([[100, 100, 200, 200], [102, 101, 201, 203], [500, 500, 600, 600]])
    scores = np.array([0.7, 0.9, 0.6])
    b, s = merge_detections(boxes, scores)
    assert len(b) == 2 and s[0] == 0.9


def test_tiled_detection_single_code_in_overlap_not_duplicated():
    page = np.full((2000, 2000, 3), 255, np.uint8)
    target = np.array([700.0, 700.0, 800.0, 800.0])  # lies in overlap of several tiles

    def fn(im):
        # find the page offset from the image size: stub detects the target whenever it is fully visible.
        return (np.zeros((0, 4)), np.zeros(0))

    det = StubDetector(fn, TilingConfig(enabled=True, tile_size=1024, overlap=0.5, include_full_page=False))
    tiles = compute_tiles(2000, 2000, 1024, 0.5)

    # Build a stub that knows which tile it is looking at (calls arrive in tile order).
    queue = list(tiles)

    def fn2(im):
        x1, y1, x2, y2 = queue.pop(0)
        if x1 <= target[0] and target[2] <= x2 and y1 <= target[1] and target[3] <= y2:
            return (target - [x1, y1, x1, y1]).reshape(1, 4), np.array([0.8])
        return np.zeros((0, 4)), np.zeros(0)

    det.fn = fn2
    dets, info = det.detect(page)
    assert info["n_tiles"] == len(tiles)
    assert len(dets) == 1
    assert dets[0].bbox == pytest.approx(target.tolist())


def test_tiled_drops_cut_boxes_but_keeps_full_page_detection():
    page = np.full((1500, 1500, 3), 255, np.uint8)
    target = np.array([900.0, 100.0, 1000.0, 200.0])
    n_tile = len(compute_tiles(1500, 1500, 1024, 0.25))
    seen = {"i": 0}

    def fn(im):
        i = seen["i"]
        seen["i"] += 1
        if i < n_tile:  # tile calls: report a box cut by the inner tile boundary (touches its right edge)
            h, w = im.shape[:2]
            return np.array([[w - 30, 50, w, 120]]), np.array([0.9])
        return target.reshape(1, 4), np.array([0.6])  # full-page call

    det = StubDetector(fn, TilingConfig(enabled=True, tile_size=1024, overlap=0.25, include_full_page=True))
    dets, _ = det.detect(page)
    inner_cut_removed = [d for d in dets if d.confidence == pytest.approx(0.9)]
    # boxes on the page's right border are legitimate, interior cut boxes must be gone
    assert all(d.bbox[2] >= 1499 for d in inner_cut_removed)
    assert any(d.bbox == pytest.approx(target.tolist()) for d in dets)


def test_tiling_disabled_runs_single_inference():
    det = StubDetector(lambda im: (np.array([[10, 10, 50, 50]]), np.array([0.9])))
    dets, info = det.detect(np.zeros((300, 400, 3), np.uint8))
    assert info["n_tiles"] == 1 and len(det.calls) == 1 and len(dets) == 1


# --------------------------------------------------------------------------- #
# Coordinates, thresholds
# --------------------------------------------------------------------------- #


def test_boxes_mapped_back_after_deskew():
    from tests.test_image_processing import text_page

    page = text_page(4.0)
    det = StubDetector(lambda im: (np.array([[200, 300, 260, 360]]), np.array([0.9])),
                       preprocess=PreprocessConfig(deskew=True))
    dets, info = det.detect(page)
    assert any(a.startswith("deskew") for a in info["preprocessing"])
    x1, y1, x2, y2 = dets[0].bbox
    # inverse rotation of a 60x60 box encloses it and stays inside the original image
    assert x2 - x1 >= 60 and y2 - y1 >= 60 and 0 <= x1 < x2 <= page.shape[1] and 0 <= y1 < y2 <= page.shape[0]
    assert (x1 + x2) / 2 == pytest.approx(230, abs=30) and (y1 + y2) / 2 == pytest.approx(330, abs=30)


def test_confidence_threshold_and_ordering():
    det = StubDetector(lambda im: (np.array([[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 70, 70]]),
                                   np.array([0.3, 0.9, 0.1])))
    dets, _ = det.detect(np.zeros((100, 100, 3), np.uint8), conf=0.2)
    assert [round(d.confidence, 1) for d in dets] == [0.9, 0.3]
    assert len(det.detect(np.zeros((100, 100, 3), np.uint8), conf=0.05)[0]) == 3


def test_boxes_clipped_to_image():
    det = StubDetector(lambda im: (np.array([[-5, -5, 50, 200]]), np.array([0.9])))
    dets, _ = det.detect(np.zeros((100, 120, 3), np.uint8))
    assert dets[0].bbox == [0.0, 0.0, 50.0, 100.0]


# --------------------------------------------------------------------------- #
# Output format
# --------------------------------------------------------------------------- #


def test_detection_and_page_dict_format():
    d = Detection([1.234, 2.0, 30.0, 40.987], 0.91234)
    assert d.to_dict() == {"bbox": [1.23, 2.0, 30.0, 40.99], "confidence": 0.9123, "class_id": 0, "class_name": "2d_doc"}
    page = PageResult(2, 640, 480, [d], inference_time_s=0.123456).to_dict()
    assert page["page_number"] == 2 and page["image_width"] == 640 and page["image_height"] == 480
    assert page["detections"][0]["bbox"][0] == 1.23 and page["inference_time_s"] == 0.1235


def test_build_output_schema():
    doc = build_output("/x/scan.pdf", [PageResult(1, 10, 10, [Detection([0, 0, 5, 5], 0.5)]), PageResult(2, 10, 10)],
                       {"checkpoint": "best.pt", "sha256_16": "abc"}, {"dpi": 300})
    json.dumps(doc)  # serialisable
    for key in ("input_filename", "page_count", "total_detections", "model", "pages", "coordinate_convention",
                "schema_version", "settings"):
        assert key in doc
    assert doc["input_filename"] == "scan.pdf" and doc["page_count"] == 2 and doc["total_detections"] == 1
    assert doc["model"]["checkpoint"] == "best.pt"


def test_process_pdf_writes_json_and_annotated_pages(sample_pdf, tmp_path):
    det = StubDetector(lambda im: (np.array([[100, 100, 300, 300]]), np.array([0.8])))
    doc = process_file(det, sample_pdf, tmp_path / "out", dpi=72)
    assert doc["page_count"] == 2 and doc["total_detections"] == 2
    data = json.loads((tmp_path / "out" / "doc_pdf.json").read_text())
    assert [p["page_number"] for p in data["pages"]] == [1, 2]
    assert data["pages"][0]["image_width"] == 300 and data["pages"][0]["image_height"] == 400
    assert data["pages"][0]["detections"][0]["bbox"] == [100.0, 100.0, 300.0, 300.0]
    assert sorted(p.name for p in (tmp_path / "out").glob("*.jpg")) == ["doc_pdf_page001.jpg", "doc_pdf_page002.jpg"]


def test_process_image_without_detection(tmp_path):
    import cv2

    img_path = tmp_path / "page.png"
    cv2.imwrite(str(img_path), make_page_image())
    det = StubDetector(lambda im: (np.zeros((0, 4)), np.zeros(0)))
    doc = process_file(det, img_path, tmp_path / "o", save_images=False)
    assert doc["total_detections"] == 0 and doc["pages"][0]["detections"] == []
    assert not list((tmp_path / "o").glob("*.jpg"))


def test_collect_inputs_and_parse_pages(tmp_path, sample_pdf):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "n.txt").write_text("x")
    assert {p.name for p in collect_inputs([tmp_path])} == {"a.png", "doc.pdf"}
    with pytest.raises(ProjectError):
        collect_inputs([tmp_path / "missing.pdf"])
    assert parse_pages("1,3-5") == [1, 3, 4, 5] and parse_pages(None) is None


def test_tiling_config_validation():
    with pytest.raises(ProjectError):
        TilingConfig.from_dict({"overlap": 1.0})
    with pytest.raises(ProjectError):
        TilingConfig.from_dict({"tile_size": 10})
    assert TilingConfig.from_dict({"enabled": True, "unknown": 1}).enabled
