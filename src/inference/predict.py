"""Inference on PDFs and images: full-page or tiled, with JSON export and annotated output.

    python -m src.inference.predict --input scan.pdf --checkpoint runs/2d_doc/fine_tuning/weights/best.pt
    python -m src.inference.predict --input page.png --conf 0.15 --tiling --tile-size 1024 --overlap 0.3
    python -m src.inference.predict --input a.pdf b.tif folder_of_scans/ --output-dir outputs/

Coordinate convention (all outputs): top-left origin, ``[x_min, y_min, x_max, y_max]`` in
pixels of the ORIGINAL page image (the rendered PDF page at ``dpi`` or the input raster).
Detecting a code is not decoding it: no Data Matrix decoding or signature verification happens here.
"""

from __future__ import annotations

import src.utils.model_io  # noqa: F401  (sets YOLO_OFFLINE before ultralytics is imported)

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.preprocessing.image_processing import PreprocessConfig, boxes_to_original, preprocess_image
from src.preprocessing.pdf_reader import DEFAULT_DPI, PageImage, iter_document_pages
from src.utils.common import (
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    ProjectError,
    deep_get,
    deep_set,
    load_yaml,
    resolve_device,
    resolve_path,
    setup_logging,
)
from src.utils.metrics import clip_xyxy, nms
from src.utils.model_io import check_finetuned_checkpoint
from src.utils.visualization import annotate_detections, save_image

logger = logging.getLogger(__name__)

CLASS_ID = 0
CLASS_NAME = "2d_doc"
SCHEMA_VERSION = "1.0"


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass
class Detection:
    bbox: list[float]  # [x_min, y_min, x_max, y_max], original page-image pixels
    confidence: float
    class_id: int = CLASS_ID
    class_name: str = CLASS_NAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(float(v), 2) for v in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


@dataclass
class TilingConfig:
    enabled: bool = False
    tile_size: int = 1024
    overlap: float = 0.25
    include_full_page: bool = True
    merge_iou: float = 0.5
    drop_border_boxes: bool = True
    batch_size: int = 8

    @classmethod
    def from_dict(cls, d: dict | None) -> "TilingConfig":
        d = d or {}
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if cfg.tile_size < 64:
            raise ProjectError("tiling.tile_size must be >= 64 pixels")
        if not 0.0 <= cfg.overlap < 1.0:
            raise ProjectError("tiling.overlap must be in [0, 1)")
        return cfg


@dataclass
class PageResult:
    page_number: int
    width: int
    height: int
    detections: list[Detection] = field(default_factory=list)
    inference_time_s: float = 0.0
    origin: str = "image"
    dpi: int | None = None
    preprocessing: list[str] = field(default_factory=list)
    n_tiles: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "image_width": self.width,
            "image_height": self.height,
            "page_source": self.origin,
            "dpi": self.dpi,
            "preprocessing": self.preprocessing,
            "n_tiles": self.n_tiles,
            "inference_time_s": round(self.inference_time_s, 4),
            "detections": [d.to_dict() for d in self.detections],
        }


# --------------------------------------------------------------------------- #
# Tiling (pure functions)
# --------------------------------------------------------------------------- #


def _axis_starts(size: int, tile: int, stride: int) -> list[int]:
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile, stride))
    starts.append(size - tile)  # last tile is flush with the border (no tiny sliver)
    return sorted(set(starts))


def compute_tiles(width: int, height: int, tile_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles ``(x1, y1, x2, y2)`` covering the full page, in pixels.

    Every pixel is covered; neighbouring tiles share ``overlap * tile_size`` pixels, so a
    code smaller than that overlap is fully contained in at least one tile.
    """
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = _axis_starts(width, tile_size, stride)
    ys = _axis_starts(height, tile_size, stride)
    return [(x, y, min(x + tile_size, width), min(y + tile_size, height)) for y in ys for x in xs]


def touches_inner_tile_edge(
    box: np.ndarray, tile: tuple[int, int, int, int], page_w: int, page_h: int, margin: float = 2.0
) -> bool:
    """True if ``box`` (page coordinates) touches a tile edge that is not also a page edge,
    i.e. the code may be cut by the tile boundary."""
    tx1, ty1, tx2, ty2 = tile
    x1, y1, x2, y2 = box
    return bool(
        (x1 <= tx1 + margin and tx1 > 0)
        or (y1 <= ty1 + margin and ty1 > 0)
        or (x2 >= tx2 - margin and tx2 < page_w)
        or (y2 >= ty2 - margin and ty2 < page_h)
    )


def merge_detections(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5, ioma_threshold: float | None = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    """NMS over detections gathered from several tiles / the full page (duplicate removal)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(boxes) == 0:
        return boxes, scores
    keep = nms(boxes, scores, iou_threshold, ioma_threshold)
    return boxes[keep], scores[keep]


# --------------------------------------------------------------------------- #
# Model identity
# --------------------------------------------------------------------------- #


def model_identifier(path: Path) -> dict[str, Any]:
    """Stable identification of the checkpoint used (name, size, SHA-256 prefix, mtime)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    st = path.stat()
    return {
        "checkpoint": str(path),
        "checkpoint_name": path.name,
        "sha256_16": h.hexdigest()[:16],
        "size_bytes": st.st_size,
        "modified": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #


class Detector:
    """Wraps a fine-tuned YOLO checkpoint (local file only)."""

    def __init__(
        self,
        checkpoint: str | Path,
        imgsz: int = 1024,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str = "auto",
        max_det: int = 100,
        tiling: TilingConfig | None = None,
        preprocess: PreprocessConfig | None = None,
    ) -> None:
        info = check_finetuned_checkpoint(checkpoint)
        from ultralytics import YOLO

        self.checkpoint = info.path
        self.model = YOLO(str(info.path))
        self.imgsz, self.conf, self.iou, self.max_det = int(imgsz), float(conf), float(iou), int(max_det)
        self.device = resolve_device(device)
        self.tiling = tiling or TilingConfig()
        self.preprocess = preprocess or PreprocessConfig()
        self.identity = model_identifier(self.checkpoint)
        logger.info("Loaded %s on device '%s' (imgsz=%d, conf=%.3f, iou=%.2f, tiling=%s)",
                    self.checkpoint, self.device, self.imgsz, self.conf, self.iou, self.tiling.enabled)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Detector":
        return cls(
            checkpoint=deep_get(cfg, "checkpoint"),
            imgsz=deep_get(cfg, "model.image_size", 1024),
            conf=deep_get(cfg, "detection.conf", 0.25),
            iou=deep_get(cfg, "detection.iou", 0.7),
            device=deep_get(cfg, "model.device", "auto"),
            max_det=deep_get(cfg, "model.max_det", 100),
            tiling=TilingConfig.from_dict(cfg.get("tiling")),
            preprocess=PreprocessConfig.from_dict(cfg.get("preprocessing")),
        )

    # -- raw model call -------------------------------------------------- #

    def _predict(self, images: list[np.ndarray], conf: float, iou: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Run the model on BGR arrays; boxes are in each input array's own pixel coordinates."""
        out: list[tuple[np.ndarray, np.ndarray]] = []
        results = self.model.predict(
            images, imgsz=self.imgsz, conf=conf, iou=iou, device=self.device,
            max_det=self.max_det, verbose=False, augment=False,
        )
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                out.append((np.zeros((0, 4)), np.zeros(0)))
            else:
                out.append((r.boxes.xyxy.cpu().numpy().astype(float), r.boxes.conf.cpu().numpy().astype(float)))
        return out

    def _detect_full(self, image: np.ndarray, conf: float, iou: float) -> tuple[np.ndarray, np.ndarray]:
        return self._predict([image], conf, iou)[0]

    def _detect_tiled(self, image: np.ndarray, conf: float, iou: float) -> tuple[np.ndarray, np.ndarray, int]:
        h, w = image.shape[:2]
        cfg = self.tiling
        tiles = compute_tiles(w, h, cfg.tile_size, cfg.overlap)
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for i in range(0, len(tiles), cfg.batch_size):
            chunk = tiles[i : i + cfg.batch_size]
            crops = [np.ascontiguousarray(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in chunk]
            for tile, (b, s) in zip(chunk, self._predict(crops, conf, iou)):
                if len(b) == 0:
                    continue
                shifted = b + np.array([tile[0], tile[1], tile[0], tile[1]], dtype=float)
                if cfg.drop_border_boxes:
                    keep = np.array([not touches_inner_tile_edge(bb, tile, w, h) for bb in shifted])
                    shifted, s = shifted[keep], s[keep]
                all_boxes.append(shifted)
                all_scores.append(s)
        n_inputs = len(tiles)
        if cfg.include_full_page and len(tiles) > 1:
            b, s = self._detect_full(image, conf, iou)
            all_boxes.append(b)
            all_scores.append(s)
            n_inputs += 1
        if not all_boxes:
            return np.zeros((0, 4)), np.zeros(0), n_inputs
        boxes, scores = merge_detections(np.concatenate(all_boxes), np.concatenate(all_scores), cfg.merge_iou)
        return boxes, scores, n_inputs

    # -- public API ------------------------------------------------------ #

    def detect(
        self, image: np.ndarray, conf: float | None = None, iou: float | None = None
    ) -> tuple[list[Detection], dict[str, Any]]:
        """Detect 2D-DOC codes on one BGR page image.

        Returns detections in ORIGINAL image pixel coordinates and an info dict
        (``preprocessing``, ``n_tiles``, ``inference_time_s``).
        """
        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou
        h, w = image.shape[:2]
        t0 = time.perf_counter()
        processed = preprocess_image(image, self.preprocess)
        n_tiles = 1
        if self.tiling.enabled:
            boxes, scores, n_tiles = self._detect_tiled(processed.image, conf, iou)
        else:
            boxes, scores = self._detect_full(processed.image, conf, iou)
        if len(boxes):
            boxes = boxes_to_original(boxes, processed, w, h)  # back to original page-image pixels
        elapsed = time.perf_counter() - t0
        order = np.argsort(-scores) if len(scores) else []
        dets = [Detection(clip_xyxy(boxes[i], w, h), float(scores[i])) for i in order]
        return dets, {"preprocessing": processed.applied, "n_tiles": n_tiles, "inference_time_s": elapsed}

    def detect_page(self, page: PageImage, conf: float | None = None, iou: float | None = None) -> PageResult:
        dets, info = self.detect(page.image, conf, iou)
        return PageResult(
            page_number=page.page_number, width=page.width, height=page.height, detections=dets,
            inference_time_s=info["inference_time_s"], origin=page.origin, dpi=page.dpi,
            preprocessing=info["preprocessing"], n_tiles=info["n_tiles"],
        )


# --------------------------------------------------------------------------- #
# Output formatting
# --------------------------------------------------------------------------- #


def build_output(
    input_path: str | Path, pages: list[PageResult], model_id: dict[str, Any], settings: dict[str, Any]
) -> dict[str, Any]:
    """JSON-serialisable document for one input file."""
    p = Path(input_path)
    return {
        "schema_version": SCHEMA_VERSION,
        "input_filename": p.name,
        "input_path": str(p),
        "page_count": len(pages),
        "total_detections": sum(len(pg.detections) for pg in pages),
        "coordinate_convention": "top-left origin; bbox=[x_min, y_min, x_max, y_max] in original page-image pixels",
        "model": model_id,
        "settings": settings,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pages": [pg.to_dict() for pg in pages],
        "note": "Detection only: codes are neither decoded nor cryptographically verified.",
    }


def safe_stem(path: Path) -> str:
    return path.name.replace(".", "_")


def collect_inputs(inputs: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS | PDF_EXTENSIONS)
        elif p.is_file():
            files.append(p)
        else:
            raise ProjectError(f"Input not found: {p}")
    if not files:
        raise ProjectError("No input files found.")
    return files


def process_file(
    detector: Detector,
    path: str | Path,
    output_dir: str | Path,
    dpi: int = DEFAULT_DPI,
    pages: list[int] | None = None,
    use_embedded: bool = False,
    save_images: bool = True,
) -> dict[str, Any]:
    """Run detection on every page of ``path``; write ``<name>.json`` and annotated pages."""
    path = Path(path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[PageResult] = []
    stem = safe_stem(path)
    for page in iter_document_pages(path, dpi=dpi, pages=pages, use_embedded=use_embedded):
        res = detector.detect_page(page)
        results.append(res)
        logger.info("%s page %d/%d (%dx%d): %d detection(s) in %.2fs", path.name, page.page_number, page.page_count,
                    page.width, page.height, len(res.detections), res.inference_time_s)
        if save_images:
            ann = annotate_detections(page.image, [d.bbox for d in res.detections], [d.confidence for d in res.detections])
            save_image(out_dir / f"{stem}_page{page.page_number:03d}.jpg", ann)
    settings = {
        "dpi": dpi, "use_embedded_images": use_embedded, "imgsz": detector.imgsz, "conf": detector.conf,
        "iou": detector.iou, "device": detector.device, "tiling": vars(detector.tiling).copy(),
        "preprocessing": vars(detector.preprocess).copy(),
    }
    doc = build_output(path, results, detector.identity, settings)
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    logger.info("Wrote %s (%d detections over %d page(s))", json_path, doc["total_detections"], len(results))
    return doc


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    pages: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            pages += list(range(int(a), int(b) + 1))
        else:
            pages.append(int(part))
    return pages


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Detect 2D-DOC codes in PDFs and images.")
    p.add_argument("--input", "-i", nargs="+", required=True, help="PDF / PNG / JPEG / TIFF files or directories.")
    p.add_argument("--config", default="configs/inference.yaml")
    p.add_argument("--checkpoint", help="Fine-tuned local checkpoint (best.pt / last.pt).")
    p.add_argument("--output-dir", "-o", default="outputs")
    p.add_argument("--conf", type=float, help="Confidence threshold.")
    p.add_argument("--iou", type=float, help="NMS IoU threshold.")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--device", help="auto | cpu | 0")
    p.add_argument("--dpi", type=int, help="PDF rendering DPI (default 300).")
    p.add_argument("--pages", help="PDF pages to process, e.g. '1,3-5' (default: all).")
    p.add_argument("--use-embedded-images", action="store_true",
                   help="For PDFs that are a single full-page scan, use the embedded image instead of rendering.")
    p.add_argument("--tiling", action="store_true", help="Enable tiled inference for high-resolution pages.")
    p.add_argument("--tile-size", type=int)
    p.add_argument("--overlap", type=float)
    p.add_argument("--clahe", action="store_true", help="Contrast enhancement (off by default).")
    p.add_argument("--denoise", action="store_true", help="Non-local-means denoising (off by default).")
    p.add_argument("--deskew", action="store_true", help="Deskew before detection (boxes are mapped back).")
    p.add_argument("--no-save-images", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    try:
        cfg = load_yaml(resolve_path(args.config)) if resolve_path(args.config).is_file() else {}
        for flag, key in (("checkpoint", "checkpoint"), ("conf", "detection.conf"), ("iou", "detection.iou"),
                          ("imgsz", "model.image_size"), ("device", "model.device"), ("dpi", "pdf.dpi"),
                          ("tile_size", "tiling.tile_size"), ("overlap", "tiling.overlap")):
            if getattr(args, flag) is not None:
                deep_set(cfg, key, getattr(args, flag))
        for flag, key in (("tiling", "tiling.enabled"), ("clahe", "preprocessing.clahe"),
                          ("denoise", "preprocessing.denoise"), ("deskew", "preprocessing.deskew")):
            if getattr(args, flag):
                deep_set(cfg, key, True)
        files = collect_inputs(args.input)
        detector = Detector.from_config(cfg)
        total = 0
        for f in files:
            doc = process_file(
                detector, f, args.output_dir, dpi=int(deep_get(cfg, "pdf.dpi", DEFAULT_DPI)),
                pages=parse_pages(args.pages), use_embedded=args.use_embedded_images,
                save_images=not args.no_save_images,
            )
            total += doc["total_detections"]
        logger.info("Done: %d file(s), %d detection(s). Output: %s", len(files), total, args.output_dir)
    except ProjectError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
