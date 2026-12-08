"""Evaluate a fine-tuned checkpoint on the held-out TEST split.

    python -m src.evaluation.evaluate --checkpoint runs/2d_doc/fine_tuning/weights/best.pt
    python -m src.evaluation.evaluate --checkpoint best.pt --conf 0.10 --iou 0.7 --tiling

Reported: precision, recall, F1, mAP@0.5, mAP@0.5:0.95, false positives / false negatives per page
and inference time per page, plus per-difficulty recall and visual galleries
(correct detections, missed codes, false positives, difficult cases).

Methodology
    * Detections are collected once at a very low confidence (``evaluation.map_conf``) so that
      mAP is computed over the whole ranking; precision/recall/F1 and FP/FN counts use the
      operating confidence threshold (``--conf``).
    * Ground-truth/prediction matching is greedy one-to-one at ``--match-iou`` (default 0.5).
    * ``--iou`` is the NMS IoU threshold used inside the model.
    * The test split must not be used for hyper-parameter tuning: use the validation split
      (``--split val``) for that. A warning is logged whenever a split is evaluated.
"""

from __future__ import annotations

import src.utils.model_io  # noqa: F401  (sets YOLO_OFFLINE before ultralytics is imported)

import argparse
import csv
import json
import logging
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.dataset.validate_dataset import label_path_for, list_images, load_dataset_spec, read_labels
from src.inference.predict import Detector
from src.preprocessing.image_processing import estimate_skew_angle
from src.preprocessing.pdf_reader import load_image_pages
from src.utils.common import (
    ProjectError,
    deep_get,
    deep_set,
    load_yaml,
    resolve_path,
    setup_logging,
    software_versions,
)
from src.utils.metrics import map_50_95, match_predictions, precision_recall_f1, yolo_to_xyxy
from src.utils.visualization import annotate_evaluation, crop_around, make_gallery

logger = logging.getLogger(__name__)

DIFFICULTY_TAGS = ("low_resolution", "rotated", "faint", "compressed")


# --------------------------------------------------------------------------- #
# Difficulty heuristics (documented approximations, thresholds in inference.yaml)
# --------------------------------------------------------------------------- #


def blockiness_ratio(gray: np.ndarray) -> float:
    """JPEG blocking indicator: mean horizontal gradient across 8-pixel block boundaries
    divided by the mean gradient elsewhere (about 1.0 for uncompressed content)."""
    g = gray.astype(np.float32)
    if g.shape[1] < 32:
        return 1.0
    d = np.abs(np.diff(g, axis=1))
    cols = np.arange(d.shape[1])
    boundary = d[:, cols % 8 == 7].mean()
    other = d[:, cols % 8 != 7].mean()
    return float(boundary / max(other, 1e-6))


def difficulty_tags(image: np.ndarray, gt_boxes: np.ndarray, thr: dict[str, float]) -> list[str]:
    """Heuristic tags for a positive page: low_resolution, rotated, faint, compressed."""
    tags: list[str] = []
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    smallest = min((min(b[2] - b[0], b[3] - b[1]) for b in gt_boxes), default=1e9)
    if max(h, w) < thr["low_res_max_side"] or smallest < thr["small_code_side"]:
        tags.append("low_resolution")
    if abs(estimate_skew_angle(gray, max_angle=15.0)) >= thr["rotated_skew_deg"]:
        tags.append("rotated")
    for b in gt_boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        roi = gray[max(y1, 0) : y2, max(x1, 0) : x2]
        if roi.size and float(roi.std()) < thr["faint_contrast_std"]:
            tags.append("faint")
            break
    if blockiness_ratio(gray) >= thr["compressed_blockiness"]:
        tags.append("compressed")
    return tags


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #


@dataclass
class PageEval:
    image_path: Path
    width: int
    height: int
    gt: np.ndarray  # (N,4) xyxy
    boxes: np.ndarray  # all predictions at map_conf, (M,4)
    scores: np.ndarray  # (M,)
    time_s: float
    tags: list[str] = field(default_factory=list)
    # filled for the operating threshold
    tp_idx: list[int] = field(default_factory=list)
    fp_idx: list[int] = field(default_factory=list)
    fn_idx: list[int] = field(default_factory=list)

    @property
    def is_negative(self) -> bool:
        return len(self.gt) == 0


def load_ground_truth(image_path: Path, width: int, height: int) -> np.ndarray:
    lbl = label_path_for(image_path)
    if not lbl.is_file():
        raise ProjectError(f"Missing label file for {image_path} (expected {lbl}). Run the dataset validator.")
    try:
        boxes = read_labels(lbl)
    except ValueError as exc:
        raise ProjectError(f"Malformed label file {lbl}: {exc}") from exc
    return np.array([yolo_to_xyxy(b.xc, b.yc, b.w, b.h, width, height) for b in boxes], dtype=float).reshape(-1, 4)


# --------------------------------------------------------------------------- #
# Aggregation (pure, unit-tested)
# --------------------------------------------------------------------------- #


def apply_operating_point(pages: list[PageEval], conf: float, match_iou: float) -> None:
    """Match predictions with score >= ``conf`` to ground truth, per page (fills tp/fp/fn indices)."""
    for pg in pages:
        keep = np.nonzero(pg.scores >= conf)[0]
        res = match_predictions(pg.boxes[keep], pg.scores[keep], pg.gt, match_iou)
        pg.tp_idx = [int(keep[i]) for i in res.tp_pred]
        pg.fp_idx = [int(keep[i]) for i in res.fp_pred]
        pg.fn_idx = list(res.fn_gt)


def aggregate_metrics(pages: list[PageEval], conf: float, match_iou: float) -> dict[str, Any]:
    """Dataset-level metrics. Requires :func:`apply_operating_point` to have been called."""
    n = len(pages)
    tp = sum(len(p.tp_idx) for p in pages)
    fp = sum(len(p.fp_idx) for p in pages)
    fn = sum(len(p.fn_idx) for p in pages)
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    n_gt = int(sum(len(p.gt) for p in pages))
    preds = [(i, float(s), p.boxes[j]) for i, p in enumerate(pages) for j, s in enumerate(p.scores)]
    gts = {i: p.gt for i, p in enumerate(pages)}
    ap50, ap5095 = map_50_95(preds, gts) if n_gt else (0.0, 0.0)
    pos = [p for p in pages if not p.is_negative]
    neg = [p for p in pages if p.is_negative]
    times = np.array([p.time_s for p in pages]) if pages else np.zeros(1)
    return {
        "operating_point": {"conf": conf, "match_iou": match_iou},
        "pages": n,
        "pages_positive": len(pos),
        "pages_negative": len(neg),
        "ground_truth_boxes": n_gt,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": ap50,
        "mAP50_95": ap5095,
        "false_positives_per_page": fp / n if n else 0.0,
        "false_negatives_per_page": fn / n if n else 0.0,
        "pages_with_missed_code": sum(1 for p in pos if p.fn_idx),
        "negative_pages_with_false_alarm": sum(1 for p in neg if p.fp_idx),
        "inference_time_per_page_s": {
            "mean": float(times.mean()), "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)), "max": float(times.max()),
        },
    }


def recall_by_tag(pages: list[PageEval]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for tag in DIFFICULTY_TAGS:
        sel = [p for p in pages if tag in p.tags]
        n_gt = sum(len(p.gt) for p in sel)
        tp = sum(len(p.tp_idx) for p in sel)
        out[tag] = {"pages": len(sel), "gt_boxes": n_gt, "recall": (tp / n_gt) if n_gt else None}
    return out


def threshold_sweep(
    pages: list[PageEval], match_iou: float, confs: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5)
) -> list[dict]:
    """Recall / FP-per-page trade-off at several thresholds (to choose a recall-oriented threshold).

    This is informational: do not select the threshold on the test split; repeat with ``--split val``.
    """
    rows = []
    for c in confs:
        tp = fp = fn = 0
        for p in pages:
            keep = np.nonzero(p.scores >= c)[0]
            r = match_predictions(p.boxes[keep], p.scores[keep], p.gt, match_iou)
            tp, fp, fn = tp + r.tp, fp + r.fp, fn + r.fn
        pr, rc, f1 = precision_recall_f1(tp, fp, fn)
        rows.append({"conf": c, "precision": pr, "recall": rc, "f1": f1,
                     "fp_per_page": fp / len(pages) if pages else 0.0})
    return rows


# --------------------------------------------------------------------------- #
# Evaluation run
# --------------------------------------------------------------------------- #


def run_inference(
    detector: Detector, images: list[Path], map_conf: float, thr: dict[str, float] | None, warmup: bool = True
) -> list[PageEval]:
    pages: list[PageEval] = []
    for idx, path in enumerate(images):
        try:
            img = load_image_pages(path)[0]
        except ProjectError as exc:
            logger.error("Skipping unreadable image: %s", exc)
            continue
        h, w = img.shape[:2]
        gt = load_ground_truth(path, w, h)
        if warmup and not pages:
            detector.detect(img, conf=map_conf)  # exclude one-off start-up cost from the timing
        dets, info = detector.detect(img, conf=map_conf)
        boxes = np.array([d.bbox for d in dets], dtype=float).reshape(-1, 4)
        scores = np.array([d.confidence for d in dets], dtype=float)
        tags = difficulty_tags(img, gt, thr) if (thr is not None and len(gt)) else []
        pages.append(PageEval(path, w, h, gt, boxes, scores, info["inference_time_s"], tags))
        if (idx + 1) % 25 == 0:
            logger.info("Evaluated %d/%d images", idx + 1, len(images))
    return pages


def _render(pg: PageEval, focus: np.ndarray | None = None) -> np.ndarray:
    img = load_image_pages(pg.image_path)[0]
    tp = np.array(pg.tp_idx, dtype=int)
    fp = np.array(pg.fp_idx, dtype=int)
    out = annotate_evaluation(
        img,
        pg.boxes[tp] if len(tp) else (), pg.scores[tp] if len(tp) else (),
        pg.boxes[fp] if len(fp) else (), pg.scores[fp] if len(fp) else (),
        pg.gt[pg.fn_idx] if pg.fn_idx else (),
    )
    if focus is not None:
        out, _ = crop_around(out, focus, context=6.0, min_size=400)
    scale = 900 / max(out.shape[:2])
    if scale < 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return out


def save_galleries(pages: list[PageEval], out_dir: Path, conf: float, max_items: int, seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    groups: dict[str, list[tuple[PageEval, np.ndarray, str]]] = {
        "correct_detections": [], "missed_codes": [], "false_positives": [],
    }
    for p in pages:
        for j in p.tp_idx:
            groups["correct_detections"].append((p, p.boxes[j], f"{p.image_path.name}\nTP conf={p.scores[j]:.2f}"))
        for g in p.fn_idx:
            best = float(p.scores.max()) if len(p.scores) else 0.0
            groups["missed_codes"].append((p, p.gt[g], f"{p.image_path.name}\nMISSED (max score {best:.2f})"))
        for j in p.fp_idx:
            groups["false_positives"].append((p, p.boxes[j], f"{p.image_path.name}\nFP conf={p.scores[j]:.2f}"))
    for tag in DIFFICULTY_TAGS:
        groups[f"difficult_{tag}"] = [
            (p, p.gt[0], f"{p.image_path.name}\n{tag}: " + ("detected" if not p.fn_idx else "MISSED"))
            for p in pages if tag in p.tags and len(p.gt)
        ]
    written: dict[str, str] = {}
    for name, items in groups.items():
        chosen = list(items)
        if name != "missed_codes":  # misses are always shown first (up to max_items); others are sampled
            rng.shuffle(chosen)
        chosen = chosen[:max_items]
        rendered = [(_render(p, f), cap) for p, f, cap in chosen]
        path = make_gallery(rendered, out_dir / f"gallery_{name}.png",
                            f"{name.replace('_', ' ')} (conf>={conf}, {len(items)} total, showing {len(chosen)})")
        if path:
            written[name] = str(path)
    return written


def write_per_page_csv(pages: list[PageEval], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image", "width", "height", "gt_boxes", "tp", "fp", "fn", "max_score", "time_s", "tags"])
        for p in pages:
            wr.writerow([p.image_path.name, p.width, p.height, len(p.gt), len(p.tp_idx), len(p.fp_idx),
                         len(p.fn_idx), f"{p.scores.max():.4f}" if len(p.scores) else "", f"{p.time_s:.4f}",
                         "|".join(p.tags)])


def evaluate(cfg: dict[str, Any], dataset_cfg: str, split: str, out_dir: Path, galleries: bool = True) -> dict[str, Any]:
    spec = load_dataset_spec(dataset_cfg)
    if split not in spec.splits:
        raise ProjectError(f"Split '{split}' is not defined in {dataset_cfg}.")
    if split == "test":
        logger.warning("Test split in use: do NOT tune hyper-parameters or thresholds on these results.")
    else:
        logger.warning("Evaluating split '%s' (not 'test'): suitable for model selection/tuning only.", split)
    images = list_images(spec.splits[split])
    if not images:
        raise ProjectError(f"No images found for split '{split}': {spec.splits[split]}")

    conf = float(deep_get(cfg, "detection.conf", 0.25))
    match_iou = float(deep_get(cfg, "evaluation.match_iou", 0.5))
    map_conf = min(float(deep_get(cfg, "evaluation.map_conf", 0.001)), conf)
    detector = Detector.from_config(cfg)
    thr = {k: float(deep_get(cfg, f"evaluation.{k}", d)) for k, d in (
        ("low_res_max_side", 1400), ("small_code_side", 60), ("faint_contrast_std", 25.0),
        ("rotated_skew_deg", 3.0), ("compressed_blockiness", 1.15))}

    logger.info("Evaluating %d images from split '%s' (conf=%.3f, NMS iou=%.2f, match iou=%.2f)",
                len(images), split, conf, detector.iou, match_iou)
    t0 = time.perf_counter()
    pages = run_inference(detector, images, map_conf, thr)
    if not pages:
        raise ProjectError("No image could be evaluated.")
    apply_operating_point(pages, conf, match_iou)
    metrics = aggregate_metrics(pages, conf, match_iou)
    metrics["recall_by_difficulty"] = recall_by_tag(pages)
    metrics["threshold_sweep"] = threshold_sweep(pages, match_iou)
    metrics["model"] = detector.identity
    metrics["split"] = split
    metrics["tiling"] = vars(detector.tiling).copy()
    metrics["imgsz"] = detector.imgsz
    metrics["nms_iou"] = detector.iou
    metrics["software"] = software_versions()
    metrics["wall_time_s"] = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    write_per_page_csv(pages, out_dir / "per_page.csv")
    if galleries:
        metrics["galleries"] = save_galleries(
            pages, out_dir, conf, int(deep_get(cfg, "evaluation.max_gallery_items", 12)),
            int(deep_get(cfg, "evaluation.seed", 0)),
        )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    log_summary(metrics)
    logger.info("Results written to %s", out_dir)
    return metrics


def log_summary(m: dict[str, Any]) -> None:
    logger.info("=== Evaluation summary (%s split, conf=%.3f) ===", m["split"], m["operating_point"]["conf"])
    logger.info("Pages: %d (positive %d / negative %d), GT boxes: %d", m["pages"], m["pages_positive"],
                m["pages_negative"], m["ground_truth_boxes"])
    logger.info("Precision %.4f | Recall %.4f | F1 %.4f", m["precision"], m["recall"], m["f1"])
    logger.info("mAP@0.5 %.4f | mAP@0.5:0.95 %.4f", m["mAP50"], m["mAP50_95"])
    logger.info("FP/page %.4f | FN/page %.4f | missed codes %d | negative pages with false alarm %d",
                m["false_positives_per_page"], m["false_negatives_per_page"], m["false_negatives"],
                m["negative_pages_with_false_alarm"])
    t = m["inference_time_per_page_s"]
    logger.info("Inference per page: mean %.3fs, median %.3fs, p95 %.3fs", t["mean"], t["median"], t["p95"])
    for tag, v in m["recall_by_difficulty"].items():
        logger.info("  recall on %-15s pages=%d gt=%d recall=%s", tag, v["pages"], v["gt_boxes"],
                    "n/a" if v["recall"] is None else f"{v['recall']:.4f}")
    if m["false_negatives"]:
        logger.warning("%d 2D-DOC code(s) were missed: see gallery_missed_codes.png. Consider a lower --conf, "
                       "tiled inference (--tiling) or more training data for those cases.", m["false_negatives"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a fine-tuned 2D-DOC detector on the held-out test split.")
    p.add_argument("--config", default="configs/inference.yaml")
    p.add_argument("--dataset", default="configs/dataset.yaml")
    p.add_argument("--checkpoint", help="Fine-tuned local checkpoint (best.pt).")
    p.add_argument("--split", default=None, help="Split to evaluate (default: evaluation.split = test).")
    p.add_argument("--conf", type=float, help="Operating confidence threshold.")
    p.add_argument("--iou", type=float, help="NMS IoU threshold inside the model.")
    p.add_argument("--match-iou", type=float, help="IoU to match a detection to a ground-truth box (default 0.5).")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--device")
    p.add_argument("--tiling", action="store_true", help="Evaluate with tiled inference.")
    p.add_argument("--tile-size", type=int)
    p.add_argument("--overlap", type=float)
    p.add_argument("--output-dir", "-o", default="eval_results")
    p.add_argument("--no-galleries", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    try:
        cfg_path = resolve_path(args.config)
        cfg = load_yaml(cfg_path) if cfg_path.is_file() else {}
        for flag, key in (("checkpoint", "checkpoint"), ("conf", "detection.conf"), ("iou", "detection.iou"),
                          ("match_iou", "evaluation.match_iou"), ("imgsz", "model.image_size"),
                          ("device", "model.device"), ("tile_size", "tiling.tile_size"), ("overlap", "tiling.overlap")):
            if getattr(args, flag) is not None:
                deep_set(cfg, key, getattr(args, flag))
        if args.tiling:
            deep_set(cfg, "tiling.enabled", True)
        split = args.split or deep_get(cfg, "evaluation.split", "test")
        evaluate(cfg, args.dataset, split, Path(args.output_dir), galleries=not args.no_galleries)
    except ProjectError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
