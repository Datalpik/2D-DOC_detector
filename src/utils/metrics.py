"""Box geometry and detection metrics (no model dependency, fully unit-testable).

Coordinate convention used everywhere in this project:
    * top-left origin, x to the right, y downwards;
    * absolute boxes are ``[x_min, y_min, x_max, y_max]`` in pixels;
    * YOLO labels are ``class x_center y_center width height`` normalised to [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- #
# Coordinate conversion
# --------------------------------------------------------------------------- #


def yolo_to_xyxy(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> list[float]:
    """Normalised YOLO ``(xc, yc, w, h)`` -> absolute ``[x_min, y_min, x_max, y_max]``."""
    x_min = (xc - w / 2.0) * img_w
    y_min = (yc - h / 2.0) * img_h
    x_max = (xc + w / 2.0) * img_w
    y_max = (yc + h / 2.0) * img_h
    return [x_min, y_min, x_max, y_max]


def xyxy_to_yolo(box: list[float] | np.ndarray, img_w: int, img_h: int) -> list[float]:
    """Absolute ``[x_min, y_min, x_max, y_max]`` -> normalised ``(xc, yc, w, h)``."""
    x_min, y_min, x_max, y_max = (float(v) for v in box)
    return [
        ((x_min + x_max) / 2.0) / img_w,
        ((y_min + y_max) / 2.0) / img_h,
        (x_max - x_min) / img_w,
        (y_max - y_min) / img_h,
    ]


def clip_xyxy(box: list[float] | np.ndarray, img_w: int, img_h: int) -> list[float]:
    """Clip a box to the image rectangle."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return [
        min(max(x1, 0.0), img_w),
        min(max(y1, 0.0), img_h),
        min(max(x2, 0.0), img_w),
        min(max(y2, 0.0), img_h),
    ]


# --------------------------------------------------------------------------- #
# IoU / NMS
# --------------------------------------------------------------------------- #


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``a`` (N,4) and ``b`` (M,4) in xyxy format -> (N,M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def box_ioma(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over the *smaller* area. Catches boxes nested in a larger one
    (typical for tile/full-page duplicates) that plain IoU would not merge."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    smaller = np.minimum(area_a[:, None], area_b[None, :])
    return np.where(smaller > 0, inter / np.maximum(smaller, 1e-12), 0.0)


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    ioma_threshold: float | None = None,
) -> list[int]:
    """Greedy non-maximum suppression. Returns kept indices, highest score first.

    ``ioma_threshold`` additionally suppresses boxes mostly contained in a
    higher-scoring one (used to merge tile + full-page detections).
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = list(np.argsort(-scores, kind="stable"))
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        rest = np.array(order)
        iou = box_iou(boxes[i : i + 1], boxes[rest])[0]
        suppress = iou > iou_threshold
        if ioma_threshold is not None:
            suppress |= box_ioma(boxes[i : i + 1], boxes[rest])[0] > ioma_threshold
        order = [int(o) for o, s in zip(rest, suppress) if not s]
    return keep


# --------------------------------------------------------------------------- #
# Matching and aggregate metrics
# --------------------------------------------------------------------------- #


@dataclass
class MatchResult:
    """Outcome of matching predictions against ground truth on one page."""

    tp_pred: list[int] = field(default_factory=list)  # prediction indices that are TP
    fp_pred: list[int] = field(default_factory=list)  # prediction indices that are FP
    fn_gt: list[int] = field(default_factory=list)  # ground-truth indices missed
    matches: list[tuple[int, int, float]] = field(default_factory=list)  # (pred, gt, iou)

    @property
    def tp(self) -> int:
        return len(self.tp_pred)

    @property
    def fp(self) -> int:
        return len(self.fp_pred)

    @property
    def fn(self) -> int:
        return len(self.fn_gt)


def match_predictions(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> MatchResult:
    """Greedy one-to-one matching, highest-confidence predictions first."""
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    result = MatchResult()
    iou = box_iou(pred_boxes, gt_boxes)
    used_gt: set[int] = set()
    for p in np.argsort(-pred_scores, kind="stable"):
        p = int(p)
        best_gt, best_iou = -1, iou_threshold
        for g in range(len(gt_boxes)):
            if g in used_gt:
                continue
            if iou[p, g] >= best_iou:
                best_gt, best_iou = g, float(iou[p, g])
        if best_gt >= 0:
            used_gt.add(best_gt)
            result.tp_pred.append(p)
            result.matches.append((p, best_gt, best_iou))
        else:
            result.fp_pred.append(p)
    result.fn_gt = [g for g in range(len(gt_boxes)) if g not in used_gt]
    return result


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style 101-point AP.

    ``recall`` must be non-decreasing (cumulative). Precision is replaced by its
    monotone envelope, then sampled at recall = 0, 0.01, ..., 1; recall levels above
    the maximum reached contribute 0.
    """
    recall = np.asarray(recall, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    if len(recall) == 0:
        return 0.0
    envelope = np.flip(np.maximum.accumulate(np.flip(precision)))
    thresholds = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, thresholds, side="left")
    sampled = np.where(idx < len(recall), envelope[np.minimum(idx, len(recall) - 1)], 0.0)
    return float(sampled.mean())


def compute_ap(
    predictions: list[tuple[int, float, np.ndarray]],
    ground_truths: dict[int, np.ndarray],
    iou_threshold: float,
) -> float:
    """Single-class AP at one IoU threshold.

    ``predictions``: list of ``(image_id, score, xyxy)`` over the whole dataset.
    ``ground_truths``: ``image_id -> (N,4)`` array (images without GT may be omitted
    or hold an empty array, so their detections count as false positives).
    """
    n_gt = int(sum(len(v) for v in ground_truths.values()))
    if n_gt == 0:
        return 0.0
    preds = sorted(predictions, key=lambda t: -t[1])
    used: dict[int, set[int]] = {k: set() for k in ground_truths}
    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))
    for i, (img_id, _score, box) in enumerate(preds):
        gts = ground_truths.get(img_id, np.zeros((0, 4)))
        ious = box_iou(np.asarray(box).reshape(1, 4), gts)[0] if len(gts) else np.array([])
        best, best_iou = -1, iou_threshold
        for g, v in enumerate(ious):
            if g in used.setdefault(img_id, set()):
                continue
            if v >= best_iou:
                best, best_iou = g, float(v)
        if best >= 0:
            used[img_id].add(best)
            tp[i] = 1
        else:
            fp[i] = 1
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    recall = tpc / n_gt
    precision = tpc / np.maximum(tpc + fpc, 1e-12)
    return average_precision(recall, precision)


def map_50_95(
    predictions: list[tuple[int, float, np.ndarray]],
    ground_truths: dict[int, np.ndarray],
) -> tuple[float, float]:
    """Return ``(AP@0.5, AP@0.5:0.95)`` for a single class."""
    thresholds = np.linspace(0.5, 0.95, 10)
    aps = [compute_ap(predictions, ground_truths, float(t)) for t in thresholds]
    return aps[0], float(np.mean(aps))
