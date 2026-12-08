"""Drawing helpers (OpenCV for annotated pages, Matplotlib for evaluation galleries)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# BGR colours
GREEN = (60, 180, 60)
RED = (40, 40, 220)
ORANGE = (0, 140, 255)


def save_image(path: str | Path, image: np.ndarray, jpeg_quality: int = 92) -> Path:
    """Write an image; works with non-ASCII paths on Windows (unlike ``cv2.imwrite``)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if p.suffix.lower() in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(p.suffix or ".png", image, params)
    if not ok:
        raise OSError(f"Could not encode image for {p}")
    buf.tofile(str(p))
    return p


def _dashed_rect(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color, thickness: int, dash: int = 12) -> None:
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(int(np.hypot(b[0] - a[0], b[1] - a[1])), 1)
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            pa = (int(a[0] + (b[0] - a[0]) * s / length), int(a[1] + (b[1] - a[1]) * s / length))
            pb = (int(a[0] + (b[0] - a[0]) * e / length), int(a[1] + (b[1] - a[1]) * e / length))
            cv2.line(img, pa, pb, color, thickness)


def draw_boxes(
    image: np.ndarray,
    boxes: Sequence[Sequence[float]] | np.ndarray,
    scores: Sequence[float] | None = None,
    color: tuple[int, int, int] = GREEN,
    label: str | None = None,
    thickness: int | None = None,
    dashed: bool = False,
) -> np.ndarray:
    """Return a copy of ``image`` with ``[x1, y1, x2, y2]`` boxes drawn (thickness scales with image size)."""
    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    t = thickness or max(2, round(max(h, w) / 600))
    font_scale = max(0.5, max(h, w) / 1800)
    for i, box in enumerate(np.asarray(boxes, dtype=float).reshape(-1, 4)):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        if dashed:
            _dashed_rect(out, (x1, y1), (x2, y2), color, t)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, t)
        text = " ".join(s for s in (label, f"{scores[i]:.2f}" if scores is not None else None) if s)
        if text:
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, t // 2))
            ty = y1 - 4 if y1 - th - base - 4 >= 0 else y2 + th + base + 4
            cv2.rectangle(out, (x1, ty - th - base), (x1 + tw + 4, ty + base), color, -1)
            cv2.putText(out, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                        max(1, t // 2), cv2.LINE_AA)
    return out


def annotate_detections(image: np.ndarray, boxes, scores, class_name: str = "2d_doc") -> np.ndarray:
    """Annotated page for inference output (detections in green)."""
    return draw_boxes(image, boxes, scores, GREEN, class_name)


def annotate_evaluation(image: np.ndarray, tp_boxes=(), tp_scores=(), fp_boxes=(), fp_scores=(), fn_boxes=()) -> np.ndarray:
    """Green = correct detection, red = false positive, dashed orange = missed ground truth."""
    out = image.copy()
    if len(fn_boxes):
        out = draw_boxes(out, fn_boxes, None, ORANGE, "missed", dashed=True)
    if len(tp_boxes):
        out = draw_boxes(out, tp_boxes, list(tp_scores), GREEN, "TP")
    if len(fp_boxes):
        out = draw_boxes(out, fp_boxes, list(fp_scores), RED, "FP")
    return out


def crop_around(
    image: np.ndarray, box: Sequence[float], context: float = 5.0, min_size: int = 320
) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop a window centred on ``box`` (side = ``context`` x box size, at least ``min_size`` px).

    Returns ``(crop, (x_offset, y_offset))`` so other boxes can be shifted into crop coordinates.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(max(min_size, context * max(x2 - x1, y2 - y1)))
    side_w, side_h = min(side, w), min(side, h)
    left = int(min(max(cx - side_w / 2, 0), w - side_w))
    top = int(min(max(cy - side_h / 2, 0), h - side_h))
    return image[top : top + side_h, left : left + side_w], (left, top)


def shift_boxes(boxes, dx: float, dy: float) -> np.ndarray:
    b = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    b[:, [0, 2]] -= dx
    b[:, [1, 3]] -= dy
    return b


def make_gallery(
    items: list[tuple[np.ndarray, str]], out_path: str | Path, title: str, cols: int = 4, cell: float = 3.2
) -> Path | None:
    """Save a Matplotlib grid of ``(BGR image, caption)``; returns ``None`` if ``items`` is empty."""
    if not items:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = min(cols, len(items))
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cell * cols, (cell + 0.5) * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, caption) in zip(axes.flat, items):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap="gray")
        ax.set_title(caption, fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=130)
    plt.close(fig)
    logger.info("Saved gallery %s (%d items)", p, len(items))
    return p
