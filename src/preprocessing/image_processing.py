"""Optional image enhancement with an explicit original <-> processed coordinate mapping.

Design rules:
    * Nothing is applied by default (``PreprocessConfig()`` is the identity).
    * Output dimensions always equal input dimensions: deskew rotates on the same
      canvas (white fill), photometric steps do not move pixels.
    * Every call returns the 2x3 affine matrix ``M`` mapping **original -> processed**
      pixel coordinates, so predictions made on the processed image can be mapped
      back to the original page-image with :func:`boxes_to_original`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


@dataclass
class PreprocessConfig:
    """All enhancement options. Defaults leave the image untouched."""

    clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    denoise: bool = False
    denoise_strength: float = 5.0  # fastNlMeans "h"
    deskew: bool = False
    deskew_max_angle: float = 10.0
    deskew_min_angle: float = 0.3  # smaller estimated skews are ignored

    @property
    def is_identity(self) -> bool:
        return not (self.clahe or self.denoise or self.deskew)

    @classmethod
    def from_dict(cls, d: dict | None) -> "PreprocessConfig":
        d = d or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class ProcessedImage:
    image: np.ndarray
    matrix: np.ndarray = field(default_factory=lambda: IDENTITY.copy())  # original -> processed
    applied: list[str] = field(default_factory=list)
    skew_angle: float = 0.0  # degrees applied by deskew (cv2 convention: >0 = counter-clockwise)

    @property
    def inverse_matrix(self) -> np.ndarray:
        return invert_affine(self.matrix)


# --------------------------------------------------------------------------- #
# Affine helpers (the coordinate-mapping contract)
# --------------------------------------------------------------------------- #


def invert_affine(m: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(np.asarray(m, dtype=np.float64))


def compose_affine(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Matrix equivalent to applying ``first`` and then ``second`` (both 2x3)."""
    a = np.vstack([np.asarray(second, dtype=np.float64), [0, 0, 1]])
    b = np.vstack([np.asarray(first, dtype=np.float64), [0, 0, 1]])
    return (a @ b)[:2]


def transform_points(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return pts @ np.asarray(m, dtype=np.float64)[:, :2].T + np.asarray(m, dtype=np.float64)[:, 2]


def transform_boxes(boxes: np.ndarray, m: np.ndarray, img_w: int | None = None, img_h: int | None = None) -> np.ndarray:
    """Map xyxy boxes through ``m``; the result is the axis-aligned box enclosing
    the four transformed corners (exact for translation/scale, slightly larger
    for rotations). Optionally clipped to ``img_w`` x ``img_h``."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = np.zeros_like(b)
    for i, (x1, y1, x2, y2) in enumerate(b):
        corners = transform_points(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), m)
        out[i] = [corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()]
    if img_w is not None and img_h is not None:
        out[:, [0, 2]] = out[:, [0, 2]].clip(0, img_w)
        out[:, [1, 3]] = out[:, [1, 3]].clip(0, img_h)
    return out


def boxes_to_original(
    boxes_processed: np.ndarray, processed: ProcessedImage, orig_w: int | None = None, orig_h: int | None = None
) -> np.ndarray:
    """Map boxes predicted on ``processed.image`` back to original page-image pixels."""
    return transform_boxes(boxes_processed, processed.inverse_matrix, orig_w, orig_h)


def boxes_to_processed(boxes_original: np.ndarray, processed: ProcessedImage) -> np.ndarray:
    h, w = processed.image.shape[:2]
    return transform_boxes(boxes_original, processed.matrix, w, h)


# --------------------------------------------------------------------------- #
# Resizing (pure scaling, exact mapping)
# --------------------------------------------------------------------------- #


def resize_max_side(image: np.ndarray, max_side: int) -> ProcessedImage:
    """Downscale so that the longest side equals ``max_side`` (never upscales).
    The returned matrix is the pure scaling original -> resized."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return ProcessedImage(image, IDENTITY.copy(), [])
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    m = np.array([[new_w / w, 0, 0], [0, new_h / h, 0]], dtype=np.float64)
    return ProcessedImage(resized, m, [f"resize_max_side={max_side}"])


# --------------------------------------------------------------------------- #
# Enhancement primitives
# --------------------------------------------------------------------------- #


def to_gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Local contrast enhancement on luminance only (colours are preserved)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_denoise(image: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Non-local-means denoising (slow on full 300 DPI pages)."""
    if image.ndim == 2:
        return cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def _rotate(image: np.ndarray, angle: float, border: int | tuple = 0) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(
        image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border
    )
    return out, m


def estimate_skew_angle(
    image: np.ndarray, max_angle: float = 10.0, work_size: int = 1000, coarse_step: float = 1.0, fine_step: float = 0.1
) -> float:
    """Estimate the rotation (cv2 convention) that makes text lines horizontal.

    Projection-profile method: the correct angle maximises the variance of the
    row-wise ink histogram. Returns 0.0 for (almost) blank pages.
    """
    gray = to_gray(image)
    scale = min(1.0, work_size / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ink.mean() / 255.0 < 0.001:
        return 0.0

    def score(angle: float) -> float:
        rotated, _ = _rotate(ink, angle, 0)
        return float(np.var(rotated.sum(axis=1, dtype=np.float64)))

    coarse = np.arange(-max_angle, max_angle + 1e-9, coarse_step)
    best = max(coarse, key=score)
    fine = np.arange(best - coarse_step, best + coarse_step + 1e-9, fine_step)
    best = max(fine, key=score)
    return float(np.clip(best, -max_angle, max_angle))


def deskew(image: np.ndarray, max_angle: float = 10.0, min_angle: float = 0.3) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(image, matrix original->deskewed, angle)``; white fill, same canvas size."""
    angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(angle) < min_angle:
        return image, IDENTITY.copy(), 0.0
    border = 255 if image.ndim == 2 else (255, 255, 255)
    out, m = _rotate(image, angle, border)
    return out, m, angle


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def preprocess_image(image: np.ndarray, config: PreprocessConfig | None = None) -> ProcessedImage:
    """Apply the configured enhancements. Order: deskew -> denoise -> CLAHE.

    With the default config the input array is returned unchanged (identity map).
    """
    cfg = config or PreprocessConfig()
    result = ProcessedImage(image)
    if cfg.is_identity:
        return result
    out = image
    if cfg.deskew:
        out, m, angle = deskew(out, cfg.deskew_max_angle, cfg.deskew_min_angle)
        if angle != 0.0:
            result.matrix = compose_affine(m, result.matrix)
            result.applied.append(f"deskew({angle:+.2f}deg)")
            result.skew_angle = angle
    if cfg.denoise:
        out = apply_denoise(out, cfg.denoise_strength)
        result.applied.append("denoise")
    if cfg.clahe:
        out = apply_clahe(out, cfg.clahe_clip_limit, cfg.clahe_tile_grid)
        result.applied.append("clahe")
    if out.shape[:2] != image.shape[:2]:  # defensive: the contract is "dimensions preserved"
        raise AssertionError("Preprocessing must not change image dimensions.")
    result.image = out
    logger.debug("Preprocessing applied: %s", result.applied)
    return result
