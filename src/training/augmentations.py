"""Photometric / acquisition-quality augmentations for scanned documents.

Geometric augmentation (small rotation, scale, translation) is delegated to
Ultralytics, which transforms images and boxes together. The degradations in
this module are **pixel-wise or resolution-preserving**: they never move content,
so bounding boxes stay exactly aligned. They are injected into the Ultralytics
training pipeline just before the final ``Format`` step (see ``train.py``).

Deliberately absent: perspective warps, strong blur, random erasing and
aggressive cropping, which can destroy the Data Matrix module structure.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field, fields
from typing import Any

import cv2
import numpy as np


@dataclass
class PhotometricConfig:
    enabled: bool = True
    probability: float = 0.5
    contrast_range: tuple[float, float] = (0.8, 1.2)
    brightness_range: tuple[float, float] = (-20.0, 20.0)
    blur_prob: float = 0.2
    blur_kernels: tuple[int, ...] = (3,)
    jpeg_prob: float = 0.3
    jpeg_quality_range: tuple[int, int] = (40, 90)
    noise_prob: float = 0.3
    noise_sigma_range: tuple[float, float] = (2.0, 8.0)
    downscale_prob: float = 0.2
    downscale_factor_range: tuple[float, float] = (0.6, 0.9)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "PhotometricConfig":
        d = d or {}
        names = {f.name for f in fields(cls)}
        kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        cfg = cls(**kwargs)
        for k in ("blur_prob", "jpeg_prob", "noise_prob", "downscale_prob", "probability"):
            if not 0.0 <= getattr(cfg, k) <= 1.0:
                raise ValueError(f"{k} must be in [0, 1], got {getattr(cfg, k)}")
        if any(k % 2 == 0 or k < 1 for k in cfg.blur_kernels):
            raise ValueError("blur_kernels must contain odd positive integers")
        lo, hi = cfg.downscale_factor_range
        if not 0.1 <= lo <= hi <= 1.0:
            raise ValueError("downscale_factor_range must satisfy 0.1 <= lo <= hi <= 1")
        return cfg


# --- individual degradations (all return an array with the SAME shape/dtype) --- #


def adjust_contrast_brightness(img: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def gaussian_blur(img: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def add_gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE)
    return img if dec is None else dec


def resolution_degrade(img: np.ndarray, factor: float) -> np.ndarray:
    """Downscale then upscale back to the original size (simulates a low-DPI scan)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


@dataclass
class PhotometricAugment:
    """Callable operating on an Ultralytics ``labels`` dict (``labels['img']``)."""

    cfg: PhotometricConfig = field(default_factory=PhotometricConfig)

    def apply(self, img: np.ndarray) -> np.ndarray:
        """Apply the degradation pipeline to a uint8 image (global ``random`` / ``np.random``)."""
        c = self.cfg
        if not c.enabled or random.random() >= c.probability:
            return img
        out = img
        if random.random() < c.downscale_prob:
            out = resolution_degrade(out, random.uniform(*c.downscale_factor_range))
        if random.random() < c.blur_prob:
            out = gaussian_blur(out, random.choice(c.blur_kernels))
        out = adjust_contrast_brightness(
            out, random.uniform(*c.contrast_range), random.uniform(*c.brightness_range)
        )
        if random.random() < c.noise_prob:
            out = add_gaussian_noise(out, random.uniform(*c.noise_sigma_range))
        if random.random() < c.jpeg_prob:
            out = jpeg_compress(out, random.randint(*c.jpeg_quality_range))
        return out

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        labels["img"] = self.apply(labels["img"])
        return labels


def ultralytics_augmentation_args(aug_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Translate the ``augmentation`` section of training.yaml to Ultralytics train() args.

    ``enabled: false`` zeroes every Ultralytics augmentation (controlled experiments).
    """
    disabled = {
        "degrees": 0.0, "translate": 0.0, "scale": 0.0, "shear": 0.0, "perspective": 0.0,
        "fliplr": 0.0, "flipud": 0.0, "mosaic": 0.0, "mixup": 0.0, "erasing": 0.0,
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "copy_paste": 0.0,
    }
    aug_cfg = aug_cfg or {}
    if not aug_cfg.get("enabled", True):
        return disabled
    return {**disabled, **dict(aug_cfg.get("geometric") or {})}


# --------------------------------------------------------------------------- #
# Injection into the Ultralytics training pipeline
# --------------------------------------------------------------------------- #

_log = logging.getLogger(__name__)


def _inject(dataset: Any, aug: PhotometricAugment) -> bool:
    """Insert ``aug`` right before Ultralytics' final ``Format`` transform (idempotent)."""
    compose = getattr(dataset, "transforms", None)
    transforms = getattr(compose, "transforms", None)
    if transforms is None:
        _log.warning("Unexpected Ultralytics dataset layout: photometric augmentation NOT installed.")
        return False
    if any(isinstance(t, PhotometricAugment) for t in transforms):
        return True
    idx = next((i for i, t in enumerate(transforms) if "Format" in type(t).__name__), None)
    if idx is None:
        _log.warning("Ultralytics 'Format' transform not found: photometric augmentation NOT installed.")
        return False
    transforms.insert(idx, aug)
    return True


def install_photometric_augmentation(trainer: Any, aug: PhotometricAugment) -> None:
    """Callback body (``on_pretrain_routine_end``).

    Ultralytics rebuilds the training transforms when ``close_mosaic`` triggers, which would
    drop our transform; ``trainer._close_dataloader_mosaic`` is wrapped to re-install it.
    Worker processes receive a copy of the dataset when the loader iterator is (re)created,
    so the loader is reset after each injection.
    """
    loader = trainer.train_loader
    if _inject(loader.dataset, aug):
        _log.info("Photometric augmentation installed in the training pipeline: %s", aug.cfg)
        if hasattr(loader, "reset"):
            loader.reset()
    original = getattr(trainer, "_close_dataloader_mosaic", None)
    if original is None:
        return

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        out = original(*args, **kwargs)
        if _inject(trainer.train_loader.dataset, aug) and hasattr(trainer.train_loader, "reset"):
            trainer.train_loader.reset()
        return out

    trainer._close_dataloader_mosaic = wrapped
