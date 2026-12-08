"""Image preprocessing and original <-> processed coordinate mapping."""

from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing.image_processing import (
    IDENTITY,
    PreprocessConfig,
    ProcessedImage,
    apply_clahe,
    boxes_to_original,
    boxes_to_processed,
    compose_affine,
    estimate_skew_angle,
    preprocess_image,
    resize_max_side,
    transform_boxes,
    transform_points,
)


def text_page(angle: float = 0.0, w: int = 600, h: int = 800) -> np.ndarray:
    img = np.full((h, w, 3), 255, np.uint8)
    for y in range(100, 700, 24):
        cv2.line(img, (60, y), (540, y), (0, 0, 0), 5)
    if angle:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))
    return img


def test_default_config_is_identity():
    img = text_page()
    out = preprocess_image(img)
    assert out.image is img and out.applied == []
    assert np.allclose(out.matrix, IDENTITY)
    assert PreprocessConfig().is_identity


def test_dimensions_preserved_for_every_option():
    img = text_page(3.0)
    out = preprocess_image(img, PreprocessConfig(clahe=True, denoise=True, deskew=True))
    assert out.image.shape == img.shape and out.image.dtype == np.uint8
    assert {a.split("(")[0] for a in out.applied} == {"deskew", "denoise", "clahe"}


def test_grayscale_input_supported():
    gray = cv2.cvtColor(text_page(), cv2.COLOR_BGR2GRAY)
    out = preprocess_image(gray, PreprocessConfig(clahe=True, denoise=True))
    assert out.image.ndim == 2 and out.image.shape == gray.shape


def test_clahe_increases_contrast_of_flat_image():
    flat = np.random.default_rng(0).integers(100, 120, (100, 100), dtype=np.uint8)
    assert apply_clahe(flat).std() > flat.std()


def test_skew_estimation_recovers_angle():
    est = estimate_skew_angle(text_page(4.0), max_angle=10)
    assert abs(abs(est) - 4.0) < 0.8
    assert estimate_skew_angle(np.full((200, 200, 3), 255, np.uint8)) == 0.0  # blank page


def test_deskew_reduces_skew_and_maps_boxes_back():
    img = text_page(4.0)
    out = preprocess_image(img, PreprocessConfig(deskew=True))
    assert out.skew_angle != 0.0
    assert abs(estimate_skew_angle(out.image, max_angle=10)) < abs(estimate_skew_angle(img, max_angle=10))
    box = np.array([[100.0, 150.0, 180.0, 230.0]])
    back = boxes_to_original(boxes_to_processed(box, out), out)
    # the axis-aligned enclosure of a rotated box is larger: it must contain the original box
    assert back[0, 0] <= 100.5 and back[0, 1] <= 150.5 and back[0, 2] >= 179.5 and back[0, 3] >= 229.5


def test_rotation_mapping_round_trip_for_points():
    out = preprocess_image(text_page(4.0), PreprocessConfig(deskew=True))
    pts = np.array([[100.0, 100.0], [300.0, 400.0]])
    round_trip = transform_points(transform_points(pts, out.matrix), out.inverse_matrix)
    assert np.allclose(round_trip, pts, atol=1e-6)


def test_transform_boxes_translation_and_scale_exact():
    m = np.array([[2.0, 0, 10], [0, 0.5, -5]])
    out = transform_boxes(np.array([[10, 20, 30, 60]]), m)
    assert np.allclose(out, [[30, 5, 70, 25]])


def test_clip_to_image():
    m = np.array([[1.0, 0, 50], [0, 1.0, 0]])
    out = transform_boxes(np.array([[0, 0, 100, 10]]), m, img_w=120, img_h=100)
    assert out[0, 2] == 120


def test_compose_affine_order():
    a = np.array([[1.0, 0, 10], [0, 1, 0]])  # shift x by 10
    b = np.array([[2.0, 0, 0], [0, 2, 0]])  # scale by 2
    both = compose_affine(b, a)  # first a, then b
    assert np.allclose(transform_boxes(np.array([[0, 0, 1, 1]]), both), [[20, 0, 22, 2]])


def test_resize_max_side_mapping():
    img = np.zeros((1000, 2000, 3), np.uint8)
    res = resize_max_side(img, 1000)
    assert res.image.shape[:2] == (500, 1000)
    box = np.array([[200.0, 100.0, 400.0, 300.0]])
    assert np.allclose(boxes_to_processed(box, res), [[100, 50, 200, 150]])
    assert np.allclose(boxes_to_original(boxes_to_processed(box, res), res), box)
    small = resize_max_side(np.zeros((100, 100, 3), np.uint8), 1000)  # never upscales
    assert small.image.shape[:2] == (100, 100) and small.applied == []


def test_processed_image_inverse_of_identity():
    assert np.allclose(ProcessedImage(np.zeros((5, 5, 3), np.uint8)).inverse_matrix, IDENTITY)
