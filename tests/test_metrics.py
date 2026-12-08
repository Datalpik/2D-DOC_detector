"""Bounding-box conversion, IoU, NMS, matching and AP."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.metrics import (
    average_precision,
    box_iou,
    clip_xyxy,
    compute_ap,
    map_50_95,
    match_predictions,
    nms,
    precision_recall_f1,
    xyxy_to_yolo,
    yolo_to_xyxy,
)


def test_yolo_to_xyxy_known_values():
    assert yolo_to_xyxy(0.5, 0.5, 0.2, 0.1, 1000, 500) == pytest.approx([400, 225, 600, 275])
    assert yolo_to_xyxy(0.1, 0.1, 0.2, 0.2, 100, 200) == pytest.approx([0, 0, 20, 40])


def test_round_trip_conversion():
    for box in ([10.0, 20.0, 110.0, 70.0], [0.0, 0.0, 640.0, 480.0], [5.5, 7.25, 8.5, 9.75]):
        yolo = xyxy_to_yolo(box, 640, 480)
        assert all(0.0 <= v <= 1.0 for v in yolo)
        assert yolo_to_xyxy(*yolo, 640, 480) == pytest.approx(box)


def test_xyxy_to_yolo_non_square_image_uses_correct_axes():
    xc, yc, w, h = xyxy_to_yolo([100, 50, 300, 150], img_w=400, img_h=200)
    assert (xc, yc, w, h) == pytest.approx((0.5, 0.5, 0.5, 0.5))


def test_clip_xyxy():
    assert clip_xyxy([-5, -5, 120, 90], 100, 80) == [0.0, 0.0, 100.0, 80.0]


def test_box_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert box_iou(a, b)[0] == pytest.approx([1.0, 50 / 150, 0.0])
    assert box_iou(np.zeros((0, 4)), b).shape == (0, 3)


def test_nms_keeps_best_and_separate_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
    scores = np.array([0.6, 0.9, 0.5])
    assert nms(boxes, scores, 0.5) == [1, 2]


def test_nms_containment_suppression():
    boxes = np.array([[0, 0, 100, 100], [40, 40, 60, 60]])  # small box inside big one: IoU 0.04
    scores = np.array([0.9, 0.8])
    assert nms(boxes, scores, 0.5) == [0, 1]
    assert nms(boxes, scores, 0.5, ioma_threshold=0.8) == [0]


def test_match_predictions_tp_fp_fn():
    gt = np.array([[0, 0, 10, 10], [100, 100, 120, 120]])
    pred = np.array([[1, 1, 10, 10], [200, 200, 210, 210], [0, 0, 10, 10]])
    scores = np.array([0.9, 0.8, 0.4])
    r = match_predictions(pred, scores, gt, 0.5)
    assert r.tp_pred == [0] and sorted(r.fp_pred) == [1, 2] and r.fn_gt == [1]  # 2nd match of GT 0 is a duplicate FP
    assert (r.tp, r.fp, r.fn) == (1, 2, 1)


def test_match_empty_cases():
    r = match_predictions(np.zeros((0, 4)), np.zeros(0), np.array([[0, 0, 5, 5]]))
    assert (r.tp, r.fp, r.fn) == (0, 0, 1)
    r = match_predictions(np.array([[0, 0, 5, 5]]), np.array([0.9]), np.zeros((0, 4)))
    assert (r.tp, r.fp, r.fn) == (0, 1, 0)


def test_precision_recall_f1():
    assert precision_recall_f1(8, 2, 2) == pytest.approx((0.8, 0.8, 0.8))
    assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)
    assert precision_recall_f1(0, 3, 0) == (0.0, 0.0, 0.0)


def test_average_precision_perfect_and_empty():
    assert average_precision(np.array([1.0]), np.array([1.0])) == pytest.approx(1.0, abs=0.02)
    assert average_precision(np.array([]), np.array([])) == 0.0


def test_ap_perfect_detector():
    gts = {0: np.array([[0, 0, 10, 10]]), 1: np.array([[5, 5, 15, 15]]), 2: np.zeros((0, 4))}
    preds = [(0, 0.9, np.array([0, 0, 10, 10])), (1, 0.8, np.array([5, 5, 15, 15]))]
    assert compute_ap(preds, gts, 0.5) == pytest.approx(1.0, abs=0.02)
    ap50, ap5095 = map_50_95(preds, gts)
    assert ap50 == pytest.approx(1.0, abs=0.02) and ap5095 == pytest.approx(1.0, abs=0.02)


def test_ap_false_positive_on_negative_page_lowers_ap():
    gts = {0: np.array([[0, 0, 10, 10]]), 1: np.zeros((0, 4))}
    good = [(0, 0.9, np.array([0, 0, 10, 10]))]
    bad = [(1, 0.95, np.array([0, 0, 10, 10])), (0, 0.9, np.array([0, 0, 10, 10]))]  # FP ranked first
    assert compute_ap(bad, gts, 0.5) < compute_ap(good, gts, 0.5)


def test_ap_missed_object_and_no_gt():
    gts = {0: np.array([[0, 0, 10, 10], [50, 50, 60, 60]])}
    preds = [(0, 0.9, np.array([0, 0, 10, 10]))]
    assert compute_ap(preds, gts, 0.5) == pytest.approx(0.5, abs=0.02)
    assert compute_ap(preds, {0: np.zeros((0, 4))}, 0.5) == 0.0


def test_map_5095_penalises_loose_boxes():
    gts = {0: np.array([[0, 0, 100, 100]])}
    loose = [(0, 0.9, np.array([0, 0, 100, 70]))]  # IoU 0.7
    ap50, ap5095 = map_50_95(loose, gts)
    assert ap50 == pytest.approx(1.0, abs=0.02) and 0.3 < ap5095 < 0.7
