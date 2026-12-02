"""Aşama 5.2: biçim ölçüsü (ovalite). Sentetik elips ve çizilmiş görüntülerle."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from core.status import MeasurementStatus
from core.types import MeasuredValue
from diameter.shape import (
    feret_diameters,
    ovality_from_rotations,
    round_shape,
    side_shape,
)
from image_processing.live_diameter import (
    Roi,
    ScaleCalibration,
    ShapeKind,
    analyze_frame,
)


def _ellipse_pts(a: float, b: float, ang_deg: float = 0.0, n: int = 360, noise: float = 0.0, seed: int = 0):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = a / 2 * np.cos(t), b / 2 * np.sin(t)
    c, s = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    p = np.stack([c * x - s * y + 300, s * x + c * y + 200], 1)
    return p + np.random.default_rng(seed).normal(0, noise, p.shape) if noise else p


def test_round_shape_ellipse_px_and_mm():
    p = _ellipse_pts(220.0, 200.0, ang_deg=30.0, noise=0.3)
    r = round_shape(p, None, face_perpendicular=True, u_px=0.3)
    assert r.status is MeasurementStatus.OK
    assert r.d_max.value is None and r.d_max.status is MeasurementStatus.NOT_CALIBRATED   # mm yok
    assert r.longitudinal["d_max_px"] == pytest.approx(220.0, abs=0.5)
    assert r.longitudinal["d_min_px"] == pytest.approx(200.0, abs=0.5)
    assert r.ovality_pct.value == pytest.approx(100 * 20 / 210, abs=0.4)
    assert r.ellipse_angle_deg == pytest.approx(30.0, abs=2.0)
    assert r.feret_max_px == pytest.approx(220.0, abs=1.5) and r.feret_min_px == pytest.approx(200.0, abs=1.5)

    scale = ScaleCalibration(0.05, "KAL-ROUND-T", ShapeKind.ROUND, method="PIN_REGRESSION", offset_mm=0.2)
    rm = round_shape(p, scale, face_perpendicular=True, u_px=0.3)
    assert rm.d_max.value == pytest.approx(220 * 0.05 + 0.2, abs=0.03)
    assert rm.ovality_abs.value == pytest.approx(20 * 0.05, abs=0.03)    # sabit terim farkta yok
    assert rm.d_max.calibration_id == "KAL-ROUND-T"
    wrong = ScaleCalibration(0.05, "KAL-SIDE-T", ShapeKind.SIDE, method="PIN_REGRESSION")
    assert round_shape(p, wrong).d_max.status is MeasurementStatus.CALIBRATION_MISMATCH


def test_round_shape_not_perpendicular_is_low_confidence():
    r = round_shape(_ellipse_pts(200.0, 200.0), None)
    assert r.status is MeasurementStatus.LOW_CONFIDENCE
    assert r.ovality_pct.value == pytest.approx(0.0, abs=0.1)
    assert any("dikliği" in n for n in r.notes)
    assert round_shape(np.zeros((4, 2))).status is MeasurementStatus.INVALID


def test_feret_detects_non_elliptic_section():
    # 2:1 dikdörtgen (düz kablo): elips büyük ekseni Feret en büyükten (köşegen) farklı
    xs = np.linspace(0, 200, 60)
    ys = np.linspace(0, 100, 30)
    rect = np.concatenate([np.stack([xs, np.zeros_like(xs)], 1), np.stack([xs, np.full_like(xs, 100)], 1),
                           np.stack([np.zeros_like(ys), ys], 1), np.stack([np.full_like(ys, 200), ys], 1)])
    fmin, fmax, _ = feret_diameters(rect)
    assert fmin == pytest.approx(100, abs=0.5) and fmax == pytest.approx(math.hypot(200, 100), abs=1.0)
    r = round_shape(rect, None, face_perpendicular=True)
    assert r.status is MeasurementStatus.LOW_CONFIDENCE and any("elips biçiminde değil" in n for n in r.notes)


def test_side_shape_ovality_not_applicable():
    r = side_shape({"min": 98.0, "max": 102.0, "median": 100.0, "std": 1.0, "n": 21.0},
                   ScaleCalibration(0.1, "K", ShapeKind.SIDE, method="PIN_REGRESSION"))
    assert r.status is MeasurementStatus.NOT_APPLICABLE
    assert r.ovality_pct.value is None
    assert r.longitudinal["range_pct"] == pytest.approx(4.0)
    assert r.longitudinal["range_mm"] == pytest.approx(0.4)


def test_ovality_from_rotations():
    mv = [MeasuredValue(v, "mm", MeasurementStatus.OK, "t", std_uncertainty=0.01, calibration_id="K")
          for v in (10.20, 10.05, 9.90, 10.06)]
    r = ovality_from_rotations(mv, [0, 45, 90, 135])
    assert r.status is MeasurementStatus.OK
    assert r.d_max.value == pytest.approx(10.20) and r.d_min.value == pytest.approx(9.90)
    assert r.ovality_abs.value == pytest.approx(0.30)
    assert r.ovality_pct.value == pytest.approx(100 * 0.30 / np.mean([10.20, 10.05, 9.90, 10.06]))
    assert ovality_from_rotations(mv[:2]).status is MeasurementStatus.INVALID
    bad = mv[:2] + [MeasuredValue(10.0, "mm", MeasurementStatus.OK, "t", calibration_id="BASKA")]
    assert ovality_from_rotations(bad).status is MeasurementStatus.CALIBRATION_MISMATCH
    clumped = ovality_from_rotations(mv, [0, 10, 20, 30])
    assert clumped.status is MeasurementStatus.LOW_CONFIDENCE


def test_live_frame_includes_shape():
    img = np.full((480, 640, 3), 235, np.uint8)
    cv2.ellipse(img, (320, 240), (110, 95), 20, 0, 360, (40, 40, 40), -1)
    img = cv2.GaussianBlur(img, (5, 5), 1.0)
    res = analyze_frame(img, Roi(0, 0, 640, 480), detect_round=True)
    assert res.kind is ShapeKind.ROUND and res.shape is not None
    d = res.as_dict()["shape"]
    assert d["view"] == "ROUND"
    assert res.shape.longitudinal["d_max_px"] == pytest.approx(220, abs=3)
    assert res.shape.longitudinal["d_min_px"] == pytest.approx(190, abs=3)
    # Yan görünüş: çerçeveyi geçen bant
    side = np.full((480, 640, 3), 235, np.uint8)
    side[200:280, :] = 40
    rs = analyze_frame(side, Roi(0, 0, 640, 480), detect_round=False)
    assert rs.kind is ShapeKind.SIDE and rs.shape is not None
    assert rs.shape.status is MeasurementStatus.NOT_APPLICABLE
