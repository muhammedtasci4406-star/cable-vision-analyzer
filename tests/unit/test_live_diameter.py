"""Canlı çap algoritması: bilinen geometrili sentetik görüntülerle."""

import numpy as np
import pytest

from core.status import MeasurementStatus
from image_processing.live_diameter import Roi, ScaleCalibration, ShapeKind, analyze_frame, to_mm
from tools.make_synthetic import end_view, side_view

ROI70 = Roi.centered(640, 480, 0.7)
ROI90 = Roi.centered(640, 480, 0.9)


@pytest.mark.parametrize("angle", [0, 7, 15, 30, 45, 60, 90, 135])
@pytest.mark.parametrize("diameter", [12.3, 40.0, 80.4, 150.6])
def test_side_view_subpixel_accuracy(angle, diameter):
    img = side_view(diameter_px=diameter, angle_deg=angle, blur_sigma=1.2, noise_std=2.0, seed=angle)
    r = analyze_frame(img, ROI70)
    assert r.kind is ShapeKind.SIDE
    assert r.status is MeasurementStatus.OK
    assert r.diameter_px.value == pytest.approx(diameter, abs=0.25)
    assert r.diameter_px.unit == "px"
    assert len(r.edge_lines) == 2


def test_side_view_polarity_independent():
    dark_on_light = side_view(diameter_px=60.0, background=230, cable=40)
    light_on_dark = side_view(diameter_px=60.0, background=30, cable=200)
    a = analyze_frame(dark_on_light, ROI70).diameter_px.value
    b = analyze_frame(light_on_dark, ROI70).diameter_px.value
    assert a == pytest.approx(60.0, abs=0.2) and b == pytest.approx(60.0, abs=0.2)


def test_side_view_axis_angle_reported():
    r = analyze_frame(side_view(diameter_px=50, angle_deg=20), ROI70)
    ang = r.axis_angle_deg % 180
    assert min(abs(ang - 20), abs(ang - 200 % 180)) < 0.5


@pytest.mark.parametrize("diameter", [30.2, 80.0, 120.7, 250.1])
@pytest.mark.parametrize("inner", [None, 0.5])
def test_round_cross_section(diameter, inner):
    img = end_view(diameter_px=diameter, inner_diameter_px=(diameter * inner if inner else None),
                   center=(330.3, 236.8), noise_std=2.0)
    r = analyze_frame(img, ROI90)
    assert r.kind is ShapeKind.ROUND
    assert r.status is MeasurementStatus.OK
    assert r.diameter_px.value == pytest.approx(diameter, abs=0.25)
    cx, cy, rad = r.circle
    assert cx == pytest.approx(330.3, abs=0.2) and cy == pytest.approx(236.8, abs=0.2)


def test_elliptic_section_is_low_confidence():
    import cv2
    img = np.full((480, 640, 3), 30, np.uint8)
    cv2.ellipse(img, (320, 240), (80, 60), 0, 0, 360, (200, 200, 200), -1, cv2.LINE_AA)
    r = analyze_frame(img, ROI90)
    assert r.kind is ShapeKind.ROUND and r.status is MeasurementStatus.LOW_CONFIDENCE
    assert any("eliptik" in w for w in r.warnings)


def test_empty_frame_gives_cable_not_found_and_no_value():
    r = analyze_frame(np.full((480, 640, 3), 128, np.uint8), ROI70)
    assert r.status is MeasurementStatus.CABLE_NOT_FOUND
    assert r.diameter_px.value is None and r.diameter_mm.value is None


def test_low_contrast_rejected():
    img = side_view(diameter_px=60, background=120, cable=110, blur_sigma=0.5)
    r = analyze_frame(img, ROI70)
    assert r.status in (MeasurementStatus.QUALITY_FAILED, MeasurementStatus.CABLE_NOT_FOUND)
    assert r.diameter_px.value is None


def test_object_touching_one_border_is_not_measured():
    """Çerçeveye kısmen giren yuvarlak nesne: ölçülmez."""
    img = end_view(diameter_px=150, center=(320 - 288 + 10, 240))
    r = analyze_frame(img, ROI90)
    assert r.diameter_px.value is None


def test_without_scale_mm_is_not_calibrated():
    r = analyze_frame(side_view(diameter_px=60), ROI70)
    assert r.diameter_mm.value is None
    assert r.diameter_mm.status is MeasurementStatus.NOT_CALIBRATED


def test_quick_scale_gives_estimated_mm():
    ref = analyze_frame(side_view(diameter_px=100.0), ROI70)
    scale = ScaleCalibration.from_reference(8.0, ref.diameter_px.value, ShapeKind.SIDE)
    assert not scale.is_validated
    r = analyze_frame(side_view(diameter_px=50.0), ROI70, scale)
    assert r.diameter_mm.value == pytest.approx(4.0, abs=0.02)
    assert r.diameter_mm.status is MeasurementStatus.LOW_CONFIDENCE   # asla OK değil
    assert r.diameter_mm.calibration_id.startswith("HIZLI-SIDE")
    assert any("TAHMİNİ" in n for n in r.diameter_mm.notes)


def test_scale_from_other_view_is_mismatch():
    scale = ScaleCalibration.from_reference(8.0, 100.0, ShapeKind.ROUND)
    r = analyze_frame(side_view(diameter_px=50.0), ROI70, scale)
    assert r.diameter_mm.value is None
    assert r.diameter_mm.status is MeasurementStatus.CALIBRATION_MISMATCH


def test_scale_rejects_bad_reference():
    with pytest.raises(ValueError):
        ScaleCalibration.from_reference(0.0, 100.0, ShapeKind.SIDE)


def test_to_mm_propagates_unmeasured():
    r = analyze_frame(np.full((480, 640, 3), 128, np.uint8), ROI70)
    out = to_mm(r.diameter_px, ScaleCalibration.from_reference(1, 10, ShapeKind.SIDE), ShapeKind.SIDE)
    assert out.value is None


def test_result_serializable():
    import json
    r = analyze_frame(end_view(diameter_px=100), ROI90)
    json.dumps(r.as_dict())


def test_roi_helpers():
    assert Roi.centered(1000, 500, 0.5) == Roi(250, 125, 500, 250)
    assert Roi(-10, -10, 100, 100).clipped(50, 50) == Roi(0, 0, 50, 50)


def test_live_analysis_fast_enough_on_1080p():
    img = side_view(width=1920, height=1080, diameter_px=200, supersample=2)
    from image_processing.round_detector import RoundTracker

    roi = Roi.centered(1920, 1080, 0.5)
    analyze_frame(img, roi)  # ısınma
    # Tam tarama (2 sn'de bir) daha yavaştır; aradaki karelerde yan görünüş ölçümü hızlı olmalı.
    full = min(analyze_frame(img, roi).processing_ms for _ in range(3))
    assert full < 400, full
    tr = RoundTracker(rescan_interval_s=2.0)
    analyze_frame(img, roi, tracker=tr)
    between = min(analyze_frame(img, roi, tracker=tr).processing_ms for _ in range(3))
    assert between < 200, between      # yük altındaki test makinesinde ~60–120 ms
