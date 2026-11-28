"""Sargı analizi: gerçek değeri bilinen sentetik yan görünüşlerle geometri ve sınıf.

Not: Bu testler algoritmanın geometrisini doğrular; gerçek kablo başarımını göstermez.
"""

import json
import math

import cv2
import numpy as np
import pytest

from core.status import MeasurementStatus
from core.types import ScoreType, WindingClass
from winding.analysis import analyze_winding, draw_winding_overlay
from winding.synthetic import render_wound_cable

CASES = [
    ("spiral", 15, 30, WindingClass.SPIRAL),
    ("spiral", 30, 24, WindingClass.SPIRAL),
    ("spiral", 45, 20, WindingClass.SPIRAL),
    ("spiral", 60, 16, WindingClass.SPIRAL),
    ("axial", 0, 30, WindingClass.PARALLEL_AXIAL),
    ("ring", 90, 40, WindingClass.PARALLEL_RING),
    ("cross", 35, 24, WindingClass.CROSS_WOUND),
    ("cross", 55, 18, WindingClass.CROSS_WOUND),
    ("braid", 35, 24, WindingClass.BRAIDED),
    ("braid", 50, 16, WindingClass.BRAIDED),
]


@pytest.mark.parametrize("kind,alpha,n,expected", CASES)
@pytest.mark.parametrize("axis", [0.0, 6.0])
def test_angle_period_and_class_on_synthetic(kind, alpha, n, expected, axis):
    img, tr = render_wound_cable(kind, alpha, n, axis_angle_deg=axis, seed=int(alpha) + int(axis))
    r = analyze_winding(img)
    assert r.classification.label is expected
    assert abs(r.axis_angle_deg - axis) < 0.5
    want = 2 if kind in ("cross", "braid") else 1
    assert len(r.families) == want
    for f in r.families:
        assert abs(f.angle.value - tr.alpha_deg) < 1.0
        assert f.perp_period.unit == "px"
        assert f.perp_period.value == pytest.approx(tr.perp_period_px, rel=0.02)
        assert f.angle.expanded_uncertainty is not None and f.angle.expanded_uncertainty < 2.0
    if want == 2:   # iki aile ters yönlü
        assert r.families[0].signed_angle_deg * r.families[1].signed_angle_deg < 0


def test_lay_length_and_wire_count_follow_geometry():
    img, tr = render_wound_cable("spiral", 30, 24, seed=5)
    r = analyze_winding(img)
    f = r.families[0]
    # P = π·D/tan α; D silüetten ölçüldüğü için (sentetik gölgelemede ≈ %7 küçük) adım da o kadar sapar
    assert f.lay_length.value == pytest.approx(math.pi * r.diameter_px / math.tan(math.radians(f.angle.value)))
    assert f.lay_length.value == pytest.approx(tr.lay_length_px, rel=0.12)
    assert abs(f.n_wires_est - tr.n_wires) <= 3
    assert f.axial_pitch.value == pytest.approx(tr.perp_period_px / math.sin(math.radians(30)), rel=0.03)
    assert any("d_tel/D" in n for n in f.lay_length.notes)


def test_rule_classification_is_never_validated_ok():
    img, _ = render_wound_cable("braid", 35, 24, seed=2)
    c = analyze_winding(img).classification
    assert c.status is MeasurementStatus.LOW_CONFIDENCE and not c.model_validated
    assert c.score_type is ScoreType.RULE_SCORE and 0 <= c.score <= 1
    assert any("olasılık değildir" in n for n in c.notes)


def test_plain_jacket_gives_unknown_not_a_fake_pattern():
    rng = np.random.default_rng(0)
    img = np.full((400, 640), 40, np.uint8)
    cv2.rectangle(img, (0, 90), (639, 310), 170, -1)
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 1.5) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    r = analyze_winding(img)
    assert r.classification.label is WindingClass.UNKNOWN and r.families == ()
    assert any("desen" in w for w in r.warnings)


def test_mm_only_with_scale_and_marked_estimated():
    img, _ = render_wound_cable("spiral", 30, 24, seed=1)
    px = analyze_winding(img)
    assert px.families[0].lay_length.unit == "px" and px.families[0].lay_length.calibration_id is None
    mm = analyze_winding(img, mm_per_px=0.05, scale_id="HIZLI-SIDE-1")
    f = mm.families[0]
    assert f.perp_period.unit == "mm" and f.perp_period.calibration_id == "HIZLI-SIDE-1"
    assert f.perp_period.value == pytest.approx(px.families[0].perp_period.value * 0.05)
    assert f.perp_period.status is MeasurementStatus.LOW_CONFIDENCE
    assert any("TAHMİNİ" in n for n in f.perp_period.notes)
    assert f.angle.unit == "deg" and f.angle.value == pytest.approx(px.families[0].angle.value)


def test_thin_cable_rejected_and_dict_is_json():
    img, _ = render_wound_cable("spiral", 30, 24, diameter_px=30, seed=1)
    r = analyze_winding(img)
    assert r.status in (MeasurementStatus.QUALITY_FAILED, MeasurementStatus.LOW_CONFIDENCE)
    img, _ = render_wound_cable("cross", 40, 20, seed=1)
    r = analyze_winding(img, keep_unrolled=True)
    json.dumps(r.as_dict())
    assert r.unrolled is not None and r.unrolled.ndim == 2
    over = draw_winding_overlay(img, r)
    assert over.shape == img.shape + (3,)


@pytest.mark.parametrize("n_cores", [1, 2, 4, 5])
def test_cross_section_image_is_not_a_winding(n_cores):
    from cross_section.synthetic import render_cross_section

    r = analyze_winding(render_cross_section(n_cores, seed=n_cores)[0])
    assert r.classification.label.value == "UNKNOWN" and r.families == ()
    assert any("Düzenli tel deseni bulunamadı" in w for w in r.warnings)


@pytest.mark.parametrize("kind,n,expected", [
    ("ring", 8, "PARALLEL_RING"), ("ring", 12, "PARALLEL_RING"),
    ("cross", 12, "CROSS_WOUND"), ("cross", 16, "CROSS_WOUND"),
    ("braid", 8, "BRAIDED"), ("braid", 12, "BRAIDED"), ("spiral", 8, "SPIRAL"),
])
def test_few_wires_classification(kind, n, expected):
    # az tel (pencerede az periyot): eskiden halka/çapraz/spiral örgü sanılıyordu
    a = 20 if kind != "ring" else 30
    img, _ = render_wound_cable(kind, a, n, seed=n + 3, noise=3)
    assert analyze_winding(img).classification.label.value == expected
