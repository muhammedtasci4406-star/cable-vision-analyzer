"""CVA 1.0 Faz 2 (metroloji): ChArUco, düzlem kalibrasyonu, geçerlilik, belirsizlik motoru, ISO 1101 dairesellik,
çap profili, iki basamaklı ESF, manuel ölçüm.

Tüm görüntüler SENTETİKTİR (``simulation.board_views``, ``tools.benchmark_measurement_core``); kalibrasyon
YAZILIMININ doğruluğunu gösterir, gerçek kamera doğruluğunu değil.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from calibration.charuco import BoardSpec, board_image, calibrate_charuco, detect, write_board_pdf
from calibration.intrinsics import undistort_points
from calibration.plane import PlaneCalibration, calibrate_plane, calibrate_plane_from_image
from calibration.record import CalibrationRecord
from calibration.scale import fit_pin_regression
from calibration.scale_model import ScaleCalibration, ShapeKind
from calibration.validity import assess
from core.status import MeasurementStatus
from simulation.board_views import project, render_plane_view

SPEC = BoardSpec(9, 6, 20.0, 15.0)
PPM, MARGIN = 10.0, 10.0
K = np.array([[1000.0, 0, 400], [0, 1000.0, 300], [0, 0, 1]])
SIZE = (800, 600)


@pytest.fixture(scope="module")
def texture():
    return board_image(SPEC, px_per_mm=PPM, margin_mm=MARGIN)


def _view(texture, rvec, tvec, D=np.zeros(5)):
    return render_plane_view(texture, PPM, MARGIN, K, D, rvec, tvec, SIZE, supersample=3)


# ---------------------------------------------------------------- ChArUco


def test_board_spec_validation_and_scaling():
    with pytest.raises(ValueError):
        BoardSpec(2, 5, 20, 15)
    with pytest.raises(ValueError):
        BoardSpec(7, 5, 20, 25)            # işaretçi kareden büyük
    s = SPEC.with_measured_square(19.8)
    assert s.square_mm == 19.8 and s.marker_mm == pytest.approx(15.0 * 19.8 / 20.0)
    assert BoardSpec.from_dict(SPEC.as_dict()) == SPEC and SPEC.n_corners == 40


def test_board_image_detects_all_corners(texture):
    d = detect(texture, SPEC)
    assert d is not None and d.n == SPEC.n_corners
    ideal = (d.object_points[:, :2] + MARGIN) * PPM - 0.5
    assert np.abs(d.image_points - ideal).max() < 0.1


def test_board_pdf_is_true_size(tmp_path):
    from pypdf import PdfReader

    p = write_board_pdf(SPEC, tmp_path / "tahta.pdf")
    page = PdfReader(str(p)).pages[0]
    w_mm = float(page.mediabox.width) / 72 * 25.4
    assert w_mm == pytest.approx(297.0, abs=1.0)         # A4 yatay: 180 mm tahta + notlar sığar
    with pytest.raises(ValueError):
        write_board_pdf(BoardSpec(30, 20, 20, 15), tmp_path / "buyuk.pdf")


def test_charuco_calibration_recovers_camera(texture):
    D = np.array([-0.10, 0.02, 0, 0, 0])
    rng = np.random.default_rng(3)
    views = []
    for _ in range(10):
        rv = rng.normal(0, 0.3, 3)
        tv = np.array([rng.uniform(-110, -60), rng.uniform(-80, -40), rng.uniform(420, 560)])
        views.append(_view(texture, rv, tv, D))
    views.append(np.full((SIZE[1], SIZE[0]), 128, np.uint8))            # tahtasız kare atlanır
    cal, failed = calibrate_charuco(views, SPEC, min_views=6)
    assert failed == [10]
    assert cal.target == "CHARUCO" and cal.board == SPEC.as_dict()
    assert cal.rms_px < 0.3
    assert cal.K[0, 0] == pytest.approx(1000.0, rel=0.01)
    assert cal.D[0] == pytest.approx(-0.10, abs=0.03)


# ---------------------------------------------------------------- düzlem


def test_plane_calibration_measures_distance(texture):
    rv, tv = np.array([0.03, -0.02, 0.0]), np.array([-90.0, -60.0, 450.0])
    img = _view(texture, rv, tv)
    pc = calibrate_plane_from_image(img, SPEC)
    assert pc.quality in ("IYI", "KABUL") and pc.rms_px < 0.15
    assert pc.tilt_deg is None and any("İç kalibrasyon" in w for w in pc.warnings)
    a, b = project([[30, 30], [150, 90]], K, np.zeros(5), rv, tv)
    d, u, notes = pc.distance_mm(a, b, 0.05)
    assert d == pytest.approx(math.hypot(120, 60), abs=0.05) and 0 < u < 0.1 and not notes
    outside = project([[-40, -40]], K, np.zeros(5), rv, tv)[0]
    assert pc.distance_mm(outside, b)[2]                    # tahta dışı: ekstrapolasyon notu
    assert pc.sx_mm_per_px == pytest.approx(pc.sy_mm_per_px, rel=0.02)
    pc2 = PlaneCalibration.from_dict(pc.as_dict())
    assert pc2.distance_mm(a, b)[0] == pytest.approx(pc.distance_mm(a, b)[0])


def test_plane_with_intrinsics_uses_undistorted_coordinates(texture):
    from calibration.intrinsics import IntrinsicCalibration

    D = np.array([-0.15, 0.04, 0, 0, 0])
    intr = IntrinsicCalibration(SIZE, tuple(map(tuple, K)), tuple(D), 0.05, (), 12, 0.8, (9, 6), 20.0)
    rv, tv = np.array([0.15, -0.1, 0.0]), np.array([-90.0, -60.0, 450.0])
    img = _view(texture, rv, tv, D)
    pc = calibrate_plane_from_image(img, SPEC, intr)
    assert pc.tilt_deg == pytest.approx(math.degrees(np.linalg.norm(rv)), abs=0.5)
    raw = project([[30, 30], [150, 90]], K, D, rv, tv)
    und = undistort_points(raw, intr)                       # canlı akış mercek düzeltmeli
    assert pc.distance_mm(und[0], und[1])[0] == pytest.approx(math.hypot(120, 60), abs=0.06)
    # aynı kare önceden düzeltilmişse (points_undistorted) sonuç aynı olmalı
    fixed = cv2.undistort(img, intr.K, intr.D, None, intr.K)
    pc_u = calibrate_plane_from_image(fixed, SPEC, intr, points_undistorted=True)
    assert pc_u.distance_mm(und[0], und[1])[0] == pytest.approx(math.hypot(120, 60), abs=0.1)


def test_plane_rejects_too_few_points():
    from calibration.plane import PlaneCalibrationError

    with pytest.raises(PlaneCalibrationError):
        calibrate_plane(np.zeros((5, 2)), np.zeros((5, 3)), SIZE)


# ---------------------------------------------------------------- kayıt, ölçek, geçerlilik


def _plane_record(texture, view="SIDE", created=None):
    rv, tv = np.array([0.0, 0.0, 0.0]), np.array([-90.0, -60.0, 450.0])
    pc = calibrate_plane_from_image(_view(texture, rv, tv), SPEC)
    cam = {"camera_id": "c0", "backend": "FAKE", "width": SIZE[0], "height": SIZE[1], "properties": {"focus": 10.0}}
    kw = {} if created is None else {"created": created}
    return CalibrationRecord("KAL-T", view, cam, None, None, 450.0, plane=pc, **kw), cam, (rv, tv)


def test_plane_only_record_roundtrip_and_scale(texture, tmp_path):
    rec, cam, (rv, tv) = _plane_record(texture)
    assert rec.method == "PLANE_HOMOGRAPHY" and "düzlem" in rec.summary()
    back = CalibrationRecord.load(rec.save(tmp_path))
    assert back.regression is None and back.plane is not None
    s = back.to_scale()
    assert s.is_validated and s.method == "PLANE_HOMOGRAPHY" and s.plane is not None
    a, b = project([[40, 50], [40, 80]], K, np.zeros(5), rv, tv)     # 30 mm, Y yönünde
    v, u, notes = s.convert_at(float(np.hypot(*(b - a))), 0.05, tuple(a), tuple(b - a))
    assert v == pytest.approx(30.0, abs=0.05) and u > 0 and any("homografi" in n for n in notes)
    with pytest.raises(ValueError):
        CalibrationRecord("X", "SIDE", cam, None)               # ne pim ne düzlem


def test_validity_levels(texture):
    assert assess(None, None).level == "YOK"
    quick = ScaleCalibration.from_reference(10.0, 100.0, ShapeKind.SIDE)
    assert assess(None, scale=quick).level == "UYARI"
    rec, cam, _ = _plane_record(texture)
    v = assess(rec, cam)
    assert v.mm_allowed and v.level == "UYARI" and any("Pim regresyonu yok" in r for r in v.reasons)
    bad = dict(cam, width=640)
    v2 = assess(rec, bad)
    assert v2.level == "GECERSIZ" and not v2.mm_allowed
    old = (datetime.now().astimezone() - timedelta(days=400)).isoformat(timespec="seconds")
    rec_old, _, _ = _plane_record(texture, created=old)
    assert assess(rec_old, cam, max_age_days=365).level == "GECERSIZ"
    assert any("gün önce" in r for r in assess(rec_old, cam).reasons)
    reg = fit_pin_regression([2, 5, 10, 20], [20.1, 50.0, 100.2, 199.9], 0.001)
    full = CalibrationRecord("KAL-P", "SIDE", cam, reg, None, 450.0, plane=rec.plane)
    assert full.method == "PIN_REGRESSION+PLANE"


# ---------------------------------------------------------------- belirsizlik motoru


def test_uncertainty_engine_budget():
    from uncertainty.engine import diameter_uncertainty

    reg = fit_pin_regression([2, 5, 10, 20], [20.1, 50.0, 100.2, 199.9], 0.001)
    cam = {"camera_id": "c0", "width": 800, "height": 600, "properties": {}}
    from calibration.intrinsics import IntrinsicCalibration

    intr = IntrinsicCalibration(SIZE, tuple(map(tuple, K)), (0, 0, 0, 0, 0), 0.2, (), 12, 0.8, (9, 6), 20.0)
    rec = CalibrationRecord("KAL-U", "SIDE", cam, reg, intr, 150.0)
    s = rec.to_scale()
    du = diameter_uncertainty(100.0, 0.05, s, "SIDE")
    comps = du.budget.components
    assert set(comps) == {"olcek", "kenar", "mercek", "perspektif", "konum"}
    assert comps["konum"] is None and "konum" in du.budget.missing
    assert comps["kenar"] == pytest.approx(0.05 * reg.a)
    assert comps["mercek"] == pytest.approx(0.2 * reg.a)
    assert comps["perspektif"] > 0
    assert du.U_mm == pytest.approx(2 * du.u_mm)
    assert any("eksik" in n for n in du.notes)
    # uç kesitte perspektif bileşeni yok; konum verilirse bütçe tamamlanır
    rec2 = CalibrationRecord("KAL-U2", "ROUND", cam, reg, intr, 150.0, position_u_mm=0.003)
    du2 = diameter_uncertainty(100.0, 0.05, rec2.to_scale(), "ROUND")
    assert "perspektif" not in du2.budget.components and du2.budget.as_dict()["complete"]


def test_live_to_mm_uses_engine():
    from core.types import MeasuredValue
    from image_processing.live_diameter import to_mm

    reg = fit_pin_regression([2, 5, 10, 20], [20.1, 50.0, 100.2, 199.9], 0.001)
    rec = CalibrationRecord("KAL-L", "SIDE", {"width": 800, "height": 600}, reg, None, 200.0)
    mv = to_mm(MeasuredValue(80.0, "px", MeasurementStatus.OK, "t", std_uncertainty=0.05), rec.to_scale(),
               ShapeKind.SIDE)
    assert mv.status is MeasurementStatus.OK and mv.expanded_uncertainty == pytest.approx(2 * mv.std_uncertainty)
    assert any("Belirsizlik bütçesi eksik" in n for n in mv.notes)


# ---------------------------------------------------------------- dairesellik, biçim, profil


def test_roundness_reference_profiles():
    from measurement.roundness import roundness

    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    r = 40 + 0.5 * np.cos(3 * t)
    res = roundness(np.column_stack([10 + r * np.cos(t), 20 + r * np.sin(t)]), u_point_px=0.02)
    assert res.mzc_px == pytest.approx(1.0, abs=0.01) and res.resolved
    ell = roundness(np.column_stack([41 * np.cos(t), 39 * np.sin(t)]))
    assert ell.mzc_px == pytest.approx(2.0, abs=0.02)
    assert ell.mcc_d_px == pytest.approx(82.0, abs=0.05) and ell.mic_d_px == pytest.approx(78.0, abs=0.05)
    rng = np.random.default_rng(0)
    noisy = np.column_stack([40 * np.cos(t), 40 * np.sin(t)]) + rng.normal(0, 0.05, (120, 2))
    rn = roundness(noisy, u_point_px=0.05)
    assert rn.mzc_px <= rn.lsc_px + 1e-9 and rn.resolved is False      # yalnız gürültü
    with pytest.raises(ValueError):
        roundness(np.zeros((5, 2)))


def test_round_shape_reports_roundness_in_mm():
    from diameter.shape import round_shape

    t = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    r = 50 + 0.8 * np.cos(2 * t)
    sc = ScaleCalibration(0.02, "K1", ShapeKind.ROUND, method="PIN_REGRESSION")
    sh = round_shape(np.column_stack([r * np.cos(t), r * np.sin(t)]), sc, face_perpendicular=True, u_px=0.05)
    assert sh.roundness["mzc_px"] == pytest.approx(1.6, abs=0.02)
    assert sh.roundness["mzc_mm"] == pytest.approx(0.032, abs=0.001)


def test_diameter_profile_taper_and_outlier():
    from measurement.diameter_profile import analyze_profile

    t = np.arange(0, 210, 10.0)
    d = 60 + 0.01 * t
    d[7] += 3.0                                    # şişkinlik
    sc = ScaleCalibration(0.05, "K2", ShapeKind.SIDE, method="PIN_REGRESSION")
    p = analyze_profile(t, d, sc)
    assert p.slope == pytest.approx(0.01, abs=1e-4) and p.outliers == (7,)
    assert p.mm["taper_mm_per_100mm"] == pytest.approx(1.0, abs=0.01)
    assert any("koniklik" in n for n in p.notes)
    assert analyze_profile([1, 2], [3, 4]) is None


def test_live_side_result_has_profile():
    from image_processing.live_diameter import Roi, analyze_frame
    from tools.benchmark_measurement_core import render_band

    img, truth = render_band(60.0, 2.0)
    r = analyze_frame(img, Roi(0, 0, img.shape[1], img.shape[0]))
    assert r.profile is not None and r.profile.n >= 10
    assert r.profile.median_px == pytest.approx(truth, abs=0.3)
    assert r.as_dict()["profile"]["diameters_px"]


# ---------------------------------------------------------------- iki basamaklı ESF


def test_double_esf_separates_thin_layer():
    from measurement.edge_subpixel import fit_esf2_batch, fit_esf_batch, norm_cdf

    s = np.arange(-16, 16.01, 0.25)
    S = np.tile(s, (6, 1))
    rng = np.random.default_rng(1)
    V = 120 - 50 * norm_cdf((S + 7.5) / 2.5) + 155 * norm_cdf(S / 2.5) + rng.normal(0, 1.0, S.shape)
    W = np.ones_like(S, dtype=bool)
    two = fit_esf2_batch(S, V, W, np.full(6, 0.8), np.full(6, -5.0), 2.0)
    one = fit_esf_batch(S, V, W, np.full(6, 0.8), 2.0)
    assert two["ok"].all() and np.abs(two["s0"]).max() < 0.1
    assert np.abs(one["s0"]).mean() > 0.3                     # tek basamak modeli kayar


# ---------------------------------------------------------------- manuel ölçüm


def _band_image(width_px=60.0, h=200, w=300):
    from tools.benchmark_measurement_core import render_band

    img, truth = render_band(width_px, 1.5)
    return img, truth


def test_manual_two_points_snap_and_scales(texture):
    from calibration.validity import CalibrationValidity
    from image_processing.live_diameter import Roi, analyze_frame
    from measurement.manual import measure_two_points

    img, truth = _band_image()
    r = analyze_frame(img, Roi(0, 0, img.shape[1], img.shape[0]))
    (l0, l1), (r0, r1) = r.edge_lines
    mid_l = (np.array(l0) + np.array(l1)) / 2
    n = np.array(r1) - np.array(r0)
    normal = np.array([-n[1], n[0]]) / np.hypot(*n)
    centre = mid_l + normal * (truth / 2) * (1 if np.dot(normal, np.array(r0) - mid_l) > 0 else -1)
    sign = 1 if np.dot(normal, np.array(r0) - mid_l) > 0 else -1
    p1 = centre - sign * normal * (truth / 2 + 2.5)          # kenarlardan ~2,5 px dışarı tıklanmış
    p2 = centre + sign * normal * (truth / 2 + 2.5)
    m = measure_two_points(p1, p2, None, img, snap=True)
    assert all(m.snapped) and m.distance_px.value == pytest.approx(truth, abs=0.15)
    assert m.distance_mm.status is MeasurementStatus.NOT_CALIBRATED and m.distance_mm.value is None
    free = measure_two_points(p1, p2, None, img, snap=False)
    assert free.distance_px.value == pytest.approx(truth + 5.0, abs=0.01)
    sc = ScaleCalibration(0.05, "K3", ShapeKind.SIDE, method="PIN_REGRESSION")
    mm = measure_two_points(p1, p2, sc, img, snap=True)
    assert mm.distance_mm.value == pytest.approx(truth * 0.05, abs=0.01) and mm.distance_mm.std_uncertainty > 0
    blocked = measure_two_points(p1, p2, sc, img, snap=True,
                                 validity=CalibrationValidity("GECERSIZ", ("kamera uyumsuz",)))
    assert blocked.distance_mm.value is None
    rec, _cam, (rv, tv) = _plane_record(texture)
    a, b = project([[40, 50], [140, 50]], K, np.zeros(5), rv, tv)
    pm = measure_two_points(a, b, rec.to_scale())
    assert pm.distance_mm.value == pytest.approx(100.0, abs=0.05)


def test_camera_profile_keeps_calibration_id():
    from camera.profiles import CameraProfile

    p = CameraProfile("P", 0, "FAKE", 640, 480, {}, calibration_id="KAL-SIDE-1")
    assert CameraProfile.from_dict(p.as_dict()).calibration_id == "KAL-SIDE-1"
    assert CameraProfile.from_dict({k: v for k, v in p.as_dict().items() if k != "calibration_id"}).calibration_id == ""
