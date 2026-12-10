"""Aşama 5.1: kalibrasyon modülü.

İç kalibrasyon testi: bilinen K ve bozulmayla SENTETİK olarak çizilmiş satranç tahtası görüntülerinden
parametrelerin geri bulunması. Gerçek kamera doğruluğu hakkında bir şey söylemez.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from calibration.budget import UncertaintyBudget, perspective_bound_mm, rectangular
from calibration.intrinsics import CalibrationError, calibrate, undistort_points
from calibration.record import CalibrationRecord, check_match
from calibration.scale import ScaleFitError, fit_pin_regression
from core.status import MeasurementStatus
from core.types import MeasuredValue
from image_processing.live_diameter import ScaleCalibration, ShapeKind, to_mm
from simulation.virtual_camera import VirtualCamera

W, H = 640, 480
K_TRUE = np.array([[600.0, 0, 322.0], [0, 600.0, 238.0], [0, 0, 1]])
D_TRUE = np.array([-0.18, 0.05, 0.0, 0.0, 0.0])
PATTERN = (9, 6)
SQ = 20.0
# Varsayılan undistortPoints 5 yinelemeyle güçlü bozulmada yanlı kalır; çizim için tam yakınsama
_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)


def _render_board(rvec, tvec, ss: int = 2) -> np.ndarray:
    """Her piksel ışını bozulmadan arındırılıp tahta düzlemiyle kesiştirilir (ss×ss alt örnekleme)."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64))
    Hn = np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec, np.float64).reshape(3)])
    Hinv = np.linalg.inv(Hn)
    off = (np.arange(ss) + 0.5) / ss - 0.5
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    acc = np.zeros((H, W), np.float64)
    cols, rows = PATTERN
    for dy in off:
        for dx in off:
            p = np.stack([(xs + dx).ravel(), (ys + dy).ravel()], 1).reshape(-1, 1, 2)
            n = _undistort_iter(p).reshape(-1, 2)
            uvw = Hinv @ np.vstack([n.T, np.ones(len(n))])
            u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
            # İç köşe (0,0) tahta koordinatı (0,0); kareler −SQ'dan başlar (dış çerçeve beyaz)
            i = np.floor(u / SQ + 1).astype(int)
            j = np.floor(v / SQ + 1).astype(int)
            inside = (i >= 0) & (i <= cols) & (j >= 0) & (j <= rows)
            val = np.where(inside & ((i + j) % 2 == 0), 0.0, 255.0)
            acc += val.reshape(H, W)
    img = (acc / (ss * ss)).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


def _undistort_iter(p):
    """Tam yakınsamalı undistort: OpenCV 4.x undistortPointsIter, 5.x undistortPoints(criteria=)."""
    if hasattr(cv2, "undistortPointsIter"):
        return cv2.undistortPointsIter(p, K_TRUE, D_TRUE, None, None, _CRIT)
    return cv2.undistortPoints(p, K_TRUE, D_TRUE, criteria=_CRIT)


def _views() -> list[np.ndarray]:
    rng = np.random.default_rng(3)
    out = []
    cx, cy = (PATTERN[0] - 1) * SQ / 2, (PATTERN[1] - 1) * SQ / 2
    for k in range(14):
        rv = rng.uniform(-0.35, 0.35, 3)
        rv[2] = rng.uniform(-0.3, 0.3)
        R, _ = cv2.Rodrigues(rv)
        z = rng.uniform(380, 480)
        shift = np.array([(k % 4 - 1.5) * 70, (k // 4 % 3 - 1) * 60, z])
        t = shift - R @ np.array([cx, cy, 0.0])
        out.append(_render_board(rv, t))
    return out


@pytest.fixture(scope="module")
def calib():
    c, failed = calibrate(_views(), PATTERN, SQ)
    return c, failed


def test_intrinsics_recovered_from_synthetic_board(calib):
    c, failed = calib
    assert len(failed) <= 2
    assert c.rms_px < 0.5, c.rms_px
    assert c.quality in ("IYI", "KABUL")
    K = c.K
    # 640×480, 14 görüntü: odak uzaklığı bozulma katsayılarıyla ilişkili; bu sentetik düzende ≈ %1 sapma görüldü
    assert abs(K[0, 0] - 600) / 600 < 0.02
    assert abs(K[1, 1] - 600) / 600 < 0.02
    assert abs(K[0, 2] - 322) < 5 and abs(K[1, 2] - 238) < 5
    # Asıl ölçüt: gerçek modelle bozulmuş düz çizgiler, tahmin edilen kalibrasyonla düzeltilince yine düz olmalı
    worst_raw = worst = 0.0
    for y_norm in (-0.3, -0.15, 0.15, 0.3):
        xn = np.linspace(-0.45, 0.45, 25)
        line = np.stack([xn, np.full_like(xn, y_norm), np.ones_like(xn)], 1)
        dist_px, _ = cv2.projectPoints(line, np.zeros(3), np.zeros(3), K_TRUE, D_TRUE)
        dist_px = dist_px.reshape(-1, 2)
        for pts, store in ((dist_px, "raw"), (undistort_points(dist_px, c), "est")):
            a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
            dev = float(np.max(np.abs(pts[:, 1] - (a * pts[:, 0] + b))) / math.hypot(a, 1))
            if store == "raw":
                worst_raw = max(worst_raw, dev)
            else:
                worst = max(worst, dev)
    assert worst_raw > 3.0          # bozulma gerçekten var
    print(f"doğrusallık sapması: ham {worst_raw:.2f} px, düzeltilmiş {worst:.3f} px")
    assert worst < 0.5, worst       # düzeltme sonrası doğrusallık sapması < 0,5 px


def test_intrinsics_roundtrip_and_errors(calib):
    from calibration.intrinsics import IntrinsicCalibration

    c, _ = calib
    c2 = IntrinsicCalibration.from_dict(c.as_dict())
    assert np.allclose(c2.K, c.K) and np.allclose(c2.D, c.D)
    with pytest.raises(CalibrationError):
        calibrate([np.full((H, W), 255, np.uint8)] * 3, PATTERN, SQ)
    with pytest.raises(CalibrationError):
        calibrate([], PATTERN, 0.0)


def _pin_px(cam: VirtualCamera, d: np.ndarray, bias_px: float = 0.0) -> np.ndarray:
    return np.array([cam.side_diameter_px(x) for x in d]) + bias_px


def test_pin_regression_recovers_scale_and_bias():
    cam = VirtualCamera(distance_mm=150.0)
    d = np.array([2.0, 5.0, 10.0, 15.0, 20.0, 30.0])
    rng = np.random.default_rng(0)
    px = _pin_px(cam, d, bias_px=1.5) + rng.normal(0, 0.15, d.size)
    reg = fit_pin_regression(d.tolist(), px.tolist(), u_ref_mm=0.001)
    assert abs(reg.a - cam.mm_per_px) / cam.mm_per_px < 0.01
    # Ara değer: 12 mm
    est, u, notes = reg.predict(cam.side_diameter_px(12.0) + 1.5, u_px=0.2)
    assert abs(est - 12.0) < 0.05 and u > 0 and not notes
    _, _, notes = reg.predict(cam.side_diameter_px(45.0))
    assert notes and "Ekstrapolasyon" in notes[0]


def test_pin_regression_rejects_bad_input():
    with pytest.raises(ScaleFitError):
        fit_pin_regression([5.0, 5.0, 10.0], [100.0, 101.0, 200.0])          # 2 farklı pim
    with pytest.raises(ScaleFitError):
        fit_pin_regression([5.0, 10.0], [100.0])
    with pytest.raises(ScaleFitError):
        fit_pin_regression([5.0, 10.0, 15.0], [300.0, 200.0, 100.0])         # negatif eğim


def test_budget_missing_components_not_zeroed():
    b = UncertaintyBudget().set("regression", 0.01).set("reference", 0.002).set("position", None)
    assert b.missing == ["position"]
    assert not b.as_dict()["complete"]
    assert math.isclose(b.u_c, math.hypot(0.01, 0.002))
    assert math.isclose(b.U, 2 * b.u_c)
    assert b.dominant() == "regression"
    with pytest.raises(ValueError):
        b.set("x", -1.0)
    # Perspektif: 30 mm kablo, 100 mm mesafe → VirtualCamera yan görünüş büyümesiyle aynı
    cam = VirtualCamera(distance_mm=100.0)
    grow = cam.side_diameter_px(30.0) * cam.mm_per_px - 30.0
    assert math.isclose(perspective_bound_mm(30.0, 100.0), grow, rel_tol=1e-9)
    assert math.isclose(rectangular(0.3), 0.3 / math.sqrt(3))


def _record(tmp_path=None) -> CalibrationRecord:
    cam = VirtualCamera(distance_mm=150.0)
    d = np.array([3.0, 8.0, 13.0, 20.0, 25.0])
    reg = fit_pin_regression(d.tolist(), _pin_px(cam, d, 1.0).tolist())
    camera = {"camera_id": 0, "width": 1280, "height": 720, "properties": {"focus": 30.0, "autofocus": 0.0}}
    return CalibrationRecord("KAL-SIDE-TEST", "SIDE", camera, reg, distance_mm=150.0)


def test_record_save_load_and_match(tmp_path):
    r = _record()
    p = r.save(tmp_path)
    r2 = CalibrationRecord.load(p)
    assert r2.regression.a == r.regression.a and r2.camera == r.camera
    ok, diffs = check_match(r2, dict(r.camera), "SIDE")
    assert ok is MeasurementStatus.OK and not diffs
    cam2 = dict(r.camera, properties={"focus": 35.0, "autofocus": 0.0})
    st, diffs = check_match(r2, cam2, "SIDE")
    assert st is MeasurementStatus.CALIBRATION_MISMATCH and any("focus" in x for x in diffs)
    st, _ = check_match(r2, dict(r.camera, width=640), "SIDE")
    assert st is MeasurementStatus.CALIBRATION_MISMATCH
    st, _ = check_match(r2, dict(r.camera), "ROUND")
    assert st is MeasurementStatus.CALIBRATION_MISMATCH
    with pytest.raises(ValueError):
        CalibrationRecord("x", "TOP", {}, r.regression)


def test_to_mm_with_regression_scale():
    r = _record()
    scale = r.to_scale()
    assert scale.is_validated and scale.offset_mm == r.regression.b
    cam = VirtualCamera(distance_mm=150.0)
    px = cam.side_diameter_px(10.0) + 1.0
    mv = to_mm(MeasuredValue(px, "px", MeasurementStatus.OK, "test", std_uncertainty=0.3), scale, ShapeKind.SIDE)
    assert mv.status is MeasurementStatus.OK
    assert abs(mv.value - 10.0) < 0.05
    assert mv.calibration_id == "KAL-SIDE-TEST" and mv.std_uncertainty > 0.3 * r.regression.a * 0.99
    # Aralık dışı → düşük güven
    far = to_mm(MeasuredValue(cam.side_diameter_px(40.0), "px", MeasurementStatus.OK, "test", std_uncertainty=0.3),
                scale, ShapeKind.SIDE)
    assert far.status is MeasurementStatus.LOW_CONFIDENCE
    # Eski hızlı ölçek davranışı değişmedi
    q = ScaleCalibration.from_reference(10.0, 200.0, ShapeKind.SIDE)
    mq = to_mm(MeasuredValue(100.0, "px", MeasurementStatus.OK, "t", std_uncertainty=1.0), q, ShapeKind.SIDE)
    assert mq.value == pytest.approx(5.0) and mq.std_uncertainty == pytest.approx(0.05)
    assert mq.status is MeasurementStatus.LOW_CONFIDENCE


def test_calibrate_cli_pins(tmp_path):
    from tools.calibrate import main

    cam = VirtualCamera(distance_mm=150.0)
    lines = ["ref_mm;olculen_px;u_ref_mm"] + [f"{d};{cam.side_diameter_px(d) + 1.0:.3f};0,001"
                                             for d in (2.0, 6.0, 12.0, 20.0, 30.0)]
    (tmp_path / "pim.csv").write_text("\n".join(lines), encoding="utf-8")
    rc = main(["pim", str(tmp_path / "pim.csv"), "--gorunus", "SIDE", "--genislik", "1280", "--yukseklik", "720",
               "--odak", "30", "--klasor", str(tmp_path / "kal")])
    assert rc == 0
    files = list((tmp_path / "kal").glob("KAL-SIDE-*.json"))
    assert len(files) == 1
    rec = CalibrationRecord.load(files[0])
    assert rec.camera["properties"] == {"focus": 30.0, "autofocus": 0.0}
    assert abs(rec.regression.a - cam.mm_per_px) / cam.mm_per_px < 0.01
    assert main(["pim", str(tmp_path / "pim.csv"), "--gorunus", "SIDE", "--genislik", "1",
                 "--yukseklik", "1", "--klasor", str(tmp_path / "kal2")]) == 0
    (tmp_path / "az.csv").write_text("5;100\n10;200\n", encoding="utf-8")
    assert main(["pim", str(tmp_path / "az.csv"), "--gorunus", "SIDE", "--genislik", "1", "--yukseklik", "1"]) == 1


def test_calibrate_cli_intrinsics(tmp_path):
    from tools.calibrate import main

    for i, im in enumerate(_views()):
        cv2.imwrite(str(tmp_path / f"t{i:02d}.png"), im)
    out = tmp_path / "ic.json"
    assert main(["ic", str(tmp_path), "--desen", "9x6", "--kare", "20", "--cikti", str(out)]) == 0
    d = __import__("json").loads(out.read_text(encoding="utf-8"))
    assert d["quality"] in ("IYI", "KABUL") and len(d["images"]) == d["n_views"]
