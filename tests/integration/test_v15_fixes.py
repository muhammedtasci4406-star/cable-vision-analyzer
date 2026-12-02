"""Aşama 8 düzeltmeleri: dik fikstür onayı, kesit analizinde regresyon sabiti b, anomali sonucunun kaydı.

Değerler sentetik/test verisidir; gerçek doğruluk iddiası yoktur.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from calibration.scale import fit_pin_regression
from core.status import MeasurementStatus
from cross_section.analysis import analyze_cross_section
from cross_section.synthetic import render_cross_section
from diameter.shape import PERPENDICULAR_CONFIRMED_NOTE, confirm_face_perpendicular, round_shape
from image_processing.live_diameter import ScaleCalibration, ShapeKind


def _reg_scale(kind=ShapeKind.ROUND, a=0.045, b=0.25):
    px = np.array([60.0, 150.0, 250.0, 400.0])
    reg = fit_pin_regression((a * px + b).tolist(), px.tolist(), 0.001)
    return ScaleCalibration(mm_per_px=reg.a, calibration_id="KAL-T", kind=kind, method="PIN_REGRESSION",
                            offset_mm=reg.b, regression=reg.as_dict())


def _ellipse(ax=200, bx=180):
    return cv2.ellipse2Poly((400, 300), (ax, bx), 0, 0, 360, 2).astype(np.float64)


def test_confirm_perpendicular_upgrades_only_that_reason():
    sc = _reg_scale()
    s = round_shape(_ellipse(), sc, u_px=0.5)
    assert s.status is MeasurementStatus.LOW_CONFIDENCE and s.longitudinal["low_confidence_reasons"] == ["PERPENDICULAR"]
    c = confirm_face_perpendicular(s)
    assert c.status is MeasurementStatus.OK and c.ovality_pct.status is MeasurementStatus.OK
    assert c.d_max.status is MeasurementStatus.OK and PERPENDICULAR_CONFIRMED_NOTE in c.notes
    assert not any("dikliği doğrulanmadı" in n for n in c.notes)
    assert c.ovality_pct.value == s.ovality_pct.value
    # elips olmayan kesit (kare): Feret nedeni kalır
    sq = np.array([[x, 0] for x in range(0, 300, 10)] + [[300, y] for y in range(0, 300, 10)]
                  + [[x, 300] for x in range(300, 0, -10)] + [[0, y] for y in range(300, 0, -10)], float)
    s2 = round_shape(sq, sc, u_px=0.5)
    c2 = confirm_face_perpendicular(s2)
    assert "FERET" in s2.longitudinal["low_confidence_reasons"] and c2.status is MeasurementStatus.LOW_CONFIDENCE
    # yan görünüş / None değişmez
    assert confirm_face_perpendicular(None) is None
    # zaten doğrulanmış giriş
    s3 = round_shape(_ellipse(), sc, face_perpendicular=True, u_px=0.5)
    assert s3.status is MeasurementStatus.OK and confirm_face_perpendicular(s3) is s3


def test_ovality_percent_uses_mm_when_regression_has_offset():
    sc = _reg_scale(b=0.5)
    s = round_shape(_ellipse(), sc, u_px=0.5)
    exp = 100 * s.ovality_abs.value / s.d_mean.value
    assert abs(s.ovality_pct.value - exp) < 1e-9
    px_ratio = 100 * 40 / 380
    assert abs(s.ovality_pct.value - px_ratio) > 0.05          # b ≠ 0 → piksel oranından farklı
    s0 = round_shape(_ellipse(), None, u_px=0.5)
    assert abs(s0.ovality_pct.value - px_ratio) < 0.2 and "piksel" in s0.ovality_pct.notes[0]


def test_panel_perpendicular_checkbox(qtbot):
    from interface.conformity_panel import ConformityPanel

    p = ConformityPanel()
    qtbot.addWidget(p)
    shape = round_shape(_ellipse(), _reg_scale(), u_px=0.5)
    p.update_result(SimpleNamespace(kind=ShapeKind.ROUND, diameter_mm=None, diameter_px=None, shape=shape))
    assert p.current_shape().status is MeasurementStatus.LOW_CONFIDENCE
    assert p.as_dict()["face_perpendicular_confirmed"] is False
    p.perp_check.setChecked(True)
    assert p.current_shape().status is MeasurementStatus.OK
    assert "operatör" in p.shape_label.text() and p.as_dict()["face_perpendicular_confirmed"] is True


def test_cross_section_applies_regression_offset():
    img, tr = render_cross_section(seed=1, n_cores=3)
    sc = _reg_scale(b=0.3)
    old = analyze_cross_section(img, mm_per_px=sc.mm_per_px, scale_id=sc.calibration_id)
    new = analyze_cross_section(img, scale=sc)
    px = new.outer_diameter_px
    assert abs(old.outer_diameter.value - sc.mm_per_px * px) < 1e-9                 # eski davranış korunur
    assert abs(new.outer_diameter.value - (sc.mm_per_px * px + sc.offset_mm)) < 1e-6
    assert new.outer_diameter.calibration_id == "KAL-T" and "Pim regresyonu" in new.outer_diameter.notes[0]
    c_old, c_new = old.cores[0], new.cores[0]
    assert abs((c_new.core_diameter.value - c_old.core_diameter.value) - sc.offset_mm) < 1e-6
    # hızlı ölçek: sonuç eskisiyle aynı, not TAHMİNİ
    q = ScaleCalibration.from_reference(10.0, px, ShapeKind.ROUND)
    rq = analyze_cross_section(img, scale=q)
    assert abs(rq.outer_diameter.value - 10.0) < 1e-6 and "TAHMİNİ" in rq.outer_diameter.notes[0]


def test_compute_section_accepts_old_and_new_scale_tuples():
    from interface.analysis_panel import compute_section

    img, _ = render_cross_section(seed=2, n_cores=2)
    sc = _reg_scale(b=0.3)
    r2, _ = compute_section(img, (sc.mm_per_px, sc.calibration_id), None, None)
    r3, _ = compute_section(img, (sc.mm_per_px, sc.calibration_id, sc), None, None)
    assert abs((r3.outer_diameter.value - r2.outer_diameter.value) - 0.3) < 1e-6


@pytest.fixture
def bench(qtbot, tmp_path):
    from camera.camera_worker import CameraController
    from camera.fake_capture import FakeCameraFactory, FakeDevice
    from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
    from interface.main_window import MainWindow

    cam = CameraConfig(backends=("FAKE",), max_probe_index=2)
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    ctrl = CameraController(cam, FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="ring")}),
                            grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, replace(DEFAULT_CONFIG, camera=cam, paths=paths))
    qtbot.addWidget(win)
    win.show()
    yield win, tmp_path
    ctrl.shutdown(3000)


def test_anomaly_result_is_recorded_with_its_frame(qtbot, bench):
    from interface.main_window import UiState

    win, tmp = bench
    win.project_panel.add_sample("AN-1")
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.on_open()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    win.act_live.trigger()
    qtbot.waitUntil(lambda: win.last_result is not None, timeout=5000)
    win.on_capture()
    qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
    frame = win.captured_frame
    ws = win.open_workshop()
    normal = tmp / "normal"
    normal.mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        cv2.imwrite(str(normal / f"n{i}.png"), np.clip(frame.astype(np.int16) + rng.integers(-6, 7, frame.shape),
                                                        0, 255).astype(np.uint8))
    ws.normal_dir.setText(str(normal))
    with qtbot.waitSignal(ws._runner.finished, timeout=60000):
        ws.build_anomaly()
    with qtbot.waitSignal(ws.overlay_ready, timeout=60000):
        assert ws.run_anomaly()
    assert ws.anomaly_record_for(frame) is not None and ws.anomaly_record_for(frame.copy()) is None
    win.on_record_measurement()                       # anomali yapılan kare yeniden yakalanmadan kaydedilir
    assert win.captured_frame is frame and win.last_measurement_id is not None
    data = json.loads(win.workspace.measurements()[-1]["data"])
    an = data["result"]["anomaly"]
    assert an["method"].startswith("PatchCore") and an["threshold"] is not None and an["model"].startswith("anomali_")
    assert Path(an["overlay_path"]).is_file() and an["overlay_path"].endswith("_anomali.png")
