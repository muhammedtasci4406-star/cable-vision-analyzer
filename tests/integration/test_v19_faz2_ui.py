"""CVA 1.0 Faz 2 arayüz: ChArUco hedefi, düzlem kalibrasyonu, geçerlilik kapısı, manuel iki nokta, profil kalibrasyonu.

Tahta görüntüleri SENTETİKTİR (``simulation.board_views``); kamera sahtedir. Gerçek baskı + gerçek kamera
doğrulaması ayrıca yapılmalıdır.
"""

from __future__ import annotations

from dataclasses import replace
import cv2
import numpy as np
import pytest

from calibration.charuco import BoardSpec, board_image
from calibration.record import CalibrationRecord, camera_dict
from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from core.status import MeasurementStatus
from interface.main_window import MainWindow, UiState
from simulation.board_views import project, render_plane_view

CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5, disconnect_timeout_s=2.0)
SPEC = BoardSpec(9, 6, 20.0, 15.0)                  # pencerenin varsayılan sütun/satırıyla aynı
PPM, MARGIN = 8.0, 10.0
K = np.array([[1100.0, 0, 960], [0, 1100.0, 540], [0, 0, 1]])
RV, TV = np.zeros(3), np.array([-90.0, -60.0, 250.0])


@pytest.fixture(scope="module")
def board_view():
    tex = board_image(SPEC, px_per_mm=PPM, margin_mm=MARGIN)
    return render_plane_view(tex, PPM, MARGIN, K, np.zeros(5), RV, TV, (1920, 1080), supersample=2)


@pytest.fixture
def window(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice()})
    cfg = replace(DEFAULT_CONFIG, camera=CFG,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "c", logs_dir=tmp_path / "l"))
    ctrl = CameraController(CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    yield win
    ctrl.shutdown(3000)


def _open(qtbot, win):
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.open_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN and win._props is not None, timeout=3000)
    qtbot.waitUntil(lambda: win.live_view.frames_shown >= 2, timeout=3000)


def _set_charuco(d):
    d.target.setCurrentIndex(d.target.findData("CHARUCO"))
    d.cols.setValue(SPEC.squares_x)
    d.rows.setValue(SPEC.squares_y)
    d.square.setValue(SPEC.square_mm)
    d.marker.setValue(SPEC.marker_mm)
    d.dictionary.setCurrentIndex(d.dictionary.findData(SPEC.dictionary))


def test_charuco_toggle_and_pdf(qtbot, window, tmp_path):
    d = window.open_calibration()
    assert not d.marker.isEnabled() and not d.pdf_btn.isEnabled()
    _set_charuco(d)
    assert d.marker.isEnabled() and d.pdf_btn.isEnabled() and d.board_spec() == SPEC
    out = d.export_board_pdf(tmp_path / "tahta.pdf")
    assert out is not None and out.exists() and out.read_bytes()[:4] == b"%PDF"
    d.marker.setValue(25.0)                         # işaret kareden büyük → geçersiz, PDF yok
    assert d.export_board_pdf(tmp_path / "x.pdf") is None and "geçersiz" in d.ic_out.toPlainText()


def test_plane_from_file_save_and_activate(qtbot, window, tmp_path, board_view):
    win = window
    d = win.open_calibration()
    _set_charuco(d)
    img = tmp_path / "tahta.png"
    cv2.imwrite(str(img), board_view)
    pc = d.compute_plane_from_file(img)
    assert pc is not None and pc.quality != "RED" and d.plane_save_btn.isEnabled()
    assert d.save_plane_only() is None and "Kamera bilgisi yok" in d.plane_out.toPlainText()
    _open(qtbot, win)
    rec = d.save_plane_only()
    assert rec is not None, d.plane_out.toPlainText()
    assert rec.method == "PLANE_HOMOGRAPHY" and rec.regression is None
    assert win.calibration_record is rec and win.scale.method == "PLANE_HOMOGRAPHY"
    # pim regresyonu yok → UYARI (mm verilir ama uyarılı)
    assert win.calibration_validity.level == "UYARI" and win.calibration_validity.mm_allowed
    # düzlem 30 mm'yi ölçer (sentetik)
    a, b = project([[40, 50], [40, 80]], K, np.zeros(5), RV, TV)
    v, _u, _n = win.scale.convert_at(float(np.hypot(*(b - a))), 0.05, tuple(a), tuple(b - a))
    assert v == pytest.approx(30.0, abs=0.05)


def test_invalid_calibration_is_refused(qtbot, window, board_view):
    win = window
    _open(qtbot, win)
    d = win.open_calibration()
    _set_charuco(d)
    assert d.compute_plane(board_view, "test", undistorted=False) is not None
    cam = camera_dict(win._props)
    rec = CalibrationRecord("KAL-SIDE-T", "SIDE", cam, None, None, None, plane=d._plane)
    # Geçersiz düzlem (RED kalite) → mm yok
    bad = replace(d._plane, rms_mm=5.0, max_mm=9.0)
    assert bad.quality == "RED"
    rec_bad = replace(rec, calibration_id="KAL-SIDE-RED", plane=bad)
    assert not win.activate_calibration(rec_bad)
    assert win.calibration_record is None and win.scale is None and "geçersiz" in win.banner.text()


def test_manual_measure_two_points(qtbot, window, board_view):
    win = window
    _open(qtbot, win)
    d = win.open_calibration()
    _set_charuco(d)
    assert d.compute_plane(board_view, "test", undistorted=False) is not None, d.plane_out.toPlainText()
    with qtbot.waitSignal(d.record_activated, timeout=2000):
        d.save_plane_only()
    m = win.open_manual_measure()
    m.snap.setChecked(False)
    m.set_frame(board_view)
    a, b = project([[20, 20], [140, 20]], K, np.zeros(5), RV, TV)   # 120 mm, X yönünde
    with qtbot.waitSignal(m.measured, timeout=2000) as blk:
        m.on_click(*a)
        m.on_click(*b)
    r = blk.args[0]
    assert r.distance_mm.value == pytest.approx(120.0, abs=0.15)
    assert r.distance_mm.expanded_uncertainty is not None and "mm" in m.readout.text()
    p = m.save_result()
    assert p is not None and p.name == "manuel_olcumler.csv" and "120" in p.read_text("utf-8-sig")
    # kalibrasyon kaldırılınca mm yok
    win.on_clear_scale()
    m.clear_points()
    with qtbot.waitSignal(m.measured, timeout=2000) as blk:
        m.on_click(*a)
        m.on_click(*b)
    assert blk.args[0].distance_mm.value is None
    assert blk.args[0].distance_mm.status == MeasurementStatus.NOT_CALIBRATED


def test_profile_brings_its_calibration(qtbot, window, board_view):
    win = window
    _open(qtbot, win)
    d = win.open_calibration()
    _set_charuco(d)
    assert d.compute_plane(board_view, "test", undistorted=False) is not None, d.plane_out.toPlainText()
    with qtbot.waitSignal(d.record_activated, timeout=2000):
        rec = d.save_plane_only()
    prof = win.save_camera_profile("Tezgâh K")
    assert prof is not None and prof.calibration_id == rec.calibration_id
    win.on_clear_scale()
    win.close_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.IDLE, timeout=3000)
    assert win.apply_camera_profile("Tezgâh K")
    qtbot.waitUntil(lambda: win.calibration_record is not None, timeout=4000)
    assert win.calibration_record.calibration_id == rec.calibration_id and win._pending_calibration_id is None
