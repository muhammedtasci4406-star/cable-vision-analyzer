"""v0.28: canlı çap ölçümünde tahmini kablo ana pencerede ve görüntü üstünde görünür."""

import json
from dataclasses import replace

import pytest

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import MainWindow, UiState

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=3, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)


@pytest.fixture
def window(qtbot, tmp_path):
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "cap", logs_dir=tmp_path / "logs"))
    ctrl = CameraController(CAM_CFG, FakeCameraFactory({0: FakeDevice()}), grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    yield win
    ctrl.shutdown(3000)


def test_live_estimate_box_overlay_filter_and_capture(qtbot, window):
    win = window
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.resolution_combo.setCurrentIndex(1)
    win.open_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    win.live_check.setChecked(True)
    qtbot.waitUntil(lambda: win.last_result is not None and win.last_result.diameter_px.value is not None,
                    timeout=4000)
    # ölçek yokken: tahmin yapılmaz, nedeni yazılır
    qtbot.waitUntil(lambda: "ölçek" in win.est_title.text(), timeout=3000)
    assert win.est_box.isVisible()
    win.set_ui_mode("simple", save=False)
    assert win.est_box.isVisible()                     # basit modda da görünür

    win.ref_spin.setValue(10.5)                        # sahte bant 10,5 mm kabul edilsin (hızlı ölçek)
    win.scale_button.click()
    qtbot.waitUntil(lambda: win.last_estimate is not None and win.last_estimate.best is not None, timeout=4000)
    qtbot.waitUntil(lambda: win.estimate_tracker.stable, timeout=4000)
    est = win.last_estimate
    assert win.est_title.text().startswith("Tahmini kablo: " + est.best.title)
    assert "ölçek doğrulanmamış" in win.est_title.text()
    assert win.live_view.estimate_text and win.live_view.estimate_text.startswith("Tahmini kablo: ")
    assert "Tahmini kablo: " in win.readout_label.text()
    assert "kanıtlamaz" in win.est_detail.text()

    # aile süzgeci: yalnızca NYM
    i = win.family_filter_combo.findData("NYM")
    assert i > 0
    win.family_filter_combo.setCurrentIndex(i)
    qtbot.waitUntil(lambda: win.last_estimate.family_filter == ("NYM",), timeout=3000)
    assert all(r.family == "NYM" for r in win.last_estimate.rows)

    # yakalanan kareye tahmin yazılır
    win.capture_button.click()
    qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
    path = win.on_save()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    ce = meta["catalog_check"]["cable_estimate"]
    assert ce["family_filter"] == ["NYM"] and ce["status"] in ("AYIRT_EDICI", "BELIRSIZ", "KATALOGDA_YOK")

    win.live_check.setChecked(False)
    assert win.live_view.estimate_text is None and win.est_title.text() == "Tahmini kablo: —"


def test_overlay_draws_estimate_line(qapp):
    from image_processing.live_diameter import Roi, analyze_frame
    from interface.camera_widget import ImageView
    from tools.make_synthetic import end_view

    img = end_view(diameter_px=120)
    v = ImageView("x")
    v.roi_fraction = 0.9
    v.overlay = analyze_frame(img, Roi.centered(640, 480, 0.9))
    v.show_frame(img)
    a = v._pixmap.toImage()
    v.estimate_text = "Tahmini kablo: NYM 3x2,5 RE"
    v.show_frame(img)
    b = v._pixmap.toImage()
    assert a != b
