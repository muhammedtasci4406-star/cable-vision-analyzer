"""v0.30 arayüz: tahmin kutusunda rakor/bükülme özeti, hat hesabına gönder, Tesisat sekmesi, V-blok ölçeği."""

from dataclasses import replace

import pytest

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import MainWindow, UiState

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=3, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)


@pytest.fixture
def win(qtbot, tmp_path):
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "cap", logs_dir=tmp_path / "logs"))
    ctrl = CameraController(CAM_CFG, FakeCameraFactory({0: FakeDevice()}), grab_interval_ms=10)
    ctrl.start()
    w = MainWindow(ctrl, cfg)
    qtbot.addWidget(w)
    w.show()
    yield w
    ctrl.shutdown(3000)


def test_estimate_install_summary_and_send_to_line_sizing(qtbot, win):
    assert not win.send_line_button.isEnabled()
    assert win.send_to_line_sizing() is None
    win.dashboard.tiles[0].click()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN and win.live_check.isChecked(), timeout=5000)
    qtbot.waitUntil(lambda: win.last_result is not None and win.last_result.diameter_px.value is not None, timeout=5000)
    win.ref_spin.setValue(10.3)
    win.scale_button.click()
    qtbot.waitUntil(lambda: win.last_estimate is not None and win.last_estimate.best is not None, timeout=5000)
    assert "Rakor: M" in win.install_label.text() and win.send_line_button.isEnabled()
    mc = win.send_to_line_sizing()
    ls = win.line_sizing_window
    assert win.current_page() == "line_sizing" and ls.measured_box.isVisibleTo(ls)
    assert "IEC 60228" in ls.measured_label.text()
    assert ls.installation_panel.d_spin.value() == pytest.approx(mc.outer_d_mm, abs=0.01)
    ls.r20_edit.setText("7,2")
    res = ls.check_r20()
    assert res is not None and "IEC 60228" in ls.r20_label.text()


def test_tesisat_tab_recomputes(win):
    p = win.line_sizing_window.installation_panel
    p.d_spin.setValue(10.5)
    p.family_edit.setText("NYY")
    p.cores_spin.setValue(4)
    assert "M20" in p.gland_label.text() and "126" in p.bend_label.text()
    p.cables_edit.setText("10,5; 10,5; 10,5")
    p.conduit_spin.setValue(25)
    assert "UYGUN DEĞİL" in p.fill_label.text() and "Gereken en küçük boru" in p.fill_label.text()


def test_vblock_settings_go_into_scale_extras(qtbot, win):
    from calibration.scale_model import ScaleCalibration, ShapeKind
    win.set_ui_mode("gelismis", save=False)
    assert win.vblock_box.isVisibleTo(win)
    win.scale = ScaleCalibration.from_reference(10.0, 100.0, ShapeKind.SIDE)
    assert win.effective_scale() is win.scale
    win.vb_z0.setValue(300)
    win.vblock_box.setChecked(True)
    eff = win.effective_scale()
    assert eff.extras["vblock"]["camera_distance_mm"] == 300 and eff.extras["vblock"]["ref_diameter_mm"] == 10.0
    win.vblock_box.setChecked(False)
    assert "vblock" not in (win.effective_scale().extras or {})
