"""v0.16 basit / gelişmiş arayüz modu (ekransız Qt)."""

from dataclasses import replace

import pytest

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import UI_MODE_ADVANCED, UI_MODE_SIMPLE, MainWindow, UiState
from interface.theme import load_ui_value

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)


def _make(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="ring")})
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG, paths=paths)
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    return win, ctrl


@pytest.fixture
def simple(qtbot, tmp_path):
    win, ctrl = _make(qtbot, tmp_path)
    yield win
    ctrl.shutdown(3000)


def test_default_is_simple_and_hides_advanced_parts(simple):
    win = simple
    assert win.ui_mode == UI_MODE_SIMPLE and not win.act_advanced.isChecked()
    assert win.project_panel.isHidden()
    assert not win.tabs.isTabVisible(0) and win.tabs.isTabVisible(1) and not win.tabs.isTabVisible(2)
    pages = win.pages
    assert pages.isTabVisible(pages.indexOf(win.page_widgets["analysis"]))   # Analiz basit modda da var
    assert pages.isTabVisible(pages.indexOf(win.page_widgets["catalog"]))    # v0.29: katalog her modda
    assert pages.isTabVisible(pages.indexOf(win.page_widgets["production"]))   # GEÇ/KAL operatörde de var
    assert not win.menu_ai.menuAction().isVisible() and not win.menu_sim.menuAction().isVisible()
    assert not win.quality_box.isVisible() and not win.conformity_panel.isVisible()
    assert win.scale_box.isVisible() and win.cat_box.isVisible() and win.live_box.isVisible()
    assert win.act_open.isVisible() and win.act_live.isVisible() and win.act_record.isVisible()
    assert win.act_pdf.isVisible() and not win.act_batch.isVisible()
    visible_bottom = [win.bottom_tabs.tabText(i) for i in range(win.bottom_tabs.count())
                      if win.bottom_tabs.isTabVisible(i)]
    assert visible_bottom == ["Ölçüm Geçmişi", "Geçmiş Grafiği"]


def test_switch_to_advanced_restores_everything_and_persists(qtbot, tmp_path):
    win, ctrl = _make(qtbot, tmp_path)
    try:
        win.act_advanced.trigger()
        assert win.ui_mode == UI_MODE_ADVANCED
        assert not win.project_panel.isHidden() and win.quality_box.isVisible() and win.conformity_panel.isVisible()
        assert all(win.tabs.isTabVisible(i) for i in range(win.tabs.count()))
        assert all(win.bottom_tabs.isTabVisible(i) for i in range(win.bottom_tabs.count()))
        assert win.menu_ai.menuAction().isVisible() and win.act_batch.isVisible()
        assert load_ui_value(win.ui_settings_path, "ui_mode", None) == UI_MODE_ADVANCED
    finally:
        ctrl.shutdown(3000)
        win.close()
    win2, ctrl2 = _make(qtbot, tmp_path)                 # aynı ayar dosyası → gelişmiş açılır
    try:
        assert win2.ui_mode == UI_MODE_ADVANCED
    finally:
        ctrl2.shutdown(3000)


def test_simple_mode_records_without_choosing_a_sample(qtbot, simple):
    win = simple
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.on_open()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    win.act_live.trigger()
    qtbot.waitUntil(lambda: win.last_result is not None, timeout=5000)
    assert win.project_panel.active_sample is None
    assert win.record_button.isEnabled()
    win.on_record_measurement()
    qtbot.waitUntil(lambda: win.last_measurement_id is not None, timeout=5000)
    sample = win.workspace.sample(win.project_panel.active_sample)
    assert sample["code"].startswith("Hızlı ölçüm ")
    win.on_record_measurement()                           # aynı gün → aynı numune
    qtbot.wait(300)
    codes = [s["code"] for s in win.workspace.samples()]
    assert codes.count(sample["code"]) == 1
