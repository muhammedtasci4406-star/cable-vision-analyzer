"""v0.29 sade arayüz: tam sayfa sekmeler, Ana Sayfa, adım göstergesi, Ayarlar, tek tıkla ölçüme başla."""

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
    factory = FakeCameraFactory({0: FakeDevice()})
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "cap", logs_dir=tmp_path / "logs"))
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    w = MainWindow(ctrl, cfg)
    qtbot.addWidget(w)
    w.show()
    yield w
    ctrl.shutdown(3000)


def test_header_steps_and_pages(win):
    assert win.pages.objectName() == "mainPages" and win.pages.count() == 8
    titles = [win.pages.tabText(i) for i in range(win.pages.count())]
    assert titles[0] == "🏠 Ana Sayfa" and "📚 Katalog" in titles and "⚙ Ayarlar" in titles
    # tek ekranda her şey yok: katalog ve geçmiş ölçüm sayfasında değil
    assert not win.page_widgets["measure"].isAncestorOf(win.catalog_panel)
    assert win.page_widgets["catalog"] is win.catalog_panel
    assert win.page_widgets["history"].isAncestorOf(win.history_panel)
    assert win.line_sizing_window.parent() is not None and win.open_line_sizing() is win.line_sizing_window
    assert win.current_page() == "line_sizing"
    assert not any(win.step_indicator.is_done(i) for i in range(4))
    assert "Kamerayı" in win.step_indicator.hint.text()


def test_dashboard_tiles_and_refresh(win):
    win.show_page("home")
    d = win.dashboard
    assert len(d.tiles) == 8
    assert d.card_camera.value.text() == "Kapalı" and d.card_scale.value.text() == "Yok"
    assert "kayıt" in d.card_catalog.value.text()
    d.tiles[3].click()
    assert win.current_page() == "catalog"
    d.tiles[7].click()
    assert win.current_page() == "settings"


def test_start_measuring_opens_camera_and_live(qtbot, win):
    win.show_page("home")
    win.dashboard.tiles[0].click()                 # "Kablo çapını ölç": tara → aç → canlı analiz
    assert win.current_page() == "measure" and win.tabs.currentIndex() == 1
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=5000)
    qtbot.waitUntil(lambda: win.live_check.isChecked(), timeout=3000)
    assert win.step_indicator.is_done(0) and not win.step_indicator.is_done(1)
    assert "ölçek" in win.step_indicator.hint.text()
    qtbot.waitUntil(lambda: win.last_result is not None, timeout=5000)
    win.ref_spin.setValue(10.3)
    win.scale_button.click()
    assert win.step_indicator.is_done(1)
    qtbot.waitUntil(lambda: win.step_indicator.is_done(2), timeout=5000)
    win.show_page("home")
    assert "TAHMİNİ" in win.dashboard.card_scale.value.text() and "mm" in win.dashboard.card_last.value.text()


def test_settings_page_mode_and_language(win):
    win.show_page("settings")
    sp = win.settings_page
    assert "Gelişmiş" in sp.mode_button.text()
    sp.mode_button.click()
    assert win.ui_mode == "gelismis" and "Basit" in sp.mode_button.text()
    win.set_language("en")
    assert win.pages.tabText(0) == "🏠 Home" and win.catalog_panel.add_button.text() == "＋ Add"
    win.set_language("tr")
    assert win.pages.tabText(0) == "🏠 Ana Sayfa"


def test_user_shown_in_header(win):
    win.set_user("ayse", "admin", save=False)
    assert "ayse" in win.header_user.text()
