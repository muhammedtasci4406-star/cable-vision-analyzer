"""CVA 1.0 Faz 1: otomatik yeniden bağlanma, ayar geri yükleme, kamera profilleri, dondurma, analiz hızı.

Tümü sahte kamerayla (donanım gerekmez). Gerçek USB kamerada yeniden bağlanma ayrıca elle doğrulanmalıdır.
"""

from dataclasses import replace

import pytest

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from camera.profiles import CameraProfile, ProfileError, ProfileStore, properties_from_readings
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import MainWindow, UiState

CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5,
                   disconnect_timeout_s=1.0, preview_max_fps=100.0,
                   reconnect_delays_s=(0.2,), reconnect_max_attempts=3)


@pytest.fixture
def ctrl_factory(qtbot):
    factory = FakeCameraFactory({0: FakeDevice()})
    ctrl = CameraController(CFG, factory, grab_interval_ms=5)
    ctrl.start()
    yield ctrl, factory
    assert ctrl.shutdown(3000)


def _open(qtbot, ctrl):
    with qtbot.waitSignal(ctrl.opened, timeout=3000):
        ctrl.open_camera(0, "FAKE", 0, 0)


def test_auto_reconnect_after_replug(qtbot, ctrl_factory):
    ctrl, factory = ctrl_factory
    _open(qtbot, ctrl)
    with qtbot.waitSignal(ctrl.disconnected, timeout=4000):
        factory.unplug(0)
    with qtbot.waitSignal(ctrl.reconnecting, timeout=2000):
        pass
    factory.replug(0)
    with qtbot.waitSignal(ctrl.reconnected, timeout=4000):
        pass
    with qtbot.waitSignal(ctrl.frame_ready, timeout=3000):
        pass


def test_reconnect_gives_up_after_max_attempts(qtbot, ctrl_factory):
    ctrl, factory = ctrl_factory
    _open(qtbot, ctrl)
    attempts = []
    ctrl.reconnecting.connect(lambda a, m, d: attempts.append(a))
    with qtbot.waitSignal(ctrl.reconnect_failed, timeout=8000) as b:
        factory.unplug(0)
    assert attempts == [1, 2, 3]
    assert "3 denemede" in b.args[0]


def test_user_close_stops_reconnect(qtbot, ctrl_factory):
    ctrl, factory = ctrl_factory
    _open(qtbot, ctrl)
    with qtbot.waitSignal(ctrl.reconnecting, timeout=4000):
        factory.unplug(0)
    ctrl.close_camera()
    factory.replug(0)
    with qtbot.assertNotEmitted(ctrl.reconnected, wait=800):
        pass


def test_no_reconnect_when_disabled(qtbot):
    factory = FakeCameraFactory({0: FakeDevice()})
    ctrl = CameraController(replace(CFG, auto_reconnect=False), factory, grab_interval_ms=5)
    ctrl.start()
    try:
        _open(qtbot, ctrl)
        with qtbot.waitSignal(ctrl.disconnected, timeout=4000):
            factory.unplug(0)
        with qtbot.assertNotEmitted(ctrl.reconnecting, wait=500):
            pass
    finally:
        assert ctrl.shutdown(3000)


def test_reconnect_restores_applied_settings(qtbot, ctrl_factory):
    ctrl, factory = ctrl_factory
    _open(qtbot, ctrl)
    with qtbot.waitSignal(ctrl.property_set, timeout=3000) as b:
        ctrl.set_property("brightness", 150.0)
    assert b.args[0].applied
    factory.devices[0].properties[__import__("cv2").CAP_PROP_BRIGHTNESS] = 128.0   # sürücü sıfırlandı
    with qtbot.waitSignal(ctrl.disconnected, timeout=4000):
        factory.unplug(0)
    factory.replug(0)
    with qtbot.waitSignal(ctrl.opened, timeout=4000) as ob:
        pass
    assert ob.args[1].get("brightness").value == pytest.approx(150.0)


def test_analysis_rate_is_reported_separately(qtbot, ctrl_factory):
    ctrl, _ = ctrl_factory
    _open(qtbot, ctrl)
    ctrl.set_live_analysis(True)
    with qtbot.waitSignal(ctrl.analysis_rate, timeout=6000) as b:
        pass
    rate, ms = b.args
    assert rate > 0 and ms > 0
    with qtbot.waitSignal(ctrl.analysis_rate, timeout=3000) as b2:
        ctrl.set_live_analysis(False)
    assert b2.args[0] == 0.0


# ---------------------------------------------------------------- profiller (Qt'siz)

def test_profile_store_roundtrip_and_validation(tmp_path):
    store = ProfileStore(tmp_path / "p" / "kamera_profilleri.json")
    assert store.names() == []
    p = CameraProfile("Kesit tezgâhı", 0, "DSHOW", 1920, 1080, {"exposure": -6.0, "brightness": 120.0}, "arka ışık")
    store.save(p)
    store.save(CameraProfile("Yan görünüş", 1, "MSMF", -1, -1, {}))
    assert store.names() == ["Kesit tezgâhı", "Yan görünüş"]
    got = store.get("Kesit tezgâhı")
    assert got.properties == {"exposure": -6.0, "brightness": 120.0} and got.width == 1920
    assert store.delete("Yan görünüş") and not store.delete("yok")
    with pytest.raises(ProfileError):
        CameraProfile("x", 0, "DSHOW", 1, 1, {"width": 5.0})      # salt okunur özellik
    with pytest.raises(ProfileError):
        CameraProfile(" ", 0, "DSHOW", 1, 1, {})
    (tmp_path / "bozuk.json").write_text("{", encoding="utf-8")
    with pytest.raises(ProfileError):
        ProfileStore(tmp_path / "bozuk.json").load()


# ---------------------------------------------------------------- ana pencere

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
    yield win, factory
    ctrl.shutdown(3000)


def _scan_open(qtbot, win):
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.open_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    qtbot.waitUntil(lambda: win.live_view.frames_shown >= 2, timeout=3000)


def test_window_property_setting_reports_result(qtbot, window):
    win, _ = window
    _scan_open(qtbot, win)
    box = win.camera_settings
    box.prop_combo.setCurrentIndex(box.prop_combo.findData("brightness"))
    box.value_spin.setValue(140)
    box.apply_button.click()
    qtbot.waitUntil(lambda: "✔" in box.result_label.text(), timeout=3000)
    box.prop_combo.setCurrentIndex(box.prop_combo.findData("contrast"))   # sahte kamerada ayarlanamaz
    box.value_spin.setValue(50)
    box.apply_button.click()
    qtbot.waitUntil(lambda: "✖" in box.result_label.text(), timeout=3000)


def test_window_profile_save_and_apply(qtbot, window):
    win, _ = window
    _scan_open(qtbot, win)
    with qtbot.waitSignal(win.controller.property_set, timeout=3000):
        win.controller.set_property("brightness", 111.0)
    win.controller.request_properties(False)
    qtbot.waitUntil(lambda: win._props is not None and win._props.get("brightness").value == 111.0, timeout=3000)
    prof = win.save_camera_profile("Tezgâh 1")
    assert prof is not None and prof.properties["brightness"] == 111.0
    assert win.camera_settings.profile_combo.findText("Tezgâh 1") >= 0
    with qtbot.waitSignal(win.controller.property_set, timeout=3000):
        win.controller.set_property("brightness", 90.0)
    win.close_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.IDLE, timeout=3000)
    assert win.apply_camera_profile("Tezgâh 1")
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    qtbot.waitUntil(lambda: win._props is not None and win._props.get("brightness").value == 111.0, timeout=3000)
    assert not win.apply_camera_profile("olmayan")


def test_window_freeze_keeps_frame_and_captures(qtbot, window):
    win, _ = window
    _scan_open(qtbot, win)
    win.freeze_button.click()
    qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
    shown = win.live_view.frames_shown
    qtbot.wait(300)
    assert win.live_view.frames_shown == shown          # canlı kare çizilmiyor
    assert win._last_frame is win.captured_frame
    win.freeze_button.click()
    qtbot.waitUntil(lambda: win.live_view.frames_shown > shown, timeout=3000)


def test_window_reconnect_banner_and_recovery(qtbot, window):
    win, factory = window
    _scan_open(qtbot, win)
    factory.unplug(0)
    qtbot.waitUntil(lambda: "yeniden bağlanılacak" in win.banner.text(), timeout=4000)
    assert win.close_button.isEnabled()
    factory.replug(0)
    qtbot.waitUntil(lambda: win.state == UiState.OPEN and not win.banner.isVisible(), timeout=4000)


def test_window_close_during_reconnect_returns_idle(qtbot, window):
    win, factory = window
    _scan_open(qtbot, win)
    factory.unplug(0)
    qtbot.waitUntil(lambda: "yeniden bağlanılacak" in win.banner.text(), timeout=4000)
    win.close_button.click()
    assert win.state == UiState.IDLE and not win.banner.isVisible()


# ---------------------------------------------------------------- sayfa haritası

def test_page_map_has_13_pages_and_honest_status():
    from interface.navigation import PAGES, STATUS_PLANNED
    assert len(PAGES) == 14 and len({p.key for p in PAGES}) == 14
    for p in PAGES:
        if p.status == STATUS_PLANNED:
            assert p.target == "" and p.phase and p.missing_tr      # planlı sayfa bir yere götürmez
        else:
            assert p.target


def test_go_to_page_navigates_and_never_fakes_planned(qtbot, window, monkeypatch):
    from interface import main_window as mw
    shown = []
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *a, **k: shown.append(a[1:]))
    win, _ = window
    win.set_ui_mode("basit")
    assert win.go_to_page("live") == "VAR"
    assert win.ui_mode == "gelismis" and win.tabs.currentIndex() == 0
    assert win.current_page() == "measure"
    assert win.go_to_page("history") == "VAR" and win.current_page() == "history"
    assert win.bottom_tabs.currentWidget() is win.history_panel
    assert win.go_to_page("quality") == "VAR" and win.current_page() == "production"
    assert win.go_to_page("dashboard") == "VAR" and win.current_page() == "home"   # v0.29: Ana Sayfa var
    assert win.go_to_page("settings") == "VAR" and win.current_page() == "settings"
    assert win.go_to_page("catalog") == "VAR" and win.current_page() == "catalog"
    assert not shown
    assert len(win.page_actions) == 14
