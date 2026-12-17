"""Ana pencere uçtan uca akış (ekransız Qt, sahte kamera)."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtCore import Qt

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from core.image_io import load_image
from interface.camera_widget import bgr_to_qimage
from interface.main_window import MainWindow, UiState

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=3, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)


@pytest.fixture
def window(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice()})
    cfg = replace(
        DEFAULT_CONFIG,
        camera=CAM_CFG,
        paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "Yakalamalar_çğş",
                          logs_dir=tmp_path / "logs"),
    )
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    yield win, factory
    ctrl.shutdown(3000)


def _scan_and_open(qtbot, win):
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.resolution_combo.setCurrentIndex(1)  # 1280×720
    win.open_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    qtbot.waitUntil(lambda: win.live_view.frames_shown >= 3, timeout=3000)


def test_initial_state_buttons(window):
    win, _ = window
    assert not win.open_button.isEnabled()
    assert not win.capture_button.isEnabled()
    assert not win.save_button.isEnabled()
    assert win.scan_button.isEnabled()


def test_full_flow_scan_open_live_capture_save_close(qtbot, window):
    win, _ = window
    _scan_and_open(qtbot, win)
    assert win.live_view.image_size == (1280, 720)
    assert not win.open_button.isEnabled() and win.close_button.isEnabled()
    # özellik tablosu dolu
    names = [win.props_table.item(r, 0).text() for r in range(win.props_table.rowCount())]
    assert "Görüntü formatı (FOURCC)" in names and "Otomatik odak" in names

    win.capture_button.click()
    qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
    assert win.save_button.isEnabled()
    path = win.on_save()
    assert path is not None and path.exists()
    assert path.name in win.capture_info.text()
    assert np.array_equal(load_image(path, unchanged=True), win.captured_frame)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["width"] == 1280 and meta["camera"]["camera_id"] == "FAKE:0"
    assert "Kalibrasyon uygulanmamıştır" in meta["note"]

    win.close_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.IDLE, timeout=3000)
    assert win.live_view.image_size is None
    assert win.save_button.isEnabled()  # yakalanmış kare kapanınca da kaydedilebilir


def test_disconnect_shows_banner_and_allows_reopen(qtbot, window):
    win, factory = window
    _scan_and_open(qtbot, win)
    factory.unplug(0)
    qtbot.waitUntil(lambda: win.state == UiState.DISCONNECTED, timeout=4000)
    assert win.banner.isVisible() and "bağlantısı kesildi" in win.banner.text()
    assert not win.capture_button.isEnabled()
    assert win.open_button.isEnabled()
    factory.replug(0)
    win.open_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    assert not win.banner.isVisible()


def test_no_camera_found_shows_warning(qtbot, tmp_path):
    ctrl = CameraController(CAM_CFG, FakeCameraFactory({}), grab_interval_ms=10)
    ctrl.start()
    try:
        win = MainWindow(ctrl, replace(DEFAULT_CONFIG, paths=PathsConfig(
            results_dir=tmp_path, captures_dir=tmp_path / "c", logs_dir=tmp_path / "l")))
        qtbot.addWidget(win)
        win.on_scan()
        qtbot.waitUntil(lambda: win.state == UiState.IDLE, timeout=3000)
        assert win.camera_combo.count() == 0
        assert "Kamera bulunamadı" in win.banner.text()
        assert not win.open_button.isEnabled()
    finally:
        ctrl.shutdown(3000)


def test_save_without_capture_reports_error(window):
    win, _ = window
    assert win.on_save() is None
    assert "yakalanmış görüntü yok" in win.banner.text()


@pytest.mark.parametrize("shape", [(10, 20, 3), (10, 20), (10, 20, 4)])
def test_bgr_to_qimage_dimensions(qapp, shape):
    img = bgr_to_qimage(np.zeros(shape, np.uint8))
    assert (img.width(), img.height()) == (20, 10)


def test_bgr_to_qimage_converts_channel_order(qapp):
    frame = np.zeros((2, 2, 3), np.uint8)
    frame[:, :, 0] = 255  # BGR'de mavi
    c = bgr_to_qimage(frame).pixelColor(0, 0)
    assert (c.red(), c.green(), c.blue()) == (0, 0, 255)


def test_bgr_to_qimage_rejects_bad_input(qapp):
    with pytest.raises(ValueError):
        bgr_to_qimage(np.zeros((2, 2), np.float32))


# ---- canlı çap analizi ve katalog --------------------------------------------

def test_live_analysis_ui_scale_and_catalog(qtbot, window):
    win, _ = window
    _scan_and_open(qtbot, win)            # 1280×720, sahte bant = 120 px
    win.live_check.setChecked(True)
    qtbot.waitUntil(lambda: win.last_result is not None and win.last_result.diameter_px.value is not None, timeout=4000)
    assert "px" in win.diameter_label.text() and "ölçek yok" in win.diameter_label.text()
    assert win.live_view.roi_fraction == 0.9
    assert "mm ölçek" in win.catalog_label.text() or "ölçek yok" in win.catalog_label.text()
    assert win.catalog_panel._match == {}
    assert "Katalog" in win.pages.tabText(win.pages.indexOf(win.page_widgets["catalog"]))   # v0.29 tam sayfa

    # Hızlı ölçek: bandın gerçek çapı 10,3 mm kabul edilsin
    win.ref_spin.setValue(10.3)
    win.scale_button.click()
    assert win.scale is not None and "TAHMİNİ" in win.scale_label.text()
    qtbot.waitUntil(lambda: win.last_result.diameter_mm.value is not None, timeout=4000)
    assert "TAHMİNİ" in win.diameter_label.text()
    assert abs(win.last_result.diameter_mm.value - 10.3) < 0.15

    # Ölçüm → katalog: uyan tipler katalog tablosunda vurgulanır
    qtbot.waitUntil(lambda: len(win.catalog_panel._match) > 0, timeout=3000)
    # v0.16.1: uygun kablolar ölçüm sekmesinde ve canlı görüntü altındaki satırda da görünür
    qtbot.waitUntil(lambda: win.match_list.count() > 0 and bool(win.match_list.item(0).data(Qt.UserRole)), timeout=3000)
    assert "mm –" not in win.match_list.item(0).text() and " mm · skor " in win.match_list.item(0).text() and " · " in win.match_list.item(0).text()
    assert "Tahmini kablo: " in win.readout_label.text() and "TAHMİNİ" in win.readout_label.text()   # v0.28
    best_id = win.match_list.item(0).data(Qt.UserRole)
    assert best_id == win.last_catalog_check.candidates[0].entry.id
    win.catalog_panel.only_matches.setChecked(True)
    assert set(win.catalog_panel.visible_ids()) == set(win.catalog_panel._match)
    # Katalog → ölçüm: uygun ve uygun olmayan beklenen tip
    ok_id = "HES_KABLO_N2XY_1X25_0-6_1_KV"      # HES föyü: yaklaşık 10,5 mm
    bad_id = "HES_KABLO_N2XY_4X16_0-6_1_KV"     # HES föyü: yaklaşık 20,5 mm
    nym = win.expected_combo.findData(ok_id)
    nya = win.expected_combo.findData(bad_id)
    assert nym > 0 and nya > 0
    win.expected_combo.setCurrentIndex(nya)
    assert "UYGUN DEĞİL" in win.catalog_label.text()
    # ayrı bildirim mekanizması: uyumsuzluk ve kesit görüntüsü yok uyarıları
    codes = {r["code"] for r in win.notifications.history()}
    assert {"NO_SECTION", "EXPECTED_INCONSISTENT", "ESTIMATED_SCALE"} <= codes
    assert any("Bildirimler" in win.bottom_tabs.tabText(i) for i in range(win.bottom_tabs.count()))
    win.expected_combo.setCurrentIndex(nym)
    qtbot.waitUntil(lambda: "UYGUN —" in win.catalog_label.text() or "SINIRDA" in win.catalog_label.text(),
                    timeout=3000)

    # Yakalanan karede analiz ve katalog sonucu üstveriye yazılır
    win.capture_button.click()
    qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
    path = win.on_save()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["live_analysis"]["diameter_mm"]["status"] == "LOW_CONFIDENCE"
    assert meta["catalog_check"]["expected_id"] == ok_id

    win.clear_scale_button.click()
    qtbot.waitUntil(lambda: win.last_result.diameter_mm.value is None, timeout=3000)
    win.live_check.setChecked(False)
    assert win.live_view.roi_fraction is None


def test_overlay_drawn_on_frame(qapp):
    from image_processing.live_diameter import Roi, analyze_frame
    from interface.camera_widget import ImageView
    from tools.make_synthetic import end_view

    img = end_view(diameter_px=120)
    view = ImageView("x")
    view.roi_fraction = 0.9
    view.overlay = analyze_frame(img, Roi.centered(640, 480, 0.9))
    view.resize(640, 480)
    view.show_frame(img)
    shown = view._pixmap.toImage()
    # daire çizgisi yeşil: dairenin sağ kenarındaki piksel yeşil olmalı
    cx, cy, r = view.overlay.circle
    c = shown.pixelColor(int(round(cx + r)), int(round(cy)))
    assert c.green() > 150 and c.red() < 100
