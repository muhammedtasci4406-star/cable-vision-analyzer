"""Mühendislik çalışma tezgâhı: paneller, tema, numune → ölçüm kaydı, AI paneli (ekransız Qt)."""

import json
from pathlib import Path
from dataclasses import replace

import pytest
from PyQt5.QtCore import Qt

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import MainWindow, UiState

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)


@pytest.fixture
def bench(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="ring")})
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG, paths=paths)
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    win.set_ui_mode("gelismis", save=False)      # v0.16: tezgâh testleri gelişmiş modda
    qtbot.addWidget(win)
    win.show()
    yield win, tmp_path
    ctrl.shutdown(3000)


def _open_live(qtbot, win):
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.on_open()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    win.act_live.trigger()                               # araç çubuğu ↔ onay kutusu eşlenir
    assert win.live_check.isChecked()
    qtbot.waitUntil(lambda: win.last_result is not None, timeout=20000)  # yavaş CI makineleri için geniş


def test_layout_pages_tabs_and_toolbar(bench):
    """v0.29: dock yerine KabloSeç düzeni: başlık + adım göstergesi + tam sayfa sekmeler."""
    win, _ = bench
    assert list(win.page_widgets) == ["home", "measure", "analysis", "catalog", "line_sizing", "history",
                                      "production", "settings"]
    assert win.current_page() == "measure"
    assert [win.tabs.tabText(i) for i in range(3)] == ["Kamera", "Ölçüm", "Yapay Zekâ"]
    assert [win.bottom_tabs.tabText(i) for i in range(win.bottom_tabs.count())] == [
        "Ölçüm Geçmişi", "Geçmiş Grafiği", "Bildirimler", "Olay Günlüğü"]
    assert not win.act_record.isEnabled() and not win.act_capture.isEnabled()
    # v0.32: Ölçüm sayfası üç sütun: kontroller | canlı görüntü | sonuçlar
    assert win.measure_split.count() == 3
    assert win.measure_split.widget(0) is win.tabs and win.measure_split.widget(1) is win.live_center
    assert win.result_column.isAncestorOf(win.est_box) and win.result_column.isAncestorOf(win.conformity_panel)
    win.measure_split.setSizes([1200, 100, 100])
    win.reset_layout()
    sizes = win.measure_split.sizes()
    assert sizes[1] > sizes[0] and sizes[1] > sizes[2]


def test_theme_toggle_is_saved(bench):
    win, tmp = bench
    start = win.theme
    win.toggle_theme()
    assert win.theme != start
    saved = json.loads((tmp / "results" / "arayuz.json").read_text(encoding="utf-8"))
    assert saved["theme"] == win.theme
    win.apply_theme("light")
    assert win.theme_actions["light"].isChecked()


def test_builtin_verifier_is_active_by_default(bench):
    win, _ = bench
    assert win.ai_panel.model is not None and win.ai_panel.verifier_check.isChecked()
    assert "açık" in win.ai_status_label.text()
    assert "Sentetik test" in win.ai_panel.report_view.toPlainText()
    win.ai_panel.verifier_check.setChecked(False)
    assert "kapalı" in win.ai_status_label.text()


def test_record_measurement_requires_sample_then_saves_to_history(qtbot, bench):
    win, tmp = bench
    _open_live(qtbot, win)
    win.on_record_measurement()                          # numune yok → hata bandı, kayıt yok
    assert win.banner.isVisible() and "numune" in win.banner.text()
    assert not win.record_button.isEnabled()

    sid = win.project_panel.add_sample("N01")
    assert win.project_panel.active_sample == sid and "N01" in win.sample_status.text()
    qtbot.waitUntil(lambda: win.record_button.isEnabled(), timeout=3000)
    win.record_button.click()
    qtbot.waitUntil(lambda: win.last_measurement_id is not None, timeout=5000)
    ms = win.workspace.measurements(sid)
    assert len(ms) == 1 and ms[0]["session_name"] == "Oturum 1"
    assert ms[0]["diameter_px"] is not None and ms[0]["diameter_mm"] is None   # ölçek yok → NULL
    assert ms[0]["image_path"] and (tmp / "results" / "captures" / "N01").exists()
    assert win.history_panel.table.rowCount() == 1
    assert win.history_panel.table.item(0, 6).text() == "—"

    # ikinci ölçüm aynı oturuma gider
    win.last_measurement_id = None
    win.on_record_measurement()
    qtbot.waitUntil(lambda: win.last_measurement_id is not None, timeout=5000)
    assert len(win.workspace.measurements(session_id=ms[0]["session_id"])) == 2


def test_capture_and_label_into_dataset(qtbot, bench):
    win, tmp = bench
    win.project_panel.add_sample("N07")
    _open_live(qtbot, win)
    win.on_capture()
    qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
    assert win.dataset_button.isEnabled() and win.act_label.isEnabled()
    img, lab = win.on_add_to_dataset()
    assert img.exists() and img.name.startswith("N07_")
    meta = json.loads(lab.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["sample_id"] == "N07"
    assert "1 numune" in win.ai_panel.dataset_label.text()


def test_sample_with_catalog_sets_expected_type(bench):
    win, _ = bench
    cid = win.expected_combo.itemData(1)
    win.project_panel.add_sample("N02", catalog_id=cid)
    assert win.expected_combo.currentData() == cid
    assert win.tabs.currentIndex() == 1


@pytest.fixture
def braid_bench(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice(width=960, height=540, pattern="braid")})
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG, paths=paths)
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    yield win
    ctrl.shutdown(3000)


def test_winding_analysis_tab_captures_and_records(qtbot, braid_bench):
    win = braid_bench
    win.show_page("analysis")
    assert win.current_page() == "analysis"
    win.analysis_panel.winding_button.click()            # kamera kapalı → hata, çökme yok
    assert win.banner.isVisible()
    win.project_panel.add_sample("ORGU-1")
    _open_live(qtbot, win)
    win.analysis_panel.winding_button.click()            # kare yok → önce yakalar, sonra analiz eder
    qtbot.waitUntil(lambda: win.analysis_panel.last_winding is not None, timeout=30000)
    res = win.analysis_panel.last_winding
    assert res.classification.label.value == "BRAIDED"
    assert abs(res.families[0].angle.value - 35) < 1.5
    assert "Örgü" in win.analysis_panel.winding_label.text()
    assert "Sargı analizi" in win.capture_info.text()
    # analiz yapılan kare, analiz sonucuyla birlikte kaydedilir (yeni kare yakalanmaz)
    frame = win.captured_frame
    win.on_record_measurement()
    assert win.last_measurement_id is not None and win.captured_frame is frame
    data = json.loads(win.workspace.measurements()[-1]["data"])
    assert data["result"]["analyses"]["winding"]["class"] == "BRAIDED"
    ov = data["result"]["analyses"]["winding"]["overlay_path"]
    assert Path(ov).is_file() and ov.endswith("_winding.png")
    assert "Örgü" in data["result"]["analyses"]["winding"]["summary_tr"]
    # geçmişten PDF rapor
    win.history_panel.only_active.setChecked(False)
    pdf = win.history_panel.export_pdf(win.captures_dir.parent / "rapor.pdf")
    assert pdf.read_bytes()[:5] == b"%PDF-"
    # yeni yakalama eski analiz sonucunu siler (başka kareye ait)
    win.on_capture()
    qtbot.waitUntil(lambda: win.captured_frame is not frame, timeout=3000)
    assert win.analysis_panel.results == {}


def test_cross_section_analysis_from_fake_camera(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice(width=960, height=540, pattern="section")})
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    try:
        win = MainWindow(ctrl, replace(DEFAULT_CONFIG, camera=CAM_CFG, paths=paths))
        qtbot.addWidget(win)
        win.show()
        _open_live(qtbot, win)
        win.on_capture()
        qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
        win.analysis_panel.section_button.click()
        assert win.analysis_panel.wait_idle(30000)
        res = win.analysis_panel.last_section
        assert res is not None and res.n_cores == 4
        assert "Damar sayısı: 4" in win.analysis_panel.section_label.text()
        assert "section" in win.analysis_panel.results
    finally:
        ctrl.shutdown(3000)


def test_print_ocr_analysis_from_fake_camera(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice(width=960, height=540, pattern="print")})
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    try:
        win = MainWindow(ctrl, replace(DEFAULT_CONFIG, camera=CAM_CFG, paths=paths))
        qtbot.addWidget(win)
        win.show()
        _open_live(qtbot, win)
        win.on_capture()
        qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
        # motor kurulu olmasa da akış çalışsın diye sabit çıktı veren motor
        win.analysis_panel.print_engine = lambda img: [("HES KABLO N2XY 4x16 0,6/1 kV", 0.9, None)]
        win.analysis_panel.print_button.click()
        assert win.analysis_panel.wait_idle(30000)
        res = win.analysis_panel.last_print
        assert res is not None and res.info.family == "N2XY"
        assert "Aile: N2XY" in win.analysis_panel.print_label.text()
        assert "print" in win.analysis_panel.results
    finally:
        ctrl.shutdown(3000)


def test_quality_indicator_and_frame_averaging(qtbot, bench):
    win, _ = bench
    _open_live(qtbot, win)
    qtbot.waitUntil(lambda: win.last_quality is not None, timeout=5000)
    assert win.quality_status.text().startswith("Kalite:")
    win.avg_spin.setValue(4)
    qtbot.wait(400)                                     # son karelerin birikmesi
    win.on_capture()
    qtbot.waitUntil(lambda: win.captured_frame is not None, timeout=3000)
    avg = win.captured_metadata["frame_average"]
    assert avg["n_requested"] == 4 and 1 <= avg["n_used"] <= 4
    assert win.captured_metadata["quality"]["level"] in ("İYİ", "UYARI", "KÖTÜ")
    assert "kare ortalaması" in win.capture_info.text()
    assert '"capture_average": 4' in win.ui_settings_path.read_text(encoding="utf-8")
