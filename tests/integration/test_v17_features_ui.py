"""v0.17: üretim modu, iki yönlü ölçüm ve doğrulama sihirbazı (ekransız Qt)."""

import json
from dataclasses import replace

import pytest

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import MainWindow, UiState

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)


@pytest.fixture
def live(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="ring")})
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG, paths=paths)
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.on_open()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN, timeout=3000)
    win.act_live.trigger()
    qtbot.waitUntil(lambda: win.last_result is not None and win.last_result.diameter_px.value is not None,
                    timeout=5000)
    win.ref_spin.setValue(10.5)
    win.scale_button.click()
    qtbot.waitUntil(lambda: win.last_result.diameter_mm.value is not None, timeout=4000)
    yield win
    ctrl.shutdown(3000)


def _last_data(win):
    m = win.workspace.measurements()[-1]
    return json.loads(m["data"])["result"]


def test_two_direction_attached_to_next_record(qtbot, live):
    win = live
    i = win.pages.indexOf(win.page_widgets["production"])
    assert win.pages.tabText(i) == "🏭 Üretim" and win.pages.isTabVisible(i)
    win.two_dir_button.click()
    assert "90°" in win.two_dir_button.text()
    win.two_dir_button.click()
    assert win.two_dir.complete and "ovalite" in win.two_dir_label.text()
    win.on_record_measurement()
    qtbot.waitUntil(lambda: win.last_measurement_id is not None, timeout=5000)
    td = _last_data(win)["two_direction"]
    assert td["unit"] == "mm" and abs(td["mean"] - 10.5) < 0.5
    assert not win.two_dir.readings and "0°" in win.two_dir_button.text()


def test_production_mode_manual_spec_and_auto_record(qtbot, live):
    win = live
    pp = win.production_panel
    pp.src_manual.setChecked(True)
    pp.nominal.setValue(10.5)
    pp.tol.setValue(0.5)
    pp.auto_check.setChecked(True)
    pp.enable_check.setChecked(True)
    qtbot.waitUntil(lambda: pp.last_verdict is not None and pp.last_verdict.value == "PASS", timeout=4000)
    # v0.22 (Faz 5): hızlı tek nokta ölçek doğrulanmış kalibrasyon değildir → GEÇ verilmez
    assert pp.verdict_label.text() == "DOĞRULANMADI"
    qtbot.waitUntil(lambda: len(win.workspace.measurements()) == 1, timeout=10000)   # kararlı → bir kayıt
    prod = _last_data(win)["production"]
    assert prod["verdict"] == "PASS" and prod["qc_status"] == "UNVERIFIED" and not prod["gate"]["validated"]
    assert pp.counters.total == 1 and pp.counters.by_status == {"UNVERIFIED": 1}
    qtbot.wait(800)
    assert len(win.workspace.measurements()) == 1          # aynı kablo tekrar kaydedilmez
    pp.nominal.setValue(20.0)
    qtbot.waitUntil(lambda: pp.verdict_label.text() == "UYARI", timeout=3000)   # sınır dışı ama KAL kesin değil
    assert pp.last_verdict.value == "FAIL"


def test_production_spec_from_expected_catalog_entry(qtbot, live):
    win = live
    win.expected_combo.setCurrentIndex(1)
    s = win.production_panel.spec()
    e = win.catalog.get(win.expected_combo.currentData())
    assert s.lower_mm == e.outer_diameter_min_mm and e.designation in win.production_panel.spec_label.text()


def test_validation_dialog_flow(qtbot, live, tmp_path):
    win = live
    win.on_record_measurement()
    qtbot.waitUntil(lambda: win.last_measurement_id is not None, timeout=5000)
    dlg = win.open_validation()
    qtbot.addWidget(dlg)
    assert dlg.table.rowCount() == 1 and "YETERSİZ" in dlg.result_label.text()
    dlg.table.selectRow(0)
    dlg.ref_spin.setValue(10.5)
    dlg.ref_button.click()
    assert dlg.report.tolerance.n == 1 and dlg.table.item(0, 2).text() == "10,500"
    out = dlg.export_pdf(tmp_path / "d.pdf")
    assert out.stat().st_size > 2000
