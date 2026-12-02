"""Aşama 7.1–7.2: kalibrasyon sihirbazı + canlı mercek düzeltmesi (ekransız Qt, sahte kamera).

Pim değerleri TEST VERİSİDİR (gerçek ölçüm değildir); kayıtlar geçici klasöre yazılır.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from calibration.intrinsics import IntrinsicCalibration
from calibration.undistort import Undistorter
from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import MainWindow, UiState

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=3, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)
PINS = ((3.0, 101.0), (8.0, 268.0), (13.0, 435.5), (20.0, 668.0))     # (mm, px) — test verisi


def _intr(w=1280, h=720, k1=-0.25) -> IntrinsicCalibration:
    f = 1000.0
    return IntrinsicCalibration((w, h), ((f, 0.0, w / 2), (0.0, f, h / 2), (0.0, 0.0, 1.0)),
                                (k1, 0.05, 0.0, 0.0, 0.0), 0.2, (0.2,) * 12, 12, 0.6, (9, 6), 10.0)


def test_undistorter_corrects_only_matching_size():
    u = Undistorter(_intr(), "ic_test.json")
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[::40, :] = 255
    out, ok = u.apply(frame)
    assert ok and out.shape == frame.shape and not np.array_equal(out, frame) and u.mismatch is None
    small = np.zeros((480, 640, 3), np.uint8)
    out2, ok2 = u.apply(small)
    assert not ok2 and out2 is small and u.mismatch == (640, 480)
    assert u.as_dict()["source_id"] == "ic_test.json"


@pytest.fixture
def window(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice()})
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "cap", logs_dir=tmp_path / "logs"))
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    yield win
    ctrl.shutdown(3000)


def _open(qtbot, win):
    win.on_scan()
    qtbot.waitUntil(lambda: win.camera_combo.count() == 1 and win.state == UiState.IDLE, timeout=3000)
    win.resolution_combo.setCurrentIndex(1)  # 1280×720
    win.open_button.click()
    qtbot.waitUntil(lambda: win.state == UiState.OPEN and win._props is not None, timeout=3000)
    qtbot.waitUntil(lambda: win.live_view.frames_shown >= 2, timeout=3000)


def _capture_meta(qtbot, win) -> dict:
    win.captured_metadata = None
    win.controller.capture()
    qtbot.waitUntil(lambda: win.captured_metadata is not None, timeout=3000)
    return win.captured_metadata


def test_wizard_requires_camera(qtbot, window):
    win = window
    d = win.open_calibration()
    for mm, px in PINS:
        d.add_pin(mm, px, 0.002)
    assert d.save_and_activate() is None and "Kamera bilgisi yok" in d.pin_out.toPlainText()
    assert d.add_live_board_frame() is None                 # canlı kare yok
    assert win.calibration_record is None


def test_pin_record_activate_clear_and_mismatch(qtbot, window):
    win = window
    _open(qtbot, win)
    d = win.open_calibration()
    with qtbot.waitSignal(d.record_activated, timeout=2000):
        for mm, px in PINS:
            d.add_pin(mm, px, 0.002)
        rec = d.save_and_activate()
    assert rec is not None and (d.cal_dir / f"{rec.calibration_id}.json").exists()
    assert win.calibration_record is rec and win.scale.method == "PIN_REGRESSION" and win.scale.is_validated
    assert rec.calibration_id in win.scale_status.text() and d.active_id == rec.calibration_id
    assert win.undistort_status.text() == "Mercek düzeltmesi: yok"
    # hızlı ölçek etkin kalibrasyonun üzerine yazamaz
    win.on_take_scale()
    assert win.scale.method == "PIN_REGRESSION" and "Hızlı ölçek" in win.banner.text()
    # başka çözünürlükte alınmış kayıt etkinleştirilemez
    other = replace(rec, calibration_id="KAL-SIDE-BASKA", camera=dict(rec.camera, width=640, height=480))
    assert not win.activate_calibration(other)
    assert "uyumsuz" in win.banner.text() and win.calibration_record is rec
    # kamera özellikleri değişirse kalibrasyon düşer (mm üretilmez)
    win.on_properties(replace(win._props, frame_width=640, frame_height=480))
    assert win.calibration_record is None and win.scale is None and "farklı" in win.banner.text()
    # kayıtlar sekmesinden yeniden etkinleştir, sonra "Ölçeği sil"
    win.on_properties(replace(win._props, frame_width=1280, frame_height=720))
    d.reload_records()
    d.rec_list.setCurrentRow(0)
    assert d.activate_selected() is not None and win.calibration_record is not None
    win.on_clear_scale()
    assert win.calibration_record is None and win.scale is None and d.active_id is None


def test_undistort_preview_and_record_with_intrinsics(qtbot, window):
    win = window
    _open(qtbot, win)
    d = win.open_calibration()
    ic = d.cal_dir / "ic_test_1280.json"
    ic.write_text(json.dumps(_intr().as_dict()), encoding="utf-8")
    # ham görüntüde ölçülmüş pimler, düzeltmeli kayda konamaz
    for mm, px in PINS:
        d.add_pin(mm, px, 0.002)
    d._fill_intrinsics_combo(select=ic.name)                 # seçim → canlı önizleme
    assert win._undistort_source == ic.name and "ÖNİZLEME" in win.undistort_status.text()
    assert _capture_meta(qtbot, win)["undistortion"]["source_id"] == ic.name
    assert d.save_and_activate() is None and "düzeltme" in d.pin_out.toPlainText()
    # önizleme açıkken satranç tahtası karesi alınmaz (ham olmalı)
    assert d.add_live_board_frame() is None and "HAM" in d.ic_out.toPlainText()
    # düzeltilmiş görüntüde ölçülmüş pimlerle kayıt
    d.pin_table.setRowCount(0)
    for mm, px in PINS:
        d.add_pin(mm, px, 0.002, tag=win._undistort_source)
    rec = d.save_and_activate()
    assert rec is not None and rec.intrinsics is not None and win.calibration_record is rec
    d.close()                                                # önizleme biter, kaydın düzeltmesi kalır
    qtbot.waitUntil(lambda: win._undistort_source == rec.calibration_id, timeout=2000)
    assert _capture_meta(qtbot, win)["undistortion"]["source_id"] == rec.calibration_id
    win.on_clear_scale()
    assert win._undistort_source is None and win.undistort_status.text() == "Mercek düzeltmesi: yok"
    assert _capture_meta(qtbot, win)["undistortion"] is None


def test_preview_size_mismatch_warns(qtbot, window):
    win = window
    _open(qtbot, win)
    d = win.open_calibration()
    ic = d.cal_dir / "ic_test_640.json"
    ic.write_text(json.dumps(_intr(640, 480).as_dict()), encoding="utf-8")
    with qtbot.waitSignal(win.controller.error, timeout=3000) as blocker:
        d._fill_intrinsics_combo(select=ic.name)
    assert blocker.args[0] == "UNDISTORT_SIZE_MISMATCH"
    qtbot.waitUntil(lambda: "uygulanmadı" in win.banner.text(), timeout=2000)
    assert _capture_meta(qtbot, win)["undistortion"] is None
