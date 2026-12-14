"""CVA 1.0 Faz 3 arayüz: model kartları penceresi, profil ataması kaydı ve canlı analize uygulanması, AI süresi."""

from __future__ import annotations

from dataclasses import replace

import pytest

import ai.assignment as asg
import ai.yolo_runtime as yr
from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import MainWindow

CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5, disconnect_timeout_s=2.0)


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(yr, "_SEG", None)
    monkeypatch.setattr(yr, "_CLS", None)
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
    asg.set_active(asg.ModelAssignment())


def test_cards_dialog_save_apply_and_export(qtbot, window, tmp_path, monkeypatch):
    win = window
    d = win.open_model_cards()
    keys = [c.key for c in d.cards]
    assert {"seg", "winding_cls", "round_detector", "verifier", "family_cls", "defect_type"} <= set(keys)
    row = keys.index("family_cls")
    d.table.setCurrentCell(row, 0)
    assert "EĞİTİLMEDİ" in d.details.toPlainText()
    assert d.table.item(row, 1).text() == "EĞİTİLMEDİ"
    cb = d.combos[("DIS_YUZEY", "winding_cls")]
    cb.setCurrentIndex(cb.findData("kapali"))
    d.device.setCurrentIndex(d.device.findData("cpu"))
    with qtbot.waitSignal(d.assignment_changed, timeout=2000):
        a = d.save_and_apply()
    assert a is not None and asg.active().source("DIS_YUZEY", "winding_cls") == "kapali"
    assert (tmp_path / "model_atama.json").exists()
    assert not yr.get_winding_classifier().available
    assert {c.key: c for c in d.cards}["winding_cls"].status == "YOK"
    md = d.export_markdown(tmp_path / "kartlar.md")
    assert md is not None and "Model kartları" in md.read_text("utf-8")
    # kullanıcı modeli olmayan atama: kaydedilir ama "model dosyası YOK" uyarısı verilir
    cb2 = d.combos[("KESIT", "seg")]
    cb2.setCurrentIndex(cb2.findData("kullanici"))
    monkeypatch.setattr(yr, "USER_DIR", tmp_path / "bos_models")
    d.save_and_apply()
    assert "YOK" in d.status.text()


def test_saved_assignment_is_loaded_on_start(qtbot, tmp_path, monkeypatch):
    asg.ModelAssignment(device="cpu", sources={"KESIT": {"round_detector": "kapali"}}).save(
        tmp_path / "model_atama.json")
    factory = FakeCameraFactory({0: FakeDevice()})
    cfg = replace(DEFAULT_CONFIG, camera=CFG,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "c", logs_dir=tmp_path / "l"))
    ctrl = CameraController(CFG, factory, grab_interval_ms=10)
    ctrl.start()
    try:
        win = MainWindow(ctrl, cfg)
        qtbot.addWidget(win)
        assert asg.active().device == "cpu" and asg.active().source("KESIT", "round_detector") == "kapali"
        # bozuk dosya: varsayılan kullanılır, neden pencerede yazılır
        (tmp_path / "model_atama.json").write_text("{", encoding="utf-8")
        win._load_model_assignment()
        assert asg.active().device == "auto"
        d = win.open_model_cards()
        assert "okunamadı" in d.status.text()
    finally:
        ctrl.shutdown(3000)
        asg.set_active(asg.ModelAssignment())


def test_ai_time_label(qtbot, window):
    window.on_ai_time(31.6)
    assert window.ai_time_label.text() == "AI süresi: 32 ms"
