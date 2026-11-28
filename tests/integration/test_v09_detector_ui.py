"""v0.9: dedektör denetleyicide yüklenir, panelden eğitim/geri dönüş, etiketlemede elle kutu."""

import builtins
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QMessageBox

import ai.learned_detector as ld
from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import CameraConfig

CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5,
                   disconnect_timeout_s=2.0, preview_max_fps=100.0)


def _panel(qtbot, tmp_path):
    from interface.ai_panel import AIPanel

    p = AIPanel(tmp_path / "verifier.npz", tmp_path / "ds")
    qtbot.addWidget(p)
    return p


def test_controller_reports_builtin_detector_and_reloads(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(ld, "DEFAULT_MODEL_PATH", tmp_path / "round_detector.onnx")
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="round")})
    ctrl = CameraController(CFG, factory, grab_interval_ms=5)
    ctrl.start()
    try:
        qtbot.waitUntil(lambda: ctrl.ai_available, timeout=5000)
        assert "sentetik" in ctrl.ai_message
        results = []
        ctrl.analysis_ready.connect(results.append)
        with qtbot.waitSignal(ctrl.opened, timeout=3000):
            ctrl.open_camera(0, "FAKE", 0, 0)
        ctrl.set_ai_enabled(True)
        ctrl.set_live_analysis(True)
        qtbot.waitUntil(lambda: len(results) >= 3, timeout=8000)
        assert results[-1].diameter_px is not None
        # kullanıcı modeli diske yazıldı → yeniden yükle → mesaj değişir
        user = tmp_path / "round_detector.onnx"
        user.write_bytes(ld.BUILTIN_MODEL_PATH.read_bytes())
        user.with_suffix(".json").write_text('{"input_size": 320, "training_data": "sentetik + kullanıcı"}',
                                             encoding="utf-8")
        ctrl.reload_detector()
        qtbot.waitUntil(lambda: "sentetik + kullanıcı" in ctrl.ai_message, timeout=5000)
        assert ctrl.ai_available
    finally:
        assert ctrl.shutdown(3000)


def test_training_without_torch_explains_install(qtbot, monkeypatch, tmp_path):
    p = _panel(qtbot, tmp_path)
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "torch":
            raise ImportError("yok")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    assert p.start_detector_training() is False
    assert "requirements-ml.txt" in shown[0]


def test_training_needs_labeled_frames(qtbot, monkeypatch, tmp_path):
    import pytest

    pytest.importorskip("torch")
    p = _panel(qtbot, tmp_path)
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    assert p.start_detector_training() is False
    assert "en az 5" in shown[0]


def test_revert_backs_up_user_detector(qtbot, monkeypatch, tmp_path):
    user = tmp_path / "round_detector.onnx"
    for suf in (".onnx", ".json", ".pt"):
        user.with_suffix(suf).write_text("x")
    monkeypatch.setattr(ld, "DEFAULT_MODEL_PATH", user)
    p = _panel(qtbot, tmp_path)
    with qtbot.waitSignal(p.detector_changed, timeout=1000):
        p.on_detector_revert()
    assert not user.exists()
    assert len(list(tmp_path.glob("round_detector_yedek_*"))) == 3


def test_label_dialog_manual_box_is_saved(qtbot, tmp_path):
    from interface.ai_panel import LabelDialog

    frame = np.full((720, 1280, 3), 128, np.uint8)
    dlg = LabelDialog(frame, [], "test")
    qtbot.addWidget(dlg)
    dlg.preview.box_drawn.emit(100.0, 120.0, 300.0, 280.0)
    dlg.preview.box_drawn.emit(10.0, 10.0, 50.0, 50.0)
    dlg.preview.undo.emit()
    assert dlg.manual == [[100.0, 120.0, 300.0, 280.0]]
    p = _panel(qtbot, tmp_path)
    img_path, lab_path = p.label_frame(frame, accept=[], interactive=False, manual_boxes=dlg.manual)
    line = lab_path.read_text(encoding="utf-8").split()
    assert line[0] == "0" and abs(float(line[1]) - 250 / 1280) < 1e-4 and abs(float(line[3]) - 300 / 1280) < 1e-4
