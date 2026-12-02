"""Aşama 7.4–7.5: model atölyesi (veri seti → eğitim → kayıt → çalışma zamanı; anomali ısı haritası).

Görüntüler küçük SENTETİK doku yamalarıdır; burada "GERCEK" klasörüne konmaları yalnızca akışı test etmek
içindir (gerçek veri değildir, doğruluk iddiası yoktur). Her şey geçici klasöre yazılır.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from dataset_tools.manifest import read_rows, write_rows, IMAGE_COLUMNS
from interface.model_workshop import ModelWorkshop, build_anomaly_job

FOLDERS = {"parallel": "PARALLEL_AXIAL", "parallel_ring": "PARALLEL_RING", "braided": "BRAIDED"}


def _patch(label: str, rng: np.random.Generator, size: int = 64) -> np.ndarray:
    period = rng.uniform(6, 10)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    ph = rng.uniform(0, 2 * np.pi)
    f = {"PARALLEL_AXIAL": np.sin(2 * np.pi * y / period + ph), "PARALLEL_RING": np.sin(2 * np.pi * x / period + ph)}.get(
        label, np.sin(2 * np.pi * (x + y) / period + ph) * np.sin(2 * np.pi * (x - y) / period))
    g = (128 + 90 * f + rng.normal(0, 8, f.shape)).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


@pytest.fixture
def ws(qtbot, tmp_path):
    w = ModelWorkshop(tmp_path / "dataset", tmp_path / "models" / "kayit", tmp_path / "egitim",
                      tmp_path / "models" / "anomali", tmp_path / "rt" / "yolo_winding_cls.onnx")
    qtbot.addWidget(w)
    yield w
    w.shutdown()


def _fill_dataset(w, rng):
    w.init_dataset()
    root = w.dataset_root
    for folder, label in FOLDERS.items():
        for i in range(8):
            cv2.imwrite(str(root / "raw" / folder / f"{folder}_{i}.png"), _patch(label, rng))
    assert w.register_images()["added"] == 24
    rows = read_rows(root / "metadata" / "images.csv")
    for k, r in enumerate(rows):                        # her görüntü çifti bir numune / oturum (test verisi)
        r["numune_id"], r["oturum"] = f"N{k // 2:03d}", f"O{k // 2:03d}"
    write_rows(root / "metadata" / "images.csv", rows, IMAGE_COLUMNS)
    assert w.make_split() is not None
    assert w.make_split() is None and "var" in w.ds_out.toPlainText()     # üzerine yazma onaysız yapılmaz


def test_dataset_qc_runs_in_background(qtbot, ws):
    _fill_dataset(ws, np.random.default_rng(0))
    with qtbot.waitSignal(ws._runner.finished, timeout=30000):
        assert ws.run_qc()
    assert "kalite kontrolü" in ws.ds_out.toPlainText().lower()
    assert (ws.dataset_root / "metadata" / "qc_raporu.json").exists()


def test_train_register_promote_rules_and_export(qtbot, ws):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    _fill_dataset(ws, np.random.default_rng(1))
    ws.task_combo.setCurrentIndex(ws.task_combo.findData("winding_cls"))
    for a, c in ws.arch_checks.items():
        c.setChecked(a == "mobilenet_v3_small")
    ws.epochs.setValue(1)
    ws.imgsz.setValue(64)
    ws.batch.setValue(8)
    ws.device.setCurrentIndex(ws.device.findData("cpu"))
    with qtbot.waitSignal(ws._runner.finished, timeout=240000):
        assert ws.start_training()
        assert not ws.start_training()                     # aynı anda ikinci iş yok
    out = ws.train_out.toPlainText()
    assert "Kayda eklendi: winding_cls/v001" in out, out
    assert ws.reg_table.rowCount() == 1 and "Aday" in ws.reg_table.item(0, 2).text()
    ws.reg_table.selectRow(0)
    # QC hatalı (az örnek, küçük görüntü) → doğrulandı verilemez
    ws.reason.setText("test")
    assert not ws.promote_selected() and "DOGRULANDI verilemez" in ws.reg_out.toPlainText()
    # çalışma zamanına ver: onaysız yazılmaz, var olan dosya .bak olur
    ws.confirm = lambda _t: False
    assert ws.export_selected() is None and not ws.runtime_cls_path.exists()
    ws.confirm = lambda _t: True
    ws.runtime_cls_path.parent.mkdir(parents=True)
    ws.runtime_cls_path.write_bytes(b"eski")
    with qtbot.waitSignal(ws.runtime_model_changed, timeout=2000):
        dst = ws.export_selected()
    assert dst == ws.runtime_cls_path and (dst.parent / "yolo_winding_cls.onnx.bak").read_bytes() == b"eski"
    meta = json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["status"] == "ADAY" and "DOĞRULANMADI" in ws.reg_out.toPlainText()
    from ai.yolo_runtime import YoloWindingClassifier

    assert YoloWindingClassifier(dst, prefer="cpu").available


def test_stopped_training_is_not_registered(qtbot, ws):
    pytest.importorskip("torch")
    _fill_dataset(ws, np.random.default_rng(2))
    for a, c in ws.arch_checks.items():
        c.setChecked(a == "mobilenet_v3_small")
    ws.epochs.setValue(50)
    ws.imgsz.setValue(64)
    ws.device.setCurrentIndex(ws.device.findData("cpu"))
    with qtbot.waitSignal(ws._runner.finished, timeout=240000):
        assert ws.start_training()
        ws.stop_training()
    assert "kayda eklenmedi" in ws.train_out.toPlainText()
    assert ws.reg_table.rowCount() == 0


def test_anomaly_build_and_overlay(qtbot, ws, tmp_path):
    rng = np.random.default_rng(3)
    normal = tmp_path / "normal"
    normal.mkdir()
    for i in range(8):
        cv2.imwrite(str(normal / f"n{i}.png"), cv2.resize(_patch("BRAIDED", rng, 128), (256, 256)))
    with pytest.raises(ValueError, match="En az 4"):
        build_anomaly_job(str(tmp_path), str(tmp_path / "x"), False)
    ws.normal_dir.setText(str(normal))
    with qtbot.waitSignal(ws._runner.finished, timeout=60000):
        assert ws.build_anomaly()
    assert ws.an_combo.count() == 1 and ws.anomaly_model is not None and ws.anomaly_model.threshold is not None
    assert ws.anomaly_model.meta["n_train_images"] == 6
    assert not ws.run_anomaly()                            # yakalanan kare yok
    frame = cv2.resize(_patch("BRAIDED", rng, 128), (256, 256))
    cv2.circle(frame, (128, 128), 30, (255, 255, 255), -1)       # yapay leke
    ws.frame_provider = lambda: frame
    with qtbot.waitSignal(ws.overlay_ready, timeout=30000) as blk:
        assert ws.run_anomaly()
    img, text = blk.args
    assert img.shape == frame.shape and "düşük güven" in text
    assert ws.anomaly_result is not None and "kusur türü belirlenmez" in " ".join(ws.anomaly_result.notes)


def test_main_window_opens_workshop(qtbot, tmp_path):
    from dataclasses import replace

    from camera.camera_worker import CameraController
    from camera.fake_capture import FakeCameraFactory, FakeDevice
    from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
    from interface.main_window import MainWindow

    cam = CameraConfig(backends=("FAKE",), max_probe_index=1)
    cfg = replace(DEFAULT_CONFIG, camera=cam,
                  paths=PathsConfig(results_dir=tmp_path / "res", captures_dir=tmp_path / "c",
                                    logs_dir=tmp_path / "l", models_dir=tmp_path / "models"))
    ctrl = CameraController(cam, FakeCameraFactory({0: FakeDevice()}), grab_interval_ms=10)
    ctrl.start()
    try:
        win = MainWindow(ctrl, cfg)
        qtbot.addWidget(win)
        w = win.open_workshop()
        assert w.registry_root == tmp_path / "models" / "kayit" and w.dataset_root == tmp_path / "dataset"
        assert w.frame_provider() is None
        w.overlay_ready.emit(np.zeros((40, 60, 3), np.uint8), "deneme")
        assert win.capture_info.text() == "deneme"
        win.close()
    finally:
        ctrl.shutdown(3000)
