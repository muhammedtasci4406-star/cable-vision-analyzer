"""İsteğe bağlı AI dedektörü: model yoksa klasik yönteme düşme, YOLO çıktısı çözme, veri seti."""

from __future__ import annotations

import numpy as np

from ai.learned_detector import LearnedRoundDetector, decode_yolo_output, save_yolo_sample
from core.status import MeasurementStatus


def test_missing_model_falls_back(tmp_path):
    det = LearnedRoundDetector(tmp_path / "yok.onnx")
    assert not det.available
    assert det.status == MeasurementStatus.MODEL_UNAVAILABLE
    assert "klasik" in det.message_tr
    assert det.detect(np.zeros((100, 100), np.uint8)) == []
    assert det.candidates(np.zeros((100, 100), np.uint8)) == []


def test_corrupt_model_falls_back(tmp_path):
    p = tmp_path / "bozuk.onnx"
    p.write_bytes(b"not a model")
    det = LearnedRoundDetector(p)
    assert not det.available and "klasik" in det.message_tr


def test_decode_yolo_output_scales_and_nms():
    # (1, 5, N): cx, cy, w, h, skor — 640 girişte; iki örtüşen kutu + bir düşük skor
    out = np.zeros((1, 5, 20), np.float32)      # gerçek modellerde N = 8400
    out[0, :, 0] = [320, 320, 100, 100, 0.9]
    out[0, :, 1] = [322, 318, 100, 100, 0.8]
    out[0, :, 2] = [100, 100, 20, 20, 0.1]
    dets = decode_yolo_output(out, 640, 1280, 720)
    assert len(dets) == 1
    d = dets[0]
    assert d.score == np.float32(0.9).item()
    assert abs(d.x - (320 - 50) * 2) < 1e-3 and abs(d.y - (320 - 50) * 720 / 640) < 1e-3
    assert abs(d.w - 200) < 1e-3


def test_decode_yolo_output_empty():
    out = np.zeros((1, 5, 10), np.float32)
    assert decode_yolo_output(out, 640, 640, 640) == []


def test_save_yolo_sample(tmp_path):
    img = np.zeros((200, 400, 3), np.uint8)
    ip, lp = save_yolo_sample(tmp_path / "ds", img, [[100, 50, 100, 100], [390, 190, 50, 50]], "örnek_1")
    assert ip.exists() and ip.parent.name == "images"
    lines = lp.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "0 0.375000 0.500000 0.250000 0.500000"
    assert len(lines) == 2           # ikinci kutu kenarda kırpılır
    assert (tmp_path / "ds" / "data.yaml").exists()
