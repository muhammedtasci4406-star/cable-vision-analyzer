"""v0.9: pakette gelen öğrenilmiş aday önerici (ONNX) ve uygulama içi yeniden eğitim."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import ai.learned_detector as ld
from ai.round_detector_net import INPUT_SIZE, match_counts, synthetic_sample



def test_builtin_model_ships_with_metadata():
    assert ld.BUILTIN_MODEL_PATH.exists(), "yerleşik dedektör pakette olmalı"
    meta = json.loads(ld.BUILTIN_MODEL_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["input_size"] == INPUT_SIZE
    assert meta["training_data"] == "yalnızca sentetik"
    assert ld.BUILTIN_MODEL_PATH.with_suffix(".pt").exists()     # yeniden eğitimin başlangıcı


def test_default_detector_loads_builtin_and_says_synthetic(monkeypatch, tmp_path):
    monkeypatch.setattr(ld, "DEFAULT_MODEL_PATH", tmp_path / "yok.onnx")
    det = ld.LearnedRoundDetector()
    assert det.available
    assert det.model_path == ld.BUILTIN_MODEL_PATH
    assert det.input_size == INPUT_SIZE
    assert "yalnızca sentetik" in det.message_tr and "Gerçek görüntüyle eğitilmedi" in det.message_tr


def test_user_model_takes_precedence(monkeypatch, tmp_path):
    user = tmp_path / "round_detector.onnx"
    user.write_bytes(ld.BUILTIN_MODEL_PATH.read_bytes())
    user.with_suffix(".json").write_text(json.dumps({"input_size": INPUT_SIZE, "training_data": "sentetik + kullanıcı"}),
                                         encoding="utf-8")
    monkeypatch.setattr(ld, "DEFAULT_MODEL_PATH", user)
    det = ld.LearnedRoundDetector()
    assert det.model_path == user and det.available
    assert "Gerçek görüntüyle eğitilmedi" not in det.message_tr


def test_raw_output_shape_is_yolo_like(monkeypatch, tmp_path):
    det = ld.LearnedRoundDetector(ld.BUILTIN_MODEL_PATH)
    blob = cv2.dnn.blobFromImage(np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.uint8), 1 / 255.0,
                                 (INPUT_SIZE, INPUT_SIZE), swapRB=True)
    det._net.setInput(blob)
    out = det._net.forward()
    assert out.shape[0] == 1 and out.shape[1] == 5 and out.shape[2] > 1000


def test_builtin_detects_unseen_synthetic_scenes():
    det = ld.LearnedRoundDetector(ld.BUILTIN_MODEL_PATH)
    tp = fp = fn = 0
    for s in range(20):                       # eğitim tohumları 10 000 000'dan başlar: bunlar görülmedi
        img, boxes = synthetic_sample(s)
        a, b, c = match_counts([[d.x, d.y, d.w, d.h, d.score] for d in det.detect(img)], boxes)
        tp, fp, fn = tp + a, fp + b, fn + c
    assert tp / max(1, tp + fn) >= 0.7, (tp, fp, fn)
    assert tp / max(1, tp + fp) >= 0.6, (tp, fp, fn)


def test_detector_candidates_feed_tracker():
    det = ld.LearnedRoundDetector(ld.BUILTIN_MODEL_PATH)
    img = np.full((480, 640, 3), 200, np.uint8)
    cv2.circle(img, (320, 240), 90, (40, 40, 40), -1, cv2.LINE_AA)
    cands = det.candidates(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert cands and all(c.source == "AI" for c in cands)
    best = max(cands, key=lambda c: c.score)
    assert abs(best.cx - 320) < 20 and abs(best.cy - 240) < 20 and 60 < best.r < 120


def test_tiny_training_writes_onnx_and_report(tmp_path):
    pytest.importorskip("torch")
    from ai.round_detector_net import train
    from ai.training import save_labeled_sample

    ds = tmp_path / "ds"
    for i in range(3):
        img, boxes = synthetic_sample(500 + i)
        save_labeled_sample(ds, img, boxes, [], f"k{i}")
    out = tmp_path / "models" / "round_detector.onnx"
    msgs = []
    meta = train(out, ds, steps=3, batch=4, workers=0, eval_scenes=3, progress=msgs.append,
                 init_from=ld.BUILTIN_MODEL_PATH.with_suffix(".pt"))
    assert out.exists() and out.with_suffix(".json").exists() and out.with_suffix(".pt").exists()
    assert meta["training_data"] == "sentetik + kullanıcı" and meta["real_images"] == 3
    assert ld.LearnedRoundDetector(out).available
    assert any("Başlangıç ağırlıkları" in m for m in msgs)
