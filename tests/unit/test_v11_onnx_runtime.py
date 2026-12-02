"""v0.11 P0: ONNX sağlayıcı seçimi (CUDA→CPU) ve sınıf meta koruması."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from ai import yolo_runtime as yr


def test_select_providers_cpu_fallback_and_env(monkeypatch):
    monkeypatch.delenv("CVA_ONNX_DEVICE", raising=False)
    assert yr.select_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    both = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert yr.select_providers(both) == both
    assert yr.select_providers(both, "cpu") == ["CPUExecutionProvider"]
    assert yr.select_providers(["CPUExecutionProvider"], "cuda") == ["CPUExecutionProvider"]
    monkeypatch.setenv("CVA_ONNX_DEVICE", "cpu")
    assert yr.select_providers(both) == ["CPUExecutionProvider"]


def test_builtin_classifier_reports_engine_and_device():
    clf = yr.YoloWindingClassifier()
    assert clf.available
    assert clf.classes == clf.meta["classes"]
    assert clf._m.device in ("CPU", "CUDA")
    out = clf.classify_patch(np.full((224, 224, 3), 128, np.uint8))
    assert out is not None and out[0] in clf.classes


def test_model_without_meta_is_refused(tmp_path):
    _, builtin = yr.model_paths(yr.CLS_NAME)
    p = tmp_path / "yolo_winding_cls.onnx"
    shutil.copy(builtin, p)                           # .json kopyalanmadı
    clf = yr.YoloWindingClassifier(model_path=p)
    assert not clf.available
    assert "classes" in clf.message_tr or ".json" in clf.message_tr
    seg = yr.YoloCableSegmenter(model_path=p)
    assert not seg.available


def test_class_count_mismatch_raises(tmp_path):
    _, builtin = yr.model_paths(yr.CLS_NAME)
    p = tmp_path / "m.onnx"
    shutil.copy(builtin, p)
    p.with_suffix(".json").write_text('{"classes": ["A", "B"], "imgsz": 224}', encoding="utf-8")
    clf = yr.YoloWindingClassifier(model_path=p)
    assert clf.available
    with pytest.raises(yr.ModelMetaError):
        clf.classify_patch(np.zeros((64, 64, 3), np.uint8))
