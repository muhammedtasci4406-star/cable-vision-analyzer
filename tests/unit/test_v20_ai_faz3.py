"""CVA 1.0 Faz 3: çalıştırma katmanı ayrımı, profil başına model atama, model kartları.

Yerleşik modeller YALNIZCA sentetik veriyle eğitildi; burada başarım değil, doğru model seçimi ve doğru
etiketleme (EĞİTİLMEDİ / yalnız sentetik) denetlenir.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import ai.assignment as asg
import ai.yolo_runtime as yr
from ai.assignment import AssignmentError, ModelAssignment
from ai.model_card import runtime_cards


@pytest.fixture(autouse=True)
def _reset_assignment(monkeypatch):
    monkeypatch.setattr(yr, "_SEG", None)
    monkeypatch.setattr(yr, "_CLS", None)
    asg.set_active(ModelAssignment())
    yield
    asg.set_active(ModelAssignment())


def test_runtime_layers_keep_old_names():
    from ai import onnx_backend, yolo_postprocess

    assert yr._OnnxModel is onnx_backend.OnnxModel and yr.select_providers is onnx_backend.select_providers
    assert yr.decode_seg is yolo_postprocess.decode_seg and yr.SegDetection is yolo_postprocess.SegDetection
    assert yr.letterbox is onnx_backend.letterbox


def test_assignment_validation_and_roundtrip(tmp_path):
    a = ModelAssignment()
    assert a.source("KESIT", "seg") == "otomatik" and a.onnx_device is None
    with pytest.raises(AssignmentError):
        ModelAssignment(device="tpu")
    with pytest.raises(AssignmentError):
        ModelAssignment(sources={"KESIT": {"winding_cls": "yerlesik"}})     # kesitte sargı modeli yok
    with pytest.raises(AssignmentError):
        ModelAssignment(sources={"DIS_YUZEY": {"seg": "buyulu"}})
    b = ModelAssignment(device="cpu", sources={"DIS_YUZEY": {"winding_cls": "kapali"}})
    p = b.save(tmp_path / "model_atama.json")
    back = ModelAssignment.load(p)
    assert back.as_dict() == b.as_dict() and back.onnx_device == "cpu"
    assert back.source("KESIT", "seg") == "otomatik"                        # eksik görev varsayılanla dolar
    assert ModelAssignment.load(tmp_path / "yok.json").as_dict() == ModelAssignment().as_dict()
    (tmp_path / "bozuk.json").write_text("{", encoding="utf-8")
    with pytest.raises(AssignmentError):                                     # sessizce varsayılana dönülmez
        ModelAssignment.load(tmp_path / "bozuk.json")


def test_resolve_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(yr, "USER_DIR", tmp_path)
    user, builtin = yr.model_paths(yr.SEG_NAME)
    a = ModelAssignment(sources={"KESIT": {"seg": "kullanici"}, "DIS_YUZEY": {"seg": "otomatik"}})
    assert a.resolve("KESIT", "seg") == user and not user.exists()          # kullanıcı modeli yok: yerleşiğe düşmez
    assert a.resolve("DIS_YUZEY", "seg") == builtin
    user.write_bytes(b"x")
    assert a.resolve("DIS_YUZEY", "seg") == user                             # otomatik: kullanıcı modeli öncelikli
    assert replace(a, sources={"KESIT": {"seg": "kapali"}}).resolve("KESIT", "seg") is None


@pytest.mark.skipif(not yr.model_paths(yr.SEG_NAME)[1].exists(), reason="yerleşik YOLO seg modeli yok")
def test_segmenter_follows_profile_assignment(monkeypatch, tmp_path):
    monkeypatch.setattr(yr, "USER_DIR", tmp_path)
    seg = yr.get_cable_segmenter(profile="DIS_YUZEY")
    assert seg.available and seg is yr.get_cable_segmenter(profile="KESIT")   # aynı dosya → aynı örnek
    asg.set_active(ModelAssignment(sources={"KESIT": {"seg": "kapali", "round_detector": "kapali"}}))
    off = yr.get_cable_segmenter(profile="KESIT")
    assert not off.available and "kapalı" in off.message_tr
    assert yr.get_cable_segmenter(profile="DIS_YUZEY").available
    prop = yr.CombinedProposer()
    assert not prop.available and prop.legacy is None
    asg.set_active(ModelAssignment(sources={"KESIT": {"seg": "kullanici"}}))
    assert not yr.get_cable_segmenter(profile="KESIT").available             # kullanıcı modeli yok
    asg.set_active(ModelAssignment(device="cpu"))
    assert yr.get_cable_segmenter(profile="KESIT").device == "CPU"


@pytest.mark.skipif(not yr.model_paths(yr.SEG_NAME)[1].exists(), reason="yerleşik YOLO seg modeli yok")
def test_profile_class_split_on_synthetic_frames():
    from simulation.cable_model import PRESETS
    from simulation.runner import capture_frame, prepare_camera
    from simulation.virtual_camera import VirtualCamera

    seg = yr.get_cable_segmenter(profile="KESIT")
    spec = PRESETS["3 damarlı kablo uç kesiti Ø9,8 mm"]
    f, _, _ = capture_frame(spec, prepare_camera(spec, VirtualCamera()), 11)
    every = seg.detect(f, with_masks=False)
    only_end = seg.detect(f, with_masks=False, classes=asg.PROFILES["KESIT"].seg_classes)
    assert only_end and all(d.class_name in ("kablo_uc", "damar") for d in only_end)
    assert len(only_end) <= len(every) and seg.last_ms is not None and seg.last_ms > 0
    cands = seg.candidates(f[..., 0] if f.ndim == 3 else f)
    assert cands and all(c.source == "YOLO" for c in cands)


def test_model_cards_label_training_data_honestly(monkeypatch, tmp_path):
    monkeypatch.setattr(yr, "USER_DIR", tmp_path)
    cards = {c.key: c for c in runtime_cards()}
    for key in ("family_cls", "defect_type"):
        assert cards[key].status == "EGITILMEDI" and not cards[key].usable and cards[key].path is None
    if yr.model_paths(yr.SEG_NAME)[1].exists():
        s = cards["seg"]
        assert s.status == "ADAY_SENTETIK" and s.training_data == "SENTETIK" and s.n_real_train == 0
        assert s.metrics_scope == "sentetik doğrulama" and "AGPL" in s.license
        txt = s.text_tr()
        assert "gerçek kamera başarımı DEĞİLDİR" in txt and "mm" in txt
    # kapalı görev "model yok" kartı alır
    cards2 = {c.key: c for c in runtime_cards(ModelAssignment(
        sources={"DIS_YUZEY": {"winding_cls": "kapali"}}))}
    assert cards2["winding_cls"].status == "YOK"


def test_user_model_card_from_registry_meta(monkeypatch, tmp_path):
    """Model kaydından verilen kullanıcı modeli: gerçek veri sayısı ve DOGRULANDI durumu meta'dan okunur."""
    monkeypatch.setattr(yr, "USER_DIR", tmp_path)
    user, _ = yr.model_paths(yr.CLS_NAME)
    user.write_bytes(b"onnx-degil")
    meta = {"architecture": "yolo11n-cls", "classes": ["PLAIN", "SPIRAL"], "status": "ADAY",
            "data": {"train_sources": {"GERCEK": 40, "SENTETIK": 400}}, "registry_version": "winding_cls/v002",
            "warning": "Model gerçek, ayrılmış test verisiyle doğrulanmadı (durum ADAY)."}
    user.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    c = {c.key: c for c in runtime_cards()}["winding_cls"]
    assert c.status == "ADAY" and c.training_data == "KARISIK" and c.n_real_train == 40
    assert c.registry_version == "winding_cls/v002" and any("doğrulanmadı" in n for n in c.notes)
    meta.update(status="DOGRULANDI", metrics_real_test={"top1": 0.91})
    user.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    c = {c.key: c for c in runtime_cards()}["winding_cls"]
    assert c.status == "DOGRULANDI" and c.metrics_scope == "gerçek test"


def test_validated_status_needs_registry(monkeypatch, tmp_path):
    monkeypatch.setattr(yr, "USER_DIR", tmp_path)
    user, _ = yr.model_paths(yr.CLS_NAME)
    user.write_bytes(b"x")
    user.with_suffix(".json").write_text(json.dumps({"classes": ["A"], "status": "DOGRULANDI",
                                                     "training_data": "gerçek"}), encoding="utf-8")
    c = {c.key: c for c in runtime_cards()}["winding_cls"]
    assert c.status == "ADAY"                       # model kaydı olmadan "doğrulandı" denmez
