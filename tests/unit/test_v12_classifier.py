"""Aşama 5.4: sınıflandırıcı eğitim / karşılaştırma altyapısı.

Küçük SENTETİK doku yamaları ve rastgele başlangıçlı ağlarla yalnızca altyapının çalıştığı test edilir
(eğitim döngüsü, checkpoint, ONNX dışa aktarım, çalışma zamanı uyumu, veri bölme kuralları).
Doğruluk iddiası yoktur.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from dataset_tools.manifest import IMAGE_COLUMNS, write_rows  # noqa: E402
from training.classifier import (  # noqa: E402
    DataSplit,
    Item,
    build_model,
    compare_architectures,
    items_from_dataset,
    predict_items,
    train_classifier,
)
from training.config import TrainConfig  # noqa: E402
from training.registry import ModelRegistry, RegistryError  # noqa: E402

CLASSES = ["PARALLEL_AXIAL", "PARALLEL_RING", "BRAIDED"]


def _patch(label: str, rng: np.random.Generator, size: int = 64) -> np.ndarray:
    period = rng.uniform(6, 10)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    ph = rng.uniform(0, 2 * np.pi)
    if label == "PARALLEL_AXIAL":
        f = np.sin(2 * np.pi * y / period + ph)
    elif label == "PARALLEL_RING":
        f = np.sin(2 * np.pi * x / period + ph)
    else:
        f = np.sin(2 * np.pi * (x + y) / period + ph) * np.sin(2 * np.pi * (x - y) / period)
    g = (128 + 90 * f + rng.normal(0, 8, f.shape)).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _items(n_per: int, seed: int, source: str = "SENTETIK") -> list[Item]:
    rng = np.random.default_rng(seed)
    return [Item(_patch(c, rng), c, source, f"S{seed}-{c}-{i}") for c in CLASSES for i in range(n_per)]


def _cfg(arch: str = "mobilenet_v3_small", **kw) -> TrainConfig:
    base = dict(task="winding_cls", architecture=arch, epochs=3, batch_size=8, imgsz=64, learning_rate=3e-3,
                early_stopping_patience=0, device="cpu", augmentation_policy="winding_cls")
    base.update(kw)
    return TrainConfig(**base)


def test_train_export_and_runtime_compatibility(tmp_path):
    data = DataSplit(_items(8, 1), _items(3, 2), CLASSES)
    res = train_classifier(_cfg(), data, tmp_path / "run", pretrained=False, val=_items(3, 3))
    h = res.history
    assert h.completed and len(h.epochs) == 3 and h.best_epoch is not None
    assert h.epochs[-1]["train_loss"] < h.epochs[0]["train_loss"]          # öğrenme oluyor (doğruluk iddiası değil)
    assert (tmp_path / "run" / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "run" / "history.json").exists() and (tmp_path / "run" / "config.json").exists()
    assert res.report["n"] == 9 and len(res.report["confusion_matrix"]) == 3
    assert res.onnx_path is not None and res.onnx_path.exists() and res.cpu_latency_ms is not None
    s = res.summary()
    assert s["pretrained"].startswith("yok") and s["n_params"] > 0

    # ONNX çıktısı (normalizasyon + softmax grafikte) torch modeliyle aynı olmalı
    model = build_model("mobilenet_v3_small", 3)
    model.load_state_dict(torch.load(tmp_path / "run" / "checkpoints" / "best.pt", weights_only=True))
    p_torch = predict_items(model, data.test, 64, "cpu")
    import onnxruntime as ort

    from training.classifier import to_tensor_batch
    sess = ort.InferenceSession(str(res.onnx_path), providers=["CPUExecutionProvider"])
    x = to_tensor_batch([it.image for it in data.test], 64)
    p_onnx = sess.run(None, {"images": x})[0]
    assert np.allclose(p_onnx.sum(1), 1, atol=1e-4)
    assert np.allclose(p_onnx, p_torch, atol=1e-4)

    # Kayıt → çalışma zamanı: mevcut YoloWindingClassifier aynı ONNX'i yükleyip sınıflandırabilmeli
    reg = ModelRegistry(tmp_path / "models")
    mv = reg.create("winding_cls", "mobilenet_v3_small", classes=CLASSES, imgsz=64,
                    training_data="test: sentetik doku")
    mv = reg.finish_training(mv, res.onnx_path, res.report,
                             {"train_sources": {"SENTETIK": 24}, "test_sources": {"SENTETIK": 9}, "n_test": 9,
                              "qc_ok": True, "split": "numune+oturum"})
    with pytest.raises(RegistryError):
        reg.promote_validated(mv, "sentetik test")                           # sentetik test → doğrulanamaz
    dst = reg.export_for_runtime(mv, tmp_path / "rt" / "yolo_winding_cls.onnx")
    from ai.yolo_runtime import YoloWindingClassifier

    clf = YoloWindingClassifier(dst, prefer="cpu")
    assert clf.available, clf.message_tr
    lab, sc, top = clf.classify_patch(data.test[0].image)
    assert lab in CLASSES and 0 <= sc <= 1 and len(top) == 3
    assert json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))["status"] == "ADAY"


def test_compare_architectures(tmp_path):
    data = DataSplit(_items(4, 5), _items(2, 6), CLASSES)
    rows = compare_architectures(_cfg(epochs=1), data, tmp_path / "cmp", archs=("resnet18", "mobilenet_v3_small"))
    assert [r["arch"] for r in rows] == ["resnet18", "mobilenet_v3_small"]
    assert rows[0]["n_params"] > rows[1]["n_params"]
    meta = json.loads((tmp_path / "cmp" / "karsilastirma.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 0 and len(meta["results"]) == 2 and "uyari" in meta


def test_items_from_dataset_rules(tmp_path):
    root = tmp_path / "ds"
    rows = [
        {"dosya": "raw/a.png", "numune_id": "N1", "kaynak": "GERCEK", "gorev": "winding_cls", "etiket": "BRAIDED"},
        {"dosya": "raw/b.png", "numune_id": "N2", "kaynak": "GERCEK", "gorev": "winding_cls", "etiket": "SPIRAL"},
        {"dosya": "syn/c.png", "numune_id": "N2", "kaynak": "SENTETIK", "gorev": "winding_cls", "etiket": "SPIRAL"},
        {"dosya": "syn/d.png", "numune_id": "", "kaynak": "SENTETIK", "gorev": "winding_cls", "etiket": "BRAIDED"},
        {"dosya": "ext/e.png", "numune_id": "", "kaynak": "HARICI", "gorev": "winding_cls", "etiket": "BRAIDED",
         "kaynak_url": "https://example.org/set"},
        {"dosya": "raw/f.png", "numune_id": "N3", "kaynak": "GERCEK", "gorev": "cable_seg", "etiket": "x"},
        {"dosya": "raw/g.png", "numune_id": "N9", "kaynak": "GERCEK", "gorev": "winding_cls", "etiket": "BRAIDED"},
    ]
    write_rows(root / "metadata" / "images.csv", rows, IMAGE_COLUMNS)
    write_rows(root / "metadata" / "split.csv", [{"numune_id": "N1", "bolum": "egitim"},
                                                  {"numune_id": "N2", "bolum": "test"}], ("numune_id", "bolum"))
    classes = ["SPIRAL", "BRAIDED"]
    d = items_from_dataset(root, _cfg(), classes)
    assert d.summary["test_sources"] == {"GERCEK": 1}                     # sentetik test bölümüne girmez
    assert d.summary["train_sources"] == {"GERCEK": 1, "SENTETIK": 1}
    assert d.summary["dropped"]["sentetik_test"] == 1 and d.summary["dropped"]["harici_izinsiz"] == 1
    assert d.summary["dropped"]["bolmede_yok"] == 1
    d2 = items_from_dataset(root, _cfg(external_sources=["https://example.org/"],
                                       include_synthetic_in_train=False), classes)
    assert d2.summary["train_sources"] == {"GERCEK": 1, "HARICI": 1}
    with pytest.raises(ValueError):
        items_from_dataset(tmp_path / "bos", _cfg(), classes)


def test_train_classifier_cli(tmp_path):
    from tools.train_classifier import main

    root = tmp_path / "ds"
    (root / "raw").mkdir(parents=True)
    rng = np.random.default_rng(9)
    rows, split = [], []
    for c in ("PARALLEL_AXIAL", "BRAIDED"):
        for i in range(6):
            f = f"raw/{c}_{i}.png"
            cv2.imwrite(str(root / f), _patch(c, rng))
            sid = f"N-{c}-{i}"
            rows.append({"dosya": f, "numune_id": sid, "kaynak": "GERCEK", "gorev": "winding_cls", "etiket": c})
            split.append({"numune_id": sid, "bolum": "test" if i < 2 else "egitim"})
    write_rows(root / "metadata" / "images.csv", rows, IMAGE_COLUMNS)
    write_rows(root / "metadata" / "split.csv", split, ("numune_id", "bolum"))
    rc = main([str(root), "--mimari", "mobilenet_v3_small", "--epoch", "1", "--imgsz", "32", "--batch", "4",
               "--cihaz", "cpu", "--cikti", str(tmp_path / "out"), "--kaydet", str(tmp_path / "kayit")])
    assert rc == 0
    meta = json.loads(next((tmp_path / "kayit" / "winding_cls").glob("v*/meta.json")).read_text(encoding="utf-8"))
    assert meta["status"] == "ADAY" and meta["data"]["test_sources"] == {"GERCEK": 4}
    assert meta["data"]["qc_ok"] is False                                    # QC raporu yok → doğrulanamaz
