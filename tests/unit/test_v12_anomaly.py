"""Aşama 5.5: PatchCore-lite. SENTETİK doku görüntüleriyle yalnızca mekanizma test edilir."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ai.anomaly import (
    HandcraftedExtractor,
    PatchCoreLite,
    draw_anomaly_overlay,
    greedy_coreset,
    nn_distance,
)
from core.status import MeasurementStatus

S = 256


def _texture(rng: np.random.Generator) -> np.ndarray:
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)
    per = rng.uniform(11, 13)
    ang = np.radians(rng.uniform(28, 32))
    ph = rng.uniform(0, 2 * np.pi)
    f = np.sin(2 * np.pi * (x * np.cos(ang) + y * np.sin(ang)) / per + ph)
    g = 120 + 70 * f + rng.normal(0, 6, f.shape) + rng.uniform(-10, 10)
    return cv2.cvtColor(g.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _with_defect(rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    img = _texture(rng)
    x0, y0 = 150, 60
    cv2.ellipse(img, (x0, y0), (22, 14), 0, 0, 360, (235, 235, 235), -1)       # parlak leke / kabarcık benzeri
    return img, (x0 - 22, y0 - 14, 44, 28)


def test_coreset_and_nn():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 8)).astype(np.float32)
    idx = greedy_coreset(x, 50)
    assert len(set(idx.tolist())) == 50
    d = nn_distance(x[:10], x)
    assert np.allclose(d, 0, atol=5e-3)          # float32 ||a||²−2ab+||b||² yuvarlaması
    assert greedy_coreset(x, 600).shape[0] == 500


def test_patchcore_handcrafted_localizes_synthetic_defect(tmp_path):
    rng = np.random.default_rng(1)
    train = [_texture(rng) for _ in range(12)]
    val = [_texture(rng) for _ in range(6)]
    test_normal = [_texture(rng) for _ in range(6)]
    model = PatchCoreLite(HandcraftedExtractor(imgsz=S), coreset_ratio=0.2).fit(train, {"SENTETIK": 12})
    r0 = model.predict(test_normal[0])
    assert r0.is_anomalous is None and r0.threshold is None              # eşik yok → karar yok
    thr = model.calibrate_threshold(val)
    assert thr > 0
    normal_flags = [model.predict(im).is_anomalous for im in test_normal]
    defect, (bx, by, bw, bh) = _with_defect(rng)
    r = model.predict(defect)
    assert r.is_anomalous is True and r.image_score > thr
    assert sum(normal_flags) <= 1                                        # sentetik normallerde en çok 1 yanlış alarm
    # Isı haritası tepesi kusurun içinde ya da hemen yanında
    py, px = np.unravel_index(int(np.argmax(r.heatmap)), r.heatmap.shape)
    assert bx - 16 <= px <= bx + bw + 16 and by - 16 <= py <= by + bh + 16
    assert r.regions and all(d["label"] == "anormal bölge" for d in r.as_dict()["regions"])
    assert r.status is MeasurementStatus.LOW_CONFIDENCE
    assert draw_anomaly_overlay(defect, r).shape == defect.shape

    # Kayıt / yükleme aynı skoru verir
    model.save(tmp_path / "pc")
    m2 = PatchCoreLite.load(tmp_path / "pc", HandcraftedExtractor(imgsz=S))
    assert m2.threshold == pytest.approx(thr)
    assert m2.image_score(defect) == pytest.approx(r.image_score, rel=1e-5)
    with pytest.raises(ValueError):
        PatchCoreLite.load(tmp_path / "pc", HandcraftedExtractor(imgsz=128))


def test_patchcore_requires_fit_and_data():
    m = PatchCoreLite(HandcraftedExtractor(imgsz=64))
    with pytest.raises(RuntimeError):
        m.predict(np.zeros((64, 64, 3), np.uint8))
    with pytest.raises(ValueError):
        m.fit([np.zeros((64, 64, 3), np.uint8)])


def test_torchvision_extractor_random_init_runs():
    pytest.importorskip("torchvision")
    from ai.anomaly import TorchvisionExtractor

    ex = TorchvisionExtractor("resnet18", pretrained=False, imgsz=128, device="cpu")
    rng = np.random.default_rng(2)
    f = ex([_texture(rng), _texture(rng)])
    assert f.shape[0] == 2 and f.shape[1] == f.shape[2] == 16 and f.shape[3] == 128 + 256
    m = PatchCoreLite(ex, coreset_ratio=0.1).fit([_texture(rng) for _ in range(3)])
    r = m.predict(_texture(rng))
    assert any("rastgele" in n for n in r.notes)
