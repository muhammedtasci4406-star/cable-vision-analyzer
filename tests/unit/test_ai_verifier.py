"""AI nesne doğrulayıcı: sentetik sahneler, öznitelikler, MLP, kayıt/yükleme, dedektör entegrasyonu."""

import numpy as np
import pytest

from ai.synthetic_scenes import random_scene
from ai.verifier import (
    BUILTIN_MODEL,
    FEATURE_NAMES,
    VerifierModel,
    build_synthetic_dataset,
    candidates_with_features,
    classification_metrics,
    label_candidates,
    load_active_model,
    train_mlp,
)
from image_processing.round_detector import detect_round_objects


def test_synthetic_scene_is_deterministic_and_in_bounds():
    a, ga = random_scene(7)
    b, gb = random_scene(7)
    assert a.shape == (480, 640) and a.dtype == np.uint8
    assert np.array_equal(a, b) and ga == gb
    for g in ga:
        assert g.r >= 18 and g.r < g.cx < 640 - g.r and g.r < g.cy < 480 - g.r


def test_features_shape_and_finite():
    img, _ = random_scene(3)
    pairs = candidates_with_features(img)
    assert pairs
    X = np.stack([p[1] for p in pairs])
    assert X.shape[1] == len(FEATURE_NAMES)
    assert np.isfinite(X).all()


def test_label_candidates_matches_center_and_radius():
    img, gts = random_scene(11)
    while not gts:
        img, gts = random_scene(12)
    objs = [p[0] for p in candidates_with_features(img)]
    y = label_candidates(objs, [(g.cx, g.cy, g.r) for g in gts])
    assert len(y) == len(objs) and set(np.unique(y)) <= {0.0, 1.0}
    assert label_candidates(objs, []).sum() == 0


def test_train_save_load_roundtrip(tmp_path):
    X, Y, _ = build_synthetic_dataset(range(40))
    m = train_mlp(X, Y, epochs=60, meta={"source": "test"})
    p = m.predict(X)
    assert p.shape == (len(Y),) and ((0 <= p) & (p <= 1)).all()
    assert classification_metrics(p, Y)["auc"] > 0.8
    path = m.save(tmp_path / "m.npz")
    m2 = VerifierModel.load(path)
    assert np.allclose(m2.predict(X), p)
    assert m2.meta["source"] == "test" and tuple(m2.meta["features"]) == FEATURE_NAMES


def test_load_rejects_incompatible_features(tmp_path):
    X, Y, _ = build_synthetic_dataset(range(15))
    m = train_mlp(X, Y, epochs=5)
    m.meta["features"] = ["eski"]
    m.save(tmp_path / "eski.npz")
    with pytest.raises(ValueError):
        VerifierModel.load(tmp_path / "eski.npz")


def test_builtin_model_ships_with_report():
    assert BUILTIN_MODEL.exists()
    m, text = load_active_model("/olmayan/yol/model.npz")
    assert m is not None and "yerleşik" in text
    rep = m.meta["report"]
    sl = rep["synthetic"]["scene_level"]
    # AI, sahne düzeyinde yanlış nesneleri azaltır ama duyarlılığı belirgin düşürmez
    assert sl["klasik+AI"]["precision"] > sl["klasik"]["precision"]
    assert sl["klasik+AI"]["recall"] >= sl["klasik"]["recall"] - 0.05


def test_verifier_filters_distractors_but_never_changes_diameter():
    m, _ = load_active_model("/olmayan/yol/model.npz")
    removed = 0
    for sd in range(2_000_000, 2_000_025):
        img, _ = random_scene(sd)
        base = detect_round_objects(img)
        ai = detect_round_objects(img, verifier=m, verifier_threshold=0.5)
        removed += len(base) - len(ai)
        # AI hangi adayın kalacağını seçer; çap o adayın klasik kenar ölçümünden aynen gelir
        cand_d = {round(o.outer.major, 3) for o, _ in candidates_with_features(img)}
        for o in ai:
            assert o.ai_score is not None and o.ai_score >= 0.5
            assert round(o.outer_d.value or 0, 3) in cand_d
    assert removed > 0


def test_real_ring_still_found_with_verifier():
    import cv2

    from ai.training import REAL_RING

    m, _ = load_active_model("/olmayan/yol/model.npz")
    gray = cv2.imread(str(REAL_RING), cv2.IMREAD_GRAYSCALE)
    ai = detect_round_objects(gray, verifier=m)
    assert ai and ai[0].ai_score > 0.9
