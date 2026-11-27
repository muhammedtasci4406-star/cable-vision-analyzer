"""Kullanıcı veri seti, etiketleme yardımcıları ve numune düzeyinde eğitim/değerlendirme."""

import json

import cv2
import numpy as np

from ai.synthetic_scenes import random_scene
from ai.training import (
    dataset_summary,
    load_user_dataset,
    propose_labels,
    save_labeled_sample,
    split_groups,
    train_and_evaluate,
)
from ai.verifier import VerifierModel, label_candidates


def _make_dataset(folder, n_samples=4, per_sample=2, with_ids=True):
    sd = 3_000_000
    for s in range(n_samples):
        k = 0
        while k < per_sample:
            img, gts = random_scene(sd)
            sd += 1
            if not gts:
                continue
            props = propose_labels(img)
            # "kullanıcı" gerçek nesneleri işaretler (sentetik gerçek değerden)
            from image_processing.round_detector import detect_round_objects

            objs = detect_round_objects(img, max_objects=12)
            y = label_candidates(objs, [(g.cx, g.cy, g.r) for g in gts])
            acc = [p["bbox_xywh"] for p, v in zip(props, y) if v]
            rej = [p["bbox_xywh"] for p, v in zip(props, y) if not v]
            save_labeled_sample(folder, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), acc, rej, f"n{s}_{k}",
                                sample_id=f"N{s}" if with_ids else None, session="S1")
            k += 1


def test_save_labeled_sample_and_summary(tmp_path):
    img = np.full((120, 160, 3), 200, np.uint8)
    save_labeled_sample(tmp_path, img, [[10, 10, 40, 40]], [[80, 20, 30, 30]], "a", sample_id="N1", session="S2")
    meta = json.loads((tmp_path / "labels" / "a.json").read_text(encoding="utf-8"))
    assert meta["sample_id"] == "N1" and meta["rejected"] == [[80.0, 20.0, 30.0, 30.0]]
    line = (tmp_path / "labels" / "a.txt").read_text(encoding="utf-8").split()
    assert line[0] == "0" and abs(float(line[1]) - 30 / 160) < 1e-6
    save_labeled_sample(tmp_path, img, [], [], "b")
    s = dataset_summary(tmp_path)
    assert s == {"images": 2, "objects": 1, "samples": 1, "images_without_sample": 1}
    assert dataset_summary(tmp_path / "yok")["images"] == 0


def test_split_groups_keeps_samples_together():
    g = np.array(["A"] * 5 + ["B"] * 3 + ["C"] * 4 + ["D"] * 2)
    m = split_groups(g, 0.5, seed=1)
    for name in "ABCD":
        assert len(set(m[g == name].tolist())) == 1
    assert 0 < m.sum() < len(g)


def test_train_with_user_data_reports_sample_level_test(tmp_path):
    _make_dataset(tmp_path / "ds")
    X, Y, G, n = load_user_dataset(tmp_path / "ds")
    assert n == 8 and len(set(G.tolist())) == 4 and Y.sum() > 0
    rep = train_and_evaluate(tmp_path / "model.npz", tmp_path / "ds", use_cache=True, scene_eval=0)
    u = rep["user"]
    assert u["groups"] == 4 and u["train_groups"] + u["test_groups"] == 4 and u["test_groups"] >= 1
    assert u["test_metrics"] is not None and "warning" not in u
    m = VerifierModel.load(tmp_path / "model.npz")
    assert m.meta["source"] == "sentetik+kullanıcı" and m.meta["report"]["user"]["groups"] == 4
    assert rep["real_ring"]["ai_found"] >= 1


def test_leakage_warning_without_sample_ids(tmp_path):
    _make_dataset(tmp_path / "ds", n_samples=2, per_sample=1, with_ids=False)
    rep = train_and_evaluate(tmp_path / "model.npz", tmp_path / "ds", use_cache=True, scene_eval=0)
    assert "sızıntı" in rep["user"]["warning"]
