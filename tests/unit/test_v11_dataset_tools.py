"""v0.11 Aşama 4: veri seti yapısı, manifest, QC, bölme, CVAT/COCO dönüştürme, augmentation."""

from __future__ import annotations

import json
import random

import cv2
import numpy as np
import pytest

from dataset_tools import augment as aug
from dataset_tools.cvat import convert, parse_coco, parse_cvat_xml
from dataset_tools.layout import DIRS, init_layout
from dataset_tools.manifest import IMAGE_COLUMNS, read_rows, register_new_images, write_rows
from dataset_tools.qc import check_yolo_label, dhash, hamming, run_qc
from dataset_tools.split import group_split, merge_by_session, split_records
from dataset_tools.tasks import TASKS, get_task


# ------------------------------------------------------------------ bölme

def _old_split_groups(uniq_groups, frac, seed):          # v0.10 ai.training.split_groups (referans)
    uniq = sorted(set(uniq_groups))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    n_test = int(round(len(uniq) * frac)) if len(uniq) > 1 else 0
    return set(uniq[:n_test])


def _old_split_by_sample(fam_of, frac, seed):            # v0.10 validation.split_by_sample (referans)
    rng = random.Random(seed)
    groups = {}
    for sid, fam in fam_of.items():
        groups.setdefault(fam, []).append(sid)
    train, test = set(), set()
    for _, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = int(round(len(ids) * frac)) if len(ids) > 1 else 0
        test.update(ids[:n])
        train.update(ids[n:])
    return train, test


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_unified_split_reproduces_old_results(seed):
    groups = [f"N{i:03d}" for i in range(23)]
    _, test = group_split(groups, 0.3, seed)
    assert test == _old_split_groups(groups, 0.3, seed)
    fam = {g: ("N2XY" if i % 3 else "NYY") for i, g in enumerate(groups)}
    assert group_split(fam.keys(), 0.4, seed, fam) == _old_split_by_sample(fam, 0.4, seed)


def test_session_merging_keeps_session_together():
    unit = merge_by_session([("A", "O1"), ("B", "O1"), ("C", "O2"), ("D", ""), ("C", "O3"), ("E", "O3")])
    assert unit["A"] == unit["B"] == "A"
    assert unit["C"] == unit["E"] == "C"
    assert unit["D"] == "D"
    rows = [{"numune_id": s, "oturum": o} for s, o in
            [("A", "O1"), ("B", "O1"), ("C", "O2"), ("D", "O4"), ("E", "O5"), ("F", "O6")]]
    for seed in range(20):
        tr, te = split_records(rows, 0.5, seed)
        assert not tr & te and tr | te == set("ABCDEF")
        assert ("A" in te) == ("B" in te)                 # aynı oturum aynı bölümde


def test_split_refuses_rows_without_sample():
    with pytest.raises(ValueError):
        split_records([{"numune_id": "", "oturum": "O1"}])


# ------------------------------------------------------------------ yapı + manifest + QC

def _img(seed, w=640, h=480):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h // 16, w // 16, 3), dtype=np.uint8)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)


def _write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix, img)[1].tofile(str(p))


def test_init_layout_is_idempotent_and_keeps_existing(tmp_path):
    root = tmp_path / "dataset"
    keep = root / "round_objects" / "images" / "eski.png"
    _write(keep, _img(0))
    r1 = init_layout(root)
    assert all((root / d).is_dir() for d in DIRS)
    assert (root / "metadata" / "dataset_info.json").exists()
    (root / "metadata" / "images.csv").write_text("degismedi", encoding="utf-8")
    r2 = init_layout(root)
    assert r2["created"] == [] and len(r1["created"]) > len(DIRS)
    assert keep.exists()
    assert (root / "metadata" / "images.csv").read_text(encoding="utf-8") == "degismedi"


def _dataset(tmp_path):
    root = tmp_path / "dataset"
    init_layout(root)
    for i in range(3):
        _write(root / "raw" / "spiral" / f"s{i}.png", _img(i))
    _write(root / "raw" / "braided" / "b0.png", _img(10))
    _write(root / "raw" / "braided" / "b0_kopya.png", _img(10))          # birebir tekrar
    _write(root / "raw" / "braided" / "kucuk.png", _img(11, 320, 240))   # düşük çözünürlük
    (root / "raw" / "braided" / "bozuk.png").write_bytes(b"bu bir png degil")
    _write(root / "external" / "mvtec" / "x.png", _img(20))
    return root


def test_register_and_qc_finds_all_problem_types(tmp_path):
    root = _dataset(tmp_path)
    r = register_new_images(root)
    assert r["added"] == 8 and r["unreadable"] == ["raw/braided/bozuk.png"]
    rows = read_rows(root / "metadata" / "images.csv")
    by = {x["dosya"]: x for x in rows}
    assert by["raw/spiral/s0.png"]["kaynak"] == "GERCEK"
    assert by["raw/spiral/s0.png"]["etiket"] == "SPIRAL" and by["raw/spiral/s0.png"]["gorev"] == "winding_cls"
    assert by["external/mvtec/x.png"]["kaynak"] == "HARICI"
    assert register_new_images(root)["added"] == 0                      # ikinci kez eklemez
    rep = run_qc(root, min_per_class=2)
    codes = rep.by_code()
    assert codes["BOZUK_GORUNTU"] == 1
    assert codes["TEKRAR_BIREBIR"] == 1
    assert codes["DUSUK_COZUNURLUK"] == 1
    assert codes["NUMUNE_YOK"] == 7                                      # gerçek görüntülerde numune boş
    assert codes["LISANS_YOK"] == 1
    assert codes["BOLME_YOK"] == 1
    assert not rep.ok_for_training
    assert rep.stats["class_distribution"]["winding_cls"]["SPIRAL"] == 3
    # manifestte olmayan dosya
    _write(root / "raw" / "spiral" / "yeni.png", _img(30))
    assert run_qc(root).by_code()["METADATA_YOK"] == 1


def test_qc_leakage_and_synthetic_in_test(tmp_path):
    root = tmp_path / "dataset"
    init_layout(root)
    rows = []
    for i, (sid, ses) in enumerate([("N1", "O1"), ("N2", "O1"), ("N3", "O2")]):
        p = root / "raw" / "spiral" / f"{sid}.png"
        _write(p, _img(100 + i))
        rows.append({"goruntu_id": f"G{i}", "numune_id": sid, "oturum": ses, "dosya": f"raw/spiral/{sid}.png",
                     "kaynak": "GERCEK", "gorev": "winding_cls", "etiket": "SPIRAL"})
    _write(root / "raw" / "spiral" / "N3_tekrar.png", _img(102))         # N3'ün birebir kopyası, başka numune
    rows.append({"goruntu_id": "G9", "numune_id": "N4", "oturum": "O3", "dosya": "raw/spiral/N3_tekrar.png",
                 "kaynak": "GERCEK", "gorev": "winding_cls", "etiket": "SPIRAL"})
    _write(root / "synthetic" / "s.png", _img(200))
    rows.append({"goruntu_id": "G5", "numune_id": "N1", "dosya": "synthetic/s.png", "kaynak": "SENTETIK"})
    write_rows(root / "metadata" / "images.csv", rows, IMAGE_COLUMNS)
    write_rows(root / "metadata" / "split.csv",
               [{"numune_id": "N1", "bolum": "test"}, {"numune_id": "N2", "bolum": "egitim"},
                {"numune_id": "N3", "bolum": "egitim"}, {"numune_id": "N4", "bolum": "test"}],
               ("numune_id", "bolum"))
    codes = run_qc(root, min_per_class=1).by_code()
    assert codes["SIZINTI_OTURUM"] == 1                                  # O1 hem test hem eğitim
    assert codes["SIZINTI_YAKIN_KOPYA"] == 1                             # N3 ↔ N4 aynı görüntü
    assert codes["TESTTE_GERCEK_DISI"] == 1


def test_yolo_label_checks(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n5 0.1 0.1 0.2 0.2 0.3 0.1\n1 0.1 1.4 0.2 0.2 0.3 0.3\n"
                 "2 0.1 0.1 0.2 0.2 0.3 0.3\n", encoding="utf-8")
    issues = check_yolo_label(p, "cable_seg")
    codes = [c for c, _, _ in issues]
    assert codes.count("ETIKET_SINIF") == 1 and codes.count("ETIKET_KOORDINAT") == 1
    assert codes.count("ETIKET_ALAN") == 1                               # doğrusal üç nokta
    p.write_text("", encoding="utf-8")
    assert check_yolo_label(p, "cable_seg")[0][0] == "BOS_ANOTASYON"


def test_dhash_stable_under_small_changes():
    a = _img(5)
    b = cv2.GaussianBlur(a, (3, 3), 0)
    c = np.clip(a.astype(int) + 12, 0, 255).astype(np.uint8)
    assert hamming(dhash(a), dhash(b)) <= 4 and hamming(dhash(a), dhash(c)) <= 4
    assert hamming(dhash(a), dhash(_img(6))) > 10


# ------------------------------------------------------------------ CVAT / COCO

CVAT_XML = """<?xml version="1.0" encoding="utf-8"?>
<annotations><version>1.1</version>
 <image id="0" name="k1.png" width="200" height="100">
  <polygon label="cable_body" points="10,40;190,40;190,60;10,60"/>
  <ellipse label="cable_end" cx="50" cy="50" rx="20" ry="20" rotation="0"/>
  <box label="cable_body" xtl="1" ytl="1" xbr="5" ybr="5"/>
  <polygon label="etiket_disi" points="1,1;3,1;3,3"/>
 </image>
 <image id="1" name="k2.png" width="200" height="100"><tag label="winding_braided"/></image>
</annotations>"""


def test_cvat_xml_to_yolo_seg_and_mask(tmp_path):
    x = tmp_path / "a.xml"
    x.write_text(CVAT_XML, encoding="utf-8")
    anns = parse_cvat_xml(x)
    assert len(anns) == 2 and anns[1].tags == ["winding_braided"]
    rep = convert(anns, "cable_seg", tmp_path / "labels", tmp_path / "masks")
    lines = (tmp_path / "labels" / "k1.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[0].startswith("0 ") and lines[1].startswith("1 ")
    vals = np.array(lines[0].split()[1:], float).reshape(-1, 2)
    assert np.allclose(vals[0], [0.05, 0.4])
    assert rep.skipped["cable_body (box: maske değil)"] == 1 and rep.skipped["etiket_disi (görevde yok)"] == 1
    assert "k2.png" in rep.empty_images
    m = cv2.imdecode(np.fromfile(str(tmp_path / "masks" / "k1.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert m[50, 150] == 1 and m[50, 50] == 2 and m[5, 100] == 0
    assert check_yolo_label(tmp_path / "labels" / "k1.txt", "cable_seg") == []
    with pytest.raises(FileExistsError):
        convert(anns, "cable_seg", tmp_path / "labels")
    # sınıflandırma görevi: görüntü düzeyi etiket
    rep2 = convert(anns, "winding_cls", tmp_path / "cls")
    assert (tmp_path / "cls" / "labels.csv").read_text(encoding="utf-8").splitlines()[1] == "k2.png;BRAIDED"
    assert rep2.objects["BRAIDED"] == 1


def test_coco_to_yolo_detect_and_rle_warning(tmp_path):
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 50}],
            "categories": [{"id": 3, "name": "surface_defect"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 10],
                             "segmentation": [[10, 10, 30, 10, 30, 20, 10, 20]]},
                            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [0, 0, 5, 5],
                             "segmentation": {"counts": "x", "size": [50, 100]}}]}
    p = tmp_path / "c.json"
    p.write_text(json.dumps(coco), encoding="utf-8")
    anns, warns = parse_coco(p)
    assert len(warns) == 1 and "RLE" in warns[0]
    rep = convert(anns, "defect_seg", tmp_path / "lab")
    assert rep.objects["surface_defect"] == 1


def test_task_vocabularies_are_separate():
    assert get_task("cable_seg").classes == ("kablo_yan", "kablo_uc", "damar")   # mevcut model ile aynı
    assert get_task("winding_cls").class_id("winding_spiral") == get_task("winding_cls").classes.index("SPIRAL")
    assert "UNKNOWN" not in TASKS["winding_cls"].classes
    with pytest.raises(ValueError):
        get_task("yok")


# ------------------------------------------------------------------ augmentation

def _cable_scene():
    img = np.full((200, 300, 3), 220, np.uint8)
    img[80:120, :] = 40                                                   # yatay kablo, çap 40 px
    mask = np.zeros((200, 300), np.uint8)
    mask[80:120, :] = 1
    pts = np.array([[150.0, 80.0], [150.0, 119.0]])                       # çap ölçüm uçları
    return img, mask, pts


def test_measurement_policy_preserves_pixel_geometry():
    img, mask, pts = _cable_scene()
    d0 = aug.segment_length(*pts)
    for s in range(40):
        r = aug.augment(img, "measurement", np.random.default_rng(s), mask, pts)
        assert r.px_scale == 1.0
        assert abs(aug.segment_length(*r.points) - d0) < 1e-9
        assert r.mask.sum() == mask.sum()
        for x, y in r.points:                                             # uç noktalar maskenin içinde kalır
            assert r.mask[int(round(y)), int(round(x))] == 1
        assert not any(a.startswith(("rotate", "crop", "perspective")) for a in r.applied)


def test_policy_rules():
    assert "rot90" in aug.POLICIES["winding_cls"].forbidden                # eksenel ↔ halka karışmasın
    with pytest.raises(ValueError):
        aug.Policy("x", ("crop_resize",), ("crop_resize",))
    img, mask, pts = _cable_scene()
    seen_none = False
    for s in range(60):
        r = aug.augment(img, "segmentation", np.random.default_rng(s), mask, pts)
        if "perspective" in r.applied:
            assert r.px_scale is None
            seen_none = True
        h, w = r.mask.shape
        assert r.image.shape[:2] == (h, w)
        # ölçüm uçlarının orta noktası kablonun içinde: kadrajdaysa maske de orada 1 olmalı
        cx, cy = np.round(r.points.mean(axis=0)).astype(int)
        if 2 <= cx < w - 2 and 2 <= cy < h - 2:
            assert r.mask[cy - 1:cy + 2, cx - 1:cx + 2].max() == 1
    assert seen_none


def test_rot90_and_flip_point_mapping_exact():
    img = np.zeros((50, 80), np.uint8)
    img[10, 70] = 255
    pol = aug.Policy("t", ("rot90", "hflip"), (), p=1.0)
    r = aug.augment(img, pol, np.random.default_rng(3), points=np.array([[70.0, 10.0]]))
    y, x = np.argwhere(r.image == r.image.max())[0]
    assert np.allclose(r.points[0], [x, y])
