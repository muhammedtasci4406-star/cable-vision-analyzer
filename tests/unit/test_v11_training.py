"""v0.11 Aşama 4.6: eğitim konfigürasyonu, metrikler, geçmiş/erken durdurma, model kaydı + araçlar."""

from __future__ import annotations

import json
import math
import shutil

import cv2
import numpy as np
import pytest

from training.config import TrainConfig, resolve_device
from training.history import CheckpointTracker, EarlyStopping, TrainingHistory
from training.metrics import classification_report, confusion_matrix, iou_dice, regression_report
from training.registry import ModelRegistry, RegistryError


def test_config_roundtrip_and_validation(tmp_path):
    c = TrainConfig(task="winding_cls", architecture="resnet18", augmentation_policy="winding_cls")
    p = c.to_json(tmp_path / "c.json")
    assert TrainConfig.from_json(p) == c
    with pytest.raises(ValueError):
        TrainConfig(task="yok", architecture="x").validate()
    with pytest.raises(ValueError):
        TrainConfig(task="winding_cls", architecture="x", optimizer="lbfgs").validate()
    d = json.loads(p.read_text(encoding="utf-8"))
    d["bilinmeyen"] = 1
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError):
        TrainConfig.from_json(p)
    assert resolve_device("cpu") == "cpu" and resolve_device("auto") in ("cpu", "cuda")


def test_classification_metrics_hand_computed():
    cls = ["A", "B", "C"]
    t = ["A", "A", "A", "B", "B", "C"]
    p = ["A", "A", "B", "B", "UNKNOWN", "C"]
    cm = confusion_matrix(t, p, cls)
    assert cm.tolist() == [[2, 1, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
    r = classification_report(t, p, cls)
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["accuracy_on_decided"] == pytest.approx(4 / 5) and r["coverage"] == pytest.approx(5 / 6)
    assert r["per_class"]["A"]["precision"] == 1.0 and r["per_class"]["A"]["recall"] == pytest.approx(2 / 3)
    assert r["per_class"]["B"]["precision"] == pytest.approx(0.5) and r["per_class"]["B"]["recall"] == 0.5
    assert r["per_class"]["A"]["f1"] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        confusion_matrix(["Z"], ["A"], cls)


def test_iou_dice_and_regression():
    g = np.zeros((10, 10), int)
    g[:, :5] = 1
    p = np.zeros((10, 10), int)
    p[:, :4] = 1
    r = iou_dice(g, p, [0, 1, 2])
    assert r["per_class"][1]["iou"] == pytest.approx(40 / 50)
    assert r["per_class"][1]["dice"] == pytest.approx(80 / 90)
    assert r["per_class"][2]["iou"] is None                       # sınıf hiç yok: ortalamaya girmez
    rr = regression_report([10.0, 20.0, 30.0, 40.0], [10.5, 19.0, None, 41.0])
    assert rr["n"] == 3 and rr["n_missing"] == 1                  # ölçülemeyen değer 0 sayılmaz
    assert rr["mae"] == pytest.approx(2.5 / 3)
    assert rr["rmse"] == pytest.approx(math.sqrt((0.25 + 1 + 1) / 3))
    assert rr["bias"] == pytest.approx(0.5 / 3)


def test_early_stopping_and_checkpoints(tmp_path):
    saved = []
    hist = TrainingHistory()
    tr = CheckpointTracker(tmp_path, lambda p: (saved.append(p.name), p.write_text("w")),
                           EarlyStopping(patience=2), hist)
    losses = [1.0, 0.8, 0.85, 0.7, 0.75, 0.9, 0.95]
    stopped_at = None
    for e, v in enumerate(losses, 1):
        if tr.end_epoch(e, train_loss=v + 0.1, val_loss=v):
            stopped_at = e
            break
    assert stopped_at == 6 and hist.stopped_early and hist.best_epoch == 4
    assert saved.count("best.pt") == 3 and tr.best_path.exists() and tr.last_path.exists()
    p = hist.to_json(tmp_path / "h.json")
    assert TrainingHistory.from_json(p).best_epoch == 4
    png = hist.plot(tmp_path / "loss.png")
    assert png is None or png.exists()                             # matplotlib isteğe bağlı


def test_registry_status_rules(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    mv = reg.create("winding_cls", "resnet18", training_data="yalnızca sentetik")
    assert mv.version == "v001" and mv.status == "EGITILMEDI"
    assert reg.create("winding_cls", "resnet18").version == "v002"
    assert reg.latest("winding_cls") is None                       # eğitilmemiş model seçilmez
    with pytest.raises(RegistryError):
        reg.export_for_runtime(mv, tmp_path / "rt.onnx")
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"onnx")
    synth = {"train_sources": {"SENTETIK": 100}, "test_sources": {"SENTETIK": 20}, "n_test": 20,
             "qc_ok": True, "split": "numune+oturum"}
    mv = reg.finish_training(mv, onnx, {"accuracy": 0.97}, synth)
    assert mv.status == "ADAY" and reg.latest("winding_cls").version == "v001"
    with pytest.raises(RegistryError, match="GERCEK"):
        reg.promote_validated(mv, "sentetik test")                 # sentetik test → doğrulanamaz
    real = dict(synth, test_sources={"GERCEK": 40}, n_test=40)
    mv2 = reg.finish_training(reg.versions("winding_cls")[1], onnx, {"accuracy": 0.8}, dict(real, qc_ok=False))
    with pytest.raises(RegistryError, match="QC"):
        reg.promote_validated(mv2, "x")
    mv2.meta["data"]["qc_ok"] = True
    mv2 = reg.promote_validated(mv2, "40 gerçek test görüntüsü, 8 numune")
    assert reg.latest("winding_cls", "DOGRULANDI").version == "v002"
    out = reg.export_for_runtime(mv, tmp_path / "rt" / "yolo_winding_cls.onnx")
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["classes"][0] == "PLAIN" and "doğrulanmadı" in meta["warning"]


def test_registry_export_is_loadable_by_runtime(tmp_path):
    """Kayıttan dışa aktarılan model, ai.yolo_runtime tarafından meta ile yüklenebilmeli."""
    from ai import yolo_runtime as yr

    _, builtin = yr.model_paths(yr.CLS_NAME)
    classes = json.loads(builtin.with_suffix(".json").read_text(encoding="utf-8"))["classes"]
    reg = ModelRegistry(tmp_path / "models")
    mv = reg.create("winding_cls", "yolo11n-cls", classes=classes, imgsz=224)
    mv = reg.finish_training(mv, builtin, {}, {"test_sources": {"SENTETIK": 1}})
    out = reg.export_for_runtime(mv, tmp_path / "rt" / "yolo_winding_cls.onnx")
    clf = yr.YoloWindingClassifier(model_path=out)
    assert clf.available and clf.classes == classes


# ------------------------------------------------------------------ araçlar (uçtan uca, sentetik görüntü)

def _write(p, seed):
    p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (30, 40, 3), dtype=np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
    cv2.imencode(".png", img)[1].tofile(str(p))


def test_dataset_qc_tool_end_to_end(tmp_path, capsys):
    from dataset_tools.manifest import IMAGE_COLUMNS, read_rows, write_rows
    from tools import dataset_qc

    root = tmp_path / "dataset"
    assert dataset_qc.main([str(root), "--olustur"]) == 2         # boş: manifest boş ama QC çalışır
    for i in range(6):
        _write(root / "raw" / ("spiral" if i % 2 else "braided") / f"g{i}.png", i)
    dataset_qc.main([str(root), "--kaydet"])
    rows = read_rows(root / "metadata" / "images.csv")
    for i, r in enumerate(rows):
        r["numune_id"], r["oturum"] = f"N{i}", f"O{i}"
    write_rows(root / "metadata" / "images.csv", rows, IMAGE_COLUMNS)
    rc = dataset_qc.main([str(root), "--bol", "0.34", "--min-ornek", "1"])
    out = capsys.readouterr().out
    assert rc == 0, out
    split = read_rows(root / "metadata" / "split.csv")
    assert {r["bolum"] for r in split} == {"egitim", "test"} and len(split) == 6
    assert dataset_qc.main([str(root), "--bol", "0.5"]) == 1      # var olan bölme korunur
    assert (root / "metadata" / "qc_raporu.json").exists()


def test_cvat_tool(tmp_path):
    from tools import cvat_to_yolo

    x = tmp_path / "a.xml"
    x.write_text('<annotations><image id="0" name="k.png" width="10" height="10">'
                 '<polygon label="cable_body" points="1,1;9,1;9,9"/></image></annotations>', encoding="utf-8")
    assert cvat_to_yolo.main([str(x), "--gorev", "cable_seg", "--veri", str(tmp_path / "d"), "--maske"]) == 0
    assert (tmp_path / "d" / "annotated" / "labels" / "cable_seg" / "k.txt").exists()
    assert (tmp_path / "d" / "annotated" / "masks" / "cable_seg" / "k.png").exists()
    assert cvat_to_yolo.main([str(x), "--gorev", "cable_seg", "--veri", str(tmp_path / "d")]) == 1
    shutil.rmtree(tmp_path / "d")
