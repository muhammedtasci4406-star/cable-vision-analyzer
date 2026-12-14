"""v0.17 aktif öğrenme: düzeltme kaydı, manifest, yeniden eğitim önerisi."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from dataset_tools import active_learning as al
from dataset_tools.manifest import read_rows


def test_needs_confirmation():
    assert al.needs_confirmation(None, None)
    assert al.needs_confirmation("UNKNOWN", 0.9)
    assert al.needs_confirmation("SPIRAL", 0.4)
    assert not al.needs_confirmation("SPIRAL", 0.8)


def test_record_correction_writes_image_manifest_and_log(tmp_path):
    img = np.full((60, 80, 3), 128, np.uint8)
    t0 = datetime(2026, 12, 10, 10, 0, 0).astimezone()
    c1 = al.record_correction(tmp_path, img, "winding_cls", "PARALLEL_AXIAL", "BRAIDED", score=0.41,
                              sample_id="K1", session="S1", user="Ayşe", now=t0)
    c2 = al.record_correction(tmp_path, img, "winding_cls", None, "BRAIDED", sample_id="K1", now=t0)
    c3 = al.record_correction(tmp_path, img, "core_count", "2", "3", sample_id="K2", now=t0)
    assert c1.path.parent.name == "braided" and c1.path != c2.path and c3.path.parent.name == "cross_section"
    rows = {r["goruntu_id"]: r for r in read_rows(tmp_path / "metadata" / "images.csv")}
    r1 = rows[c1.image_id]
    assert r1["etiket"] == "BRAIDED" and r1["numune_id"] == "K1" and r1["kaynak"] == "GERCEK" and r1["sha256"]
    assert rows[c3.image_id]["gorev"] == "core_count" and rows[c3.image_id]["gorunus"] == "KESIT"
    log = read_rows(tmp_path / "metadata" / "duzeltmeler.csv")
    assert len(log) == 3 and log[0]["tahmin"] == "PARALLEL_AXIAL" and log[0]["kullanici"] == "Ayşe"
    with pytest.raises(ValueError):
        al.record_correction(tmp_path, img, "winding_cls", None, "NOPE")
    with pytest.raises(ValueError):
        al.record_correction(tmp_path, img, "core_count", None, "0")


def test_status_counts_since_last_training(tmp_path):
    img = np.zeros((20, 20, 3), np.uint8)
    base = datetime(2026, 12, 1, 9, 0).astimezone()
    for i in range(5):
        al.record_correction(tmp_path, img, "winding_cls", "SPIRAL", "BRAIDED", now=base + timedelta(days=i))
    st = al.status(tmp_path, threshold=3, last_training=(base + timedelta(days=1, hours=1)).isoformat())
    assert st.total == 5 and st.since_training == 3 and st.retrain_due
    assert "yeniden eğitim önerilir" in st.text_tr()
    from training.registry import last_training_time
    assert last_training_time(tmp_path / "yok") is None
    st2 = al.status(tmp_path, threshold=20, last_training=last_training_time(tmp_path / "yok"))
    assert st2.since_training == 5 and not st2.retrain_due and st2.per_label == {"BRAIDED": 5}
