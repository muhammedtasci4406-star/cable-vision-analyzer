"""Çalışma alanı veritabanı: proje → numune → oturum → ölçüm ve doğrulama dışa aktarımı."""

import pytest

from validation.dataset import load_validation_set
from workspace.project_db import ProjectDB


def _result(mm, px=100.0, kind="SIDE"):
    return {"kind": kind, "status": "OK", "diameter_px": {"value": px},
            "diameter_mm": {"value": mm, "expanded_uncertainty": 0.05 if mm else None,
                            "status": "ESTIMATED" if mm else "NOT_CALIBRATED", "calibration_id": "Q1"},
            "objects": [{"ai_score": 0.97}] if kind == "ROUND" else []}


def test_crud_and_summary(tmp_path):
    db = ProjectDB(tmp_path / "ws.sqlite")
    p = db.ensure_default_project()
    assert db.ensure_default_project() == p
    s = db.create_sample(p, "N01", catalog_id="HES_KABLO_N2XY_4X16_0-6_1_KV", family="N2XY")
    with pytest.raises(ValueError):
        db.create_sample(p, "  ")
    ses = db.create_session(s)
    assert db.session(ses)["name"] == "Oturum 1"
    assert db.sessions(s)[0]["id"] == ses
    for v in (20.48, 20.52, 20.50):
        db.add_reference(s, "dis_cap", v, "mikrometre", 0.001)
    assert [r["repeat"] for r in db.references(s)] == [1, 2, 3]
    with pytest.raises(ValueError):
        db.add_reference(s, "boy", 1.0)
    check = {"expected_id": "HES_KABLO_N2XY_4X16_0-6_1_KV", "expected_status": "CONSISTENT",
             "candidates": [{"id": "HES_KABLO_N2XY_4X16_0-6_1_KV", "score": 0.9, "family": "N2XY"}]}
    m1 = db.add_measurement(ses, _result(20.6), check, "a.png")
    db.add_measurement(ses, _result(20.4))
    db.add_measurement(ses, _result(None))              # ölçeksiz: mm NULL, 0 değil
    ms = db.measurements(s)
    assert len(ms) == 3 and ms[2]["diameter_mm"] is None
    assert ms[0]["best_catalog_id"] == "HES_KABLO_N2XY_4X16_0-6_1_KV" and ms[0]["best_score"] == 0.9
    sm = db.sample_summary(s)
    assert sm["n_measurements"] == 3 and sm["n_mm"] == 2
    assert sm["mean_mm"] == pytest.approx(20.5) and sm["ref_mean_mm"] == pytest.approx(20.5)
    assert sm["bias_mm"] == pytest.approx(0.0, abs=1e-9)
    db.delete_measurement(m1)
    assert len(db.measurements(session_id=ses)) == 2
    db.close()
    db2 = ProjectDB(tmp_path / "ws.sqlite")             # kalıcı
    assert db2.samples()[0]["code"] == "N01"


def test_export_validation_is_readable_by_validation_tool(tmp_path):
    db = ProjectDB()
    p = db.ensure_default_project()
    s1 = db.create_sample(p, "N01", catalog_id="X1", family="N2XY", manufacturer="HES")
    s2 = db.create_sample(p, "N02")                     # katalog dışı
    for s, v in ((s1, 20.5), (s2, 12.0)):
        db.add_reference(s, "dis_cap", v, "kumpas", 0.01)
        ses = db.create_session(s)
        db.add_measurement(ses, _result(v + 0.1), {"candidates": [{"id": "X1", "score": 0.8, "family": "N2XY"}]},
                           "img.png")
        db.add_measurement(ses, _result(v, kind="ROUND"))
    db.export_measurements_csv(tmp_path / "m.csv")
    assert (tmp_path / "m.csv").read_text(encoding="utf-8-sig").count("\n") == 5
    folder = db.export_validation(tmp_path / "v")
    vs = load_validation_set(folder)
    assert len(vs.samples) == 2 and len(vs.images) == 4 and len(vs.results) == 4
    assert {i.view for i in vs.images.values()} == {"YAN", "KESIT"}
