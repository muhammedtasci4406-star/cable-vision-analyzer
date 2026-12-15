"""v0.25: ProjectDB yazma yolu SQLAlchemy ORM (aynı bağlantı, ölçüm + denetim kaydı tek işlem), geçmiş grafiği
büyüklükleri, kurulum öz-denetimi. Kayıtlar TEST VERİSİDİR."""

from __future__ import annotations

import sqlite3

import pytest

from database.quantities import QUANTITIES, series, series_stats
from database.repository import HistoryFilter, HistoryRow, MeasurementRepository
from workspace.project_db import ProjectDB


def _res(v=10.0):
    return {"kind": "SIDE", "diameter_mm": {"value": v, "expanded_uncertainty": 0.05}}


def test_memory_db_writes_through_orm():
    db = ProjectDB()
    pid = db.ensure_default_project()
    a = db.create_sample(pid, "A")
    s1, s2 = db.create_session(a), db.create_session(a)
    assert [x["name"] for x in db.sessions(a)] == ["Oturum 1", "Oturum 2"]
    mid = db.add_measurement(s1, _res())
    db.add_reference(a, "dis_cap", 10.0, "kumpas", resolution=0.01)
    db.add_reference(a, "dis_cap", 10.02, "kumpas", resolution=0.01)
    assert [r["repeat"] for r in db.references(a)] == [1, 2]
    db.update_sample(a, notes="not")
    assert db.sample(a)["notes"] == "not"
    with pytest.raises(ValueError):
        db.update_sample(999, notes="x")
    actions = [r["action"] for r in db.audit_log()]
    assert {"NUMUNE_OLUSTURULDU", "OLCUM_KAYDEDILDI", "REFERANS_EKLENDI", "NUMUNE_DUZENLENDI"} <= set(actions)
    db.delete_measurement(mid)
    db.delete_measurement(mid)                      # yoksa sessizce bir şey yapmaz
    assert db.measurements(a) == [] and db.audit_log()[0]["action"] == "OLCUM_SILINDI"
    assert s2
    db.close()


def test_measurement_and_audit_are_one_transaction(tmp_path):
    db = ProjectDB(tmp_path / "w.sqlite")
    sid = db.create_session(db.create_sample(db.ensure_default_project(), "A"))
    with db.conn:
        db.conn.execute("CREATE TRIGGER t_fail BEFORE INSERT ON audit WHEN NEW.action='OLCUM_KAYDEDILDI' "
                        "BEGIN SELECT RAISE(ABORT, 'deneme'); END")
    with pytest.raises(Exception, match="deneme"):
        db.add_measurement(sid, _res())
    assert db.measurements() == []                  # denetim yazılamadıysa ölçüm de geri alındı
    with db.conn:
        db.conn.execute("DROP TRIGGER t_fail")
    db.add_measurement(sid, _res())
    db.close()
    con = sqlite3.connect(tmp_path / "w.sqlite")        # başka bağlantıdan görünür (commit edildi)
    assert con.execute("SELECT COUNT(*) FROM measurement").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("DELETE FROM audit")
    con.close()


def _row(result, diameter=None, u=None):
    return HistoryRow(1, "2026-12-15T10:00:00", 1, "A", "S", "ROUND", "OK", None, diameter, u, None, None, None,
                      None, None, None, {"result": result})


def test_quantity_extractors():
    sec = {"cores": [{"index": 1, "insulation": {"mm": {"t_min_mm": 0.71, "t_min_U_mm": 0.03}}},
                     {"index": 2, "insulation": {"mm": {"t_min_mm": 0.65, "t_min_U_mm": 0.04}}},
                     {"index": 3, "insulation": {"t_min_px": 9.0}}],
           "sheath": {"mm": {"t_min_mm": 1.4, "t_min_U_mm": 0.05}}}
    r = _row({"inner_diameter_mm": {"value": 5.0, "expanded_uncertainty": 0.02},
              "shape": {"ovality_pct": {"value": 2.5, "std_uncertainty": 0.1}},
              "analyses": {"section": sec}}, diameter=12.0, u=0.05)
    q = QUANTITIES
    assert q["dis_cap"].extract(r) == (12.0, 0.05)
    assert q["ic_cap"].extract(r) == (5.0, 0.02)
    assert q["ovalite"].extract(r) == (2.5, 0.2)
    assert q["yalitim_min"].extract(r) == (0.65, 0.04)          # en ince damar; px'li damar alınmaz
    assert q["kilif_min"].extract(r) == (1.4, 0.05)
    empty = _row({})
    assert all(qq.extract(empty) is None for qq in q.values())   # ölçülmedi: 0 uydurulmaz
    st = series_stats([r, empty], q["kilif_min"])
    assert st.n == 2 and st.n_value == 1 and st.mean == 1.4 and st.std is None
    assert len(series([r, empty], q["ic_cap"])) == 1


def test_history_with_data_feeds_quantities(tmp_path):
    db = ProjectDB(tmp_path / "w.sqlite")
    sid = db.create_session(db.create_sample(db.ensure_default_project(), "A"))
    res = _res(12.0)
    res["analyses"] = {"section": {"sheath": {"mm": {"t_min_mm": 1.2, "t_min_U_mm": 0.05}}}}
    db.add_measurement(sid, res)
    db.close()
    repo = MeasurementRepository.open(tmp_path / "w.sqlite")
    rows = repo.history(HistoryFilter(), with_data=True)
    assert QUANTITIES["kilif_min"].extract(rows[0]) == (1.2, 0.05)
    repo.close()


def test_self_test_passes_without_onnx():
    lines = []
    from core.self_test import run

    assert run(lines.append, include_onnx=False) == 0
    assert lines[-1] == "SONUÇ: hepsi geçti" and not any(x.startswith("[HATA]") for x in lines)
