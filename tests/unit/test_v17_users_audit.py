import sqlite3

import pytest

from workspace.project_db import ProjectDB


def test_users_and_immutable_audit(tmp_path):
    db = ProjectDB(tmp_path / "w.sqlite")
    db.add_user("Ali", "operator")
    db.add_user("Ayşe", "engineer")
    with pytest.raises(ValueError):
        db.add_user("X", "patron")
    with pytest.raises(sqlite3.IntegrityError):
        db.add_user("Ali")
    assert [u["name"] for u in db.users()] == ["Ali", "Ayşe"]
    db.current_user = "Ali"
    sid = db.create_sample(db.ensure_default_project(), "K1")
    db.add_reference(sid, "dis_cap", 10.0)
    mid = db.add_measurement(db.create_session(sid), {"diameter_mm": {"value": 10.01}, "diameter_px": {"value": 300}})
    db.delete_measurement(mid)
    log = db.audit_log()
    actions = [r["action"] for r in reversed(log)]
    assert actions[-4:] == ["NUMUNE_OLUSTURULDU", "REFERANS_EKLENDI", "OLCUM_KAYDEDILDI", "OLCUM_SILINDI"]
    assert log[0]["user"] == "Ali" and "10.01" in log[0]["detail"]
    with pytest.raises(sqlite3.DatabaseError, match="değiştirilemez"):
        with db.conn:
            db.conn.execute("UPDATE audit SET detail='x'")
    with pytest.raises(sqlite3.DatabaseError, match="silinemez"):
        with db.conn:
            db.conn.execute("DELETE FROM audit")
    csv_text = db.export_audit_csv(tmp_path / "a.csv").read_text(encoding="utf-8-sig")
    assert "OLCUM_SILINDI" in csv_text and csv_text.splitlines()[0].startswith("No;Zaman")


def test_old_database_gets_new_tables(tmp_path):
    p = tmp_path / "eski.sqlite"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE project (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, created TEXT, notes TEXT)")
    con.commit()
    con.close()
    db = ProjectDB(p)
    db.add_user("Ali")
    assert db.users()
