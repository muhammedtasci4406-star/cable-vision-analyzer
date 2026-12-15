"""CVA 1.0 Faz 6: Alembic şema sürümleri (eski veritabanı yedeklenip damgalanır), SQLAlchemy geçmiş sorguları,
Excel raporu, PDF kalınlık bölümü. Kayıtlar TEST VERİSİDİR; görüntüler SENTETİKTİR."""

from __future__ import annotations

import sqlite3

import pytest

from database.migrate import MigrationError, current_revision, head_revision, upgrade
from database.repository import HistoryFilter, MeasurementRepository, stats
from workspace.project_db import ProjectDB


def _legacy_db(path):
    """v0.22 öncesi şema: qc_status sütunu ve alembic_version yok (eski SCHEMA ile elle kurulur)."""
    from importlib import import_module

    base = import_module("database.migrations.versions.0001_baseline")
    con = sqlite3.connect(path)
    for stmt in base.SCHEMA_V017:
        con.execute(stmt)
    con.execute("INSERT INTO project (name) VALUES ('P')")
    con.execute("INSERT INTO sample (project_id, code) VALUES (1, 'N1')")
    con.execute("INSERT INTO session (sample_id, name) VALUES (1, 'S1')")
    con.execute("INSERT INTO measurement (session_id, time, view, diameter_mm, data) VALUES "
                "(1, '2026-12-01T10:00:00', 'SIDE', 10.1, '{\"result\": {\"production\": {\"qc_status\": \"FAIL\"}}}')")
    con.execute("INSERT INTO measurement (session_id, time, view, diameter_mm, data) VALUES "
                "(1, '2026-12-02T10:00:00', 'SIDE', 10.2, '{\"result\": {}}')")
    con.execute("INSERT INTO audit (time, action, detail) VALUES ('2026-12-01', 'X', 'eski')")
    con.commit()
    con.close()


def test_legacy_database_is_backed_up_and_stamped(tmp_path):
    p = tmp_path / "calisma_alani.sqlite"
    _legacy_db(p)
    assert current_revision(p) is None
    r = upgrade(p)
    assert r.legacy and r.before is None and r.after == head_revision() == "0002"
    assert r.backup and (tmp_path / r.backup.split("/")[-1]).exists()
    bk = sqlite3.connect(r.backup)
    assert bk.execute("SELECT COUNT(*) FROM measurement").fetchone()[0] == 2     # yedek eksiksiz
    bk.close()
    con = sqlite3.connect(p)
    assert con.execute("SELECT id, qc_status FROM measurement ORDER BY id").fetchall() == [(1, "FAIL"), (2, None)]
    assert con.execute("SELECT detail FROM audit").fetchall() == [("eski",)]
    with pytest.raises(sqlite3.IntegrityError):                                   # tetikleyiciler korunur
        con.execute("DELETE FROM audit")
    idx = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"ix_measurement_session", "ix_measurement_time", "ix_session_sample"} <= idx
    con.close()
    again = upgrade(p)
    assert again.backup is None and not again.legacy and again.before == again.after == "0002"


def test_new_database_and_projectdb_integration(tmp_path):
    p = tmp_path / "yeni.sqlite"
    db = ProjectDB(p)
    assert db.migration.after == "0002" and db.migration.backup is None
    sid = db.create_sample(db.ensure_default_project(), "N2")
    se = db.create_session(sid)
    mid = db.add_measurement(se, {"kind": "SIDE", "diameter_mm": {"value": 9.9},
                                  "conformity": {"qc": {"overall": "PASS"}}})
    assert db.measurements()[0]["qc_status"] == "PASS" and mid == 1
    db.close()
    assert current_revision(p) == "0002"
    ProjectDB(p).close()                                                          # yeniden açılış: işlem yok
    assert not list(tmp_path.glob("*.yedek-*"))


def test_corrupt_database_raises_with_reason(tmp_path):
    p = tmp_path / "bozuk.sqlite"
    p.write_bytes(b"bu bir sqlite dosyasi degil" * 100)
    with pytest.raises((MigrationError, sqlite3.DatabaseError)):
        upgrade(p)


def _filled(tmp_path):
    p = tmp_path / "w.sqlite"
    db = ProjectDB(p)
    pid = db.ensure_default_project()
    a, b = db.create_sample(pid, "A"), db.create_sample(pid, "B")
    sa, sb = db.create_session(a), db.create_session(b)
    for v, q in ((10.0, "PASS"), (10.2, "WARNING"), (None, None)):
        db.add_measurement(sa, {"kind": "SIDE", "diameter_mm": {"value": v, "expanded_uncertainty": 0.02},
                                "diameter_px": {"value": 500.0}, "conformity": {"qc": {"overall": q}} if q else {}})
    db.add_measurement(sb, {"kind": "ROUND", "diameter_mm": {"value": 20.0}})
    db.add_reference(a, "dis_cap", 10.05, "kumpas", 0.01)
    db.close()
    return p, a, b


def test_repository_filters_and_stats(tmp_path):
    p, a, b = _filled(tmp_path)
    repo = MeasurementRepository.open(p)
    try:
        allr = repo.history()
        assert [r.sample_code for r in allr] == ["A", "A", "A", "B"]
        ra = repo.history(HistoryFilter(sample_id=a, mm_only=True))
        assert [r.diameter_mm for r in ra] == [10.0, 10.2]
        assert [r.id for r in repo.history(HistoryFilter(qc_status="PASS"))] == [1]
        assert [r.view for r in repo.history(HistoryFilter(view="ROUND"))] == ["ROUND"]
        assert repo.history(HistoryFilter(since="2999-01-01")) == []
        st = stats(repo.history(HistoryFilter(sample_id=a)))
        assert st.n == 3 and st.n_mm == 2 and st.mean_mm == pytest.approx(10.1)
        assert st.std_mm == pytest.approx(0.141421, rel=1e-4) and st.by_qc == {"PASS": 1, "WARNING": 1, "YOK": 1}
        assert repo.references(a)[0]["value"] == 10.05 and [s["code"] for s in repo.samples()] == ["A", "B"]
        assert repo.audit(limit=1)[0]["action"]
        assert repo.history(with_data=True)[0].data["result"]["kind"] == "SIDE"
    finally:
        repo.close()


def test_excel_report(tmp_path):
    from openpyxl import load_workbook

    from reports.excel_report import build_excel_report

    p, a, _b = _filled(tmp_path)
    repo = MeasurementRepository.open(p)
    try:
        out = build_excel_report(repo, tmp_path / "r.xlsx", HistoryFilter(sample_id=a), operator="Test",
                                 software_version="0.23.0")
    finally:
        repo.close()
    wb = load_workbook(out)
    assert wb.sheetnames == ["Özet", "Ölçümler", "Kalite", "Kalınlık", "Referanslar"]
    ws = wb["Ölçümler"]
    head = [c.value for c in ws[1]]
    assert head[:3] == ["No", "Zaman", "Numune"] and "Kalite" in head
    col = head.index("Çap (mm)") + 1
    assert [ws.cell(row=i, column=col).value for i in (2, 3, 4)] == [10.0, 10.2, None]    # boş = ölçülmedi
    assert ws.cell(row=2, column=head.index("Kalite") + 1).value == "GEÇ"
    summ = {r[0].value: r[1].value for r in wb["Özet"].iter_rows(min_row=3, max_col=2) if r[0].value}
    assert summ["Ölçüm sayısı"] == 3 and summ["Ortalama çap (mm)"] == pytest.approx(10.1)
    assert wb["Referanslar"].cell(row=2, column=3).value == 10.05


def test_pdf_has_thickness_table_and_chart(tmp_path):
    from cross_section.analysis import analyze_cross_section
    from cross_section.synthetic import render_cross_section
    from calibration.scale_model import ScaleCalibration, ShapeKind
    from reports.pdf_report import (_styles, _thickness_chart, _thickness_table, build_measurement_report,
                                    register_fonts)

    img, _t = render_cross_section(n_cores=3)
    sc = ScaleCalibration(mm_per_px=0.05, calibration_id="KAL", kind=ShapeKind.ROUND, method="PIN_REGRESSION")
    sec = dict(analyze_cross_section(img, scale=sc).as_dict(), summary_tr="kesit")
    register_fonts()
    st = _styles()
    assert _thickness_table(sec, st) is not None and _thickness_chart(sec, st) is not None
    assert _thickness_chart({"cores": []}, st) is None
    db = ProjectDB(tmp_path / "w.sqlite")
    se = db.create_session(db.create_sample(db.ensure_default_project(), "K"))
    mid = db.add_measurement(se, {"kind": "ROUND", "analyses": {"section": sec}})
    out = build_measurement_report(db, [mid], tmp_path / "r.pdf")
    assert out.exists() and out.stat().st_size > 5000
    db.close()
