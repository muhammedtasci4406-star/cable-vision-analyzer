"""CVA 1.0 Faz 7: belirsizlik beyanı tutarlılığı (En), kalibrasyona göre yanlılık, performans ölçüm aracı.
Kayıtlar TEST VERİSİDİR; görüntüler SENTETİKTİR."""

from __future__ import annotations

import math

import pytest

from validation.gage import GageSettings, analyze_workspace, reference_expanded_u
from validation.performance import Timing, _ring_frame, _time, run_database_benchmarks, to_markdown
from workspace.project_db import ProjectDB


def test_reference_expanded_u():
    assert reference_expanded_u([]) is None
    assert reference_expanded_u([{"value": 10.0, "resolution": None}]) is None      # bilinmiyor, 0 uydurulmaz
    u = reference_expanded_u([{"value": 10.0, "resolution": 0.01}])
    assert u == pytest.approx(2 * 0.01 / math.sqrt(12))
    u2 = reference_expanded_u([{"value": 10.0, "resolution": 0.01}, {"value": 10.02, "resolution": 0.01}])
    sem = 0.02 / math.sqrt(2) / math.sqrt(2)
    assert u2 == pytest.approx(2 * math.hypot(0.01 / math.sqrt(12), sem))


def _m(v, U, cal="KAL-A"):
    mm = {"value": v, "status": "OK", "calibration_id": cal}
    if U is not None:
        mm["expanded_uncertainty"] = U
    return {"kind": "SIDE", "diameter_mm": mm}


def test_en_rate_and_calibration_bias(tmp_path):
    db = ProjectDB(tmp_path / "w.sqlite")
    pid = db.ensure_default_project()
    a = db.create_sample(pid, "A")
    s = db.create_session(a)
    db.add_reference(a, "dis_cap", 10.00, "mikrometre", resolution=0.001)
    for v, U, cal in ((10.02, 0.05, "KAL-A"), (10.04, 0.05, "KAL-A"), (10.20, 0.05, "KAL-B"), (10.01, None, "KAL-B")):
        db.add_measurement(s, _m(v, U, cal))
    rep = analyze_workspace(db, GageSettings(min_n=2))
    assert rep.en_rate.k == 2 and rep.en_rate.n == 3
    assert rep.n_without_u == 1
    assert rep.by_calibration["KAL-A"]["n"] == 2
    assert rep.by_calibration["KAL-A"]["bias_mm"] == pytest.approx(0.03)
    assert rep.by_calibration["KAL-B"]["max_abs_mm"] == pytest.approx(0.20)
    txt = rep.summary_tr()
    assert "En ≤ 1" in txt and "belirsizlik (U) kaydı yok" in txt and "Kalibrasyona göre yanlılık" in txt
    d = rep.as_dict()
    assert d["en_rate"]["n"] == 3 and d["n_without_u"] == 1
    from reports.validation_report import build_validation_report

    pdf = build_validation_report(rep, tmp_path / "dogrulama.pdf")
    assert pdf.exists() and pdf.stat().st_size > 1000
    db.close()


def test_en_absent_without_uncertainty(tmp_path):
    db = ProjectDB(tmp_path / "w.sqlite")
    pid = db.ensure_default_project()
    a = db.create_sample(pid, "A")
    s = db.create_session(a)
    db.add_reference(a, "dis_cap", 10.0, "kumpas")
    db.add_measurement(s, _m(10.0, None))
    rep = analyze_workspace(db)
    assert rep.en_rate is None and rep.n_without_u == 1
    db.close()


def test_timing_budget_and_markdown():
    t = _time("canli_kare_640x480", lambda: None, 3)
    assert t.n == 3 and t.budget_ms == 100.0 and t.within_budget is True
    slow = Timing("x", 1, 10.0, 200.0, 100.0)
    assert slow.within_budget is False and Timing("y", 1, 1, 1, None).within_budget is None
    md = to_markdown([t, slow], {"platform": "p", "python": "3", "processor": "c", "cpu_count": 1,
                                 "opencv": "o", "numpy": "n"})
    assert "SENTETİK" in md and "**HAYIR**" in md


def test_live_frame_and_database_benchmarks_run(tmp_path):
    from image_processing.live_diameter import Roi, analyze_frame

    fr = _ring_frame(640, 480)
    r = analyze_frame(fr, Roi.centered(640, 480, 0.9))
    assert r is not None
    ts = run_database_benchmarks(n_rows=60, folder=tmp_path)
    names = [t.name for t in ts]
    assert names == ["veritabani_kayit", "gecmis_sorgusu_1000", "excel_raporu_1000", "eski_db_gocu_1000"]
    assert all(t.median_ms >= 0 for t in ts)
