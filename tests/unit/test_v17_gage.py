"""v0.17 doğrulama sihirbazı: tolerans oranı, Wilson kararı, Gage R&R, katalog top-k, damar sayısı."""

import json

import numpy as np
import pytest

from validation.gage import GageSettings, analyze_workspace, grr, rate_result
from workspace.project_db import ProjectDB


def _add(db, ses, v, cands=(), n_cores=None):
    res = {"kind": "ROUND", "status": "OK", "diameter_px": {"value": v * 30},
           "diameter_mm": {"value": v, "status": "OK", "calibration_id": "k"}}
    if n_cores is not None:
        res["analyses"] = {"section": {"n_cores": n_cores}}
    cc = {"candidates": [{"id": c, "score": 1.0} for c in cands]}
    return db.add_measurement(ses, res, cc)


def test_rate_result_verdicts():
    assert rate_result(0, 0, 0.9, 30).verdict == "INSUFFICIENT"
    assert rate_result(9, 10, 0.9, 30).verdict == "INSUFFICIENT"      # n < 30
    assert rate_result(145, 150, 0.9, 30).verdict == "MET"            # %96,7, alt sınır ≈ %92
    assert rate_result(30, 50, 0.9, 30).verdict == "NOT_MET"          # üst sınır < %90
    assert rate_result(28, 30, 0.9, 30).verdict == "UNCERTAIN"        # %93 ama alt sınır ≈ %78


def test_grr_recovers_known_sigmas():
    rng = np.random.default_rng(1)
    groups = {}
    for p, true in enumerate(np.linspace(3, 25, 10)):
        groups[p] = {}
        for o in range(3):
            off = rng.normal(0, 0.02)                       # operatör/gün etkisi σ_o = 0,02
            groups[p][o] = list(true + off + rng.normal(0, 0.03, 8))   # σ_e = 0,03
    s_e, s_o, s_grr, pct, ndc = grr(groups, tol_width=0.4, part_sigma=7.0)
    assert s_e == pytest.approx(0.03, rel=0.15)
    assert s_o == pytest.approx(0.02, abs=0.012)
    assert s_grr == pytest.approx(np.hypot(0.03, 0.02), rel=0.25)
    assert pct == pytest.approx(100 * 6 * s_grr / 0.4)
    assert ndc > 50


def test_workspace_report_end_to_end(tmp_path):
    db = ProjectDB(tmp_path / "w.sqlite")
    pid = db.ensure_default_project()
    rng = np.random.default_rng(2)
    for i, true in enumerate((5.0, 10.0, 15.0)):
        sid = db.create_sample(pid, f"K{i}", catalog_id=f"T{i}")
        db.add_reference(sid, "dis_cap", true)
        db.add_reference(sid, "damar_sayisi", 3)
        for day in range(2):
            ses = db.create_session(sid)
            for _ in range(6):
                v = true + 0.03 + rng.normal(0, 0.02)
                _add(db, ses, v, cands=(f"T{i}", "X") if i else ("X", "Y", f"T{i}"), n_cores=3 if i else 4)
    s = db.create_sample(pid, "referanssiz")
    _add(db, db.create_session(s), 7.0)
    rep = analyze_workspace(db, GageSettings())
    assert rep.tolerance.n == 36 and rep.tolerance.k == 36 and rep.tolerance.verdict == "MET"
    assert rep.bias_mm == pytest.approx(0.03, abs=0.01)
    assert rep.sigma_repeat_mm == pytest.approx(0.02, rel=0.4)
    assert rep.catalog_top1.k == 24 and rep.catalog_top1.n == 37 - 1
    assert rep.catalog_top3.k == 36
    assert rep.core_count.k == 24 and rep.core_count.n == 36
    assert len(rep.rows) == 4 and rep.rows[-1].ref_mm is None
    assert "Tolerans içinde: 36/36" in rep.summary_tr()
    json.dumps(rep.as_dict())


def test_empty_workspace_is_honest(tmp_path):
    db = ProjectDB(tmp_path / "w.sqlite")
    rep = analyze_workspace(db)
    assert rep.tolerance.verdict == "INSUFFICIENT" and rep.bias_mm is None
    assert any("referans" in n.lower() for n in rep.notes)


def test_validation_pdf(tmp_path):
    pytest.importorskip("reportlab")
    from reports.validation_report import build_validation_report
    db = ProjectDB(tmp_path / "w.sqlite")
    pid = db.ensure_default_project()
    sid = db.create_sample(pid, "K1")
    db.add_reference(sid, "dis_cap", 8.0)
    ses = db.create_session(sid)
    for v in (8.02, 7.98, 8.05):
        _add(db, ses, v)
    out = build_validation_report(analyze_workspace(db), tmp_path / "r.pdf", operator="Test")
    assert out.stat().st_size > 2000
    from pypdf import PdfReader
    text = "".join(p.extract_text() for p in PdfReader(out).pages)
    assert "Doğrulama" in text and "YETERSİZ VERİ" in text
