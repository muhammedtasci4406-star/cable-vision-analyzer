import datetime as dt

import numpy as np
import pytest

from reports.branding import Branding


def test_branding_roundtrip_and_report_numbers(tmp_path):
    p = tmp_path / "s.json"
    b = Branding(company="Örnek Kablo A.Ş.", report_prefix="OK")
    assert b.configured and not Branding().configured
    d = dt.date(2026, 12, 11)
    assert b.next_report_no(p, d) == "OK-20261211-001"
    assert Branding.load(p).next_report_no(p, d) == "OK-20261211-002"
    assert Branding.load(p).next_report_no(p, dt.date(2026, 12, 12)) == "OK-20261212-001"
    assert Branding.load(tmp_path / "yok.json") == Branding()


def test_branded_measurement_and_validation_pdf(tmp_path):
    import cv2
    from pypdf import PdfReader

    from reports.pdf_report import build_measurement_report
    from reports.validation_report import build_validation_report
    from validation.gage import analyze_workspace
    from workspace.project_db import ProjectDB

    logo = tmp_path / "logo.png"
    cv2.imwrite(str(logo), np.full((60, 160, 3), (40, 90, 200), np.uint8))
    b = Branding(company="Örnek Kablo A.Ş.", address="İstanbul", logo_path=str(logo), report_prefix="OK",
                 approver_name="Ayşe Yılmaz", calibration_certificate="Mikrometre 2026-1")
    db = ProjectDB(tmp_path / "w.sqlite")
    sid = db.create_sample(db.ensure_default_project(), "K1")
    ses = db.create_session(sid)
    mid = db.add_measurement(ses, {"kind": "ROUND", "status": "OK", "diameter_px": {"value": 300.0},
                                   "diameter_mm": {"value": 10.0, "status": "LOW_CONFIDENCE"}}, None)
    sp = tmp_path / "s.json"
    out = build_measurement_report(db, [mid], tmp_path / "r.pdf", operator="Mehmet", branding=b, branding_path=sp)
    text = "".join(pg.extract_text() for pg in PdfReader(out).pages)
    assert "Örnek Kablo A.Ş." in text and "OK-" in text and "Ayşe Yılmaz" in text and "Onaylayan" in text
    out2 = build_validation_report(analyze_workspace(db), tmp_path / "v.pdf", branding=b, branding_path=sp)
    t2 = "".join(pg.extract_text() for pg in PdfReader(out2).pages)
    assert "-002" in t2 and "Mikrometre 2026-1" in t2
