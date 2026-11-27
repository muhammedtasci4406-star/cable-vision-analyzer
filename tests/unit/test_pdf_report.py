"""PDF rapor testleri: Türkçe yazı tipi, boş değerler (0 değil "—"), TAHMİNİ işareti, analizler."""

import json

import cv2
import numpy as np
import pytest

from reports.pdf_report import ReportError, build_measurement_report
from workspace.project_db import ProjectDB

pypdf = pytest.importorskip("pypdf")


def _mv(value, status="OK", U=None, unit="mm"):
    return {"value": value, "unit": unit, "status": status, "expanded_uncertainty": U, "notes": []}


@pytest.fixture
def db(tmp_path):
    d = ProjectDB(tmp_path / "w.sqlite")
    pid = d.ensure_default_project()
    sid = d.create_sample(pid, "NUMUNE-Ç1")
    ses = d.create_session(sid, name="Oturum 1", camera="0")
    img = np.full((240, 320, 3), 200, np.uint8)
    cv2.circle(img, (160, 120), 60, (40, 40, 40), -1)
    ip = tmp_path / "olcum.png"
    cv2.imwrite(str(ip), img)
    ov = tmp_path / "olcum_section.png"
    cv2.imwrite(str(ov), img)
    res = {"status": "OK", "kind": "ROUND", "diameter_px": _mv(120.4, unit="px"),
           "diameter_mm": _mv(12.04, status="ESTIMATED", U=0.21), "warnings": ["Düşük kontrast"],
           "stats_px": {"std": 0.3, "n": 10},
           "analyses": {"section": {"summary_tr": "Damar sayısı: 4 (kahverengi, siyah, gri, mavi)",
                                    "warnings": ["Sektör iletken desteklenmez"], "overlay_path": str(ov)},
                        "print": {"summary_tr": "Okunan metin: “N2XY 4x16”\nAile: N2XY"}}}
    cc = {"match_status": "MULTIPLE_MATCH", "candidates": [
        {"id": "n2xy-4x16", "designation": "N2XY 4x16", "family": "N2XY", "score": 0.82, "range_mm": [11.5, 13.0],
         "deviation_from_nominal_mm": -0.2, "fully_inside": True}],
          "expected_id": None, "expected_status": "NOT_SELECTED", "interval_mm": [11.83, 12.25], "notes": []}
    m1 = d.add_measurement(ses, res, cc, str(ip))
    m2 = d.add_measurement(ses, {"status": "NOT_CALIBRATED", "kind": "SIDE", "diameter_px": _mv(88.0, unit="px"),
                                 "diameter_mm": _mv(None, status="NOT_CALIBRATED")}, None, None)
    d.add_reference(sid, "dis_cap", 12.10, instrument="Kumpas")
    return d, (m1, m2)


def _text(path):
    return "\n".join(p.extract_text() for p in pypdf.PdfReader(str(path)).pages)


def test_report_contents(db, tmp_path):
    d, ids = db
    out = build_measurement_report(d, ids, tmp_path / "r.pdf", operator="Mühendis")
    raw = out.read_bytes()
    assert raw[:5] == b"%PDF-" and b"DejaVuSans" in raw          # Türkçe yazı tipi gömülü
    t = _text(out)
    assert "NUMUNE-Ç1" in t and "Mühendis" in t
    assert "12,040 ± 0,210" in t and "TAHMİNİ" in t
    assert "N2XY 4x16" in t and "olasılık değildir" in t
    assert "Damar sayısı: 4" in t and "Sektör iletken desteklenmez" in t and "Aile: N2XY" in t
    assert "Düşük kontrast" in t
    assert "— (ölçek yok)" in t                                  # mm yok: 0 yazılmaz
    assert "Referans ölçümler" in t and "Kumpas" in t
    assert len(pypdf.PdfReader(str(out)).pages) >= 4             # özet + 2 ölçüm + numune


def test_report_requires_measurements(db, tmp_path):
    d, _ = db
    with pytest.raises(ReportError):
        build_measurement_report(d, [9999], tmp_path / "x.pdf")


def test_report_survives_missing_image(db, tmp_path):
    d, (m1, _) = db
    with d.conn:
        d.conn.execute("UPDATE measurement SET image_path=? WHERE id=?", (str(tmp_path / "yok.png"), m1))
    out = build_measurement_report(d, [m1], tmp_path / "r2.pdf")
    assert "Ölçüm" in _text(out)
