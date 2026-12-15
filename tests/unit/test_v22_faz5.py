"""CVA 1.0 Faz 5: kalite kararı (GEÇ / UYARI / KAL / DOĞRULANMADI), kalibrasyon ve veri kapıları, damar sayısı ve
kalınlık karşılaştırması, kaynaklı kurallar, dış kılıf kalınlığı.

Ürün kayıtları TEST VERİSİDİR (gerçek ürün değil); görüntüler SENTETİKTİR."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from calibration.record import CalibrationRecord
from calibration.scale import fit_pin_regression
from calibration.scale_model import ScaleCalibration, ShapeKind
from calibration.validity import CalibrationValidity
from catalog.catalog_db import CatalogDB
from catalog.compare import Verdict, compare_core_count, compare_min_thickness
from core.status import MeasurementStatus
from core.types import MeasuredValue
from measurement.production import Verdict as PVerdict
from quality_control.evaluate import evaluate_product, thickness_value
from quality_control.qc import CalibrationGate, QcCounters, QcStatus, evaluate, from_comparison, from_production
from quality_control.rules import RuleError, ThicknessRule, load_rules, save_rules

SRC = {"manufacturer": "TEST ÜRETİCİ", "manufacturer_doc": "test-belgesi.pdf s.1",
       "data_source": "birim testi (gerçek ürün değil)"}
REG = fit_pin_regression([2, 5, 10, 20], [20.1, 50.0, 100.2, 199.9], 0.001)
GOOD = CalibrationGate("KAL-OK", True, True)
QUICK = CalibrationGate.from_scale(ScaleCalibration.from_reference(10.0, 200.0, ShapeKind.SIDE))
RULE_I = ThicknessRule("insulation", 0.9, 0.1, "TEST KURALI (birim testi)")
RULE_S = ThicknessRule("sheath", 0.85, 0.1, "TEST KURALI (birim testi)")


def _db():
    db = CatalogDB()
    db.upsert({"id": "R", "cable_name": "N2XY 4x16 TEST", "family": "N2XY", "main_category": "ALCAK_GERILIM",
               "outer_diameter_min_mm": 17.0, "outer_diameter_max_mm": 19.0, "core_count": 4,
               "insulation_thickness_mm": 0.7, "sheath_thickness_mm": 1.8, **SRC})
    db.upsert({"id": "Y", "cable_name": "N2XY 4x10 TEST", "family": "N2XY", "main_category": "ALCAK_GERILIM",
               "outer_diameter_mm": 15.0, **SRC})
    return db


def _mm(v, U=0.1, status=MeasurementStatus.OK):
    return MeasuredValue(v, "mm", status, "test", std_uncertainty=U / 2, expanded_uncertainty=U,
                         coverage_factor=2.0, calibration_id="KAL-OK")


# ---------------------------------------------------------------- kapılar


def test_gate_from_scale_and_validity():
    assert not CalibrationGate.from_scale(None).mm_allowed
    q = QUICK
    assert q.mm_allowed and not q.validated and "hızlı" in " ".join(q.reasons).lower()
    rec = CalibrationRecord("KAL-G", "SIDE", {"width": 800, "height": 600}, REG, None, 200.0)
    full = rec.to_scale()
    assert CalibrationGate.from_scale(full, CalibrationValidity("GECERLI", (), "KAL-G")).validated
    warn = CalibrationGate.from_scale(full, CalibrationValidity("UYARI", ("kamera uyumu denetlenmedi",), "KAL-G"))
    assert warn.mm_allowed and not warn.validated
    bad = CalibrationGate.from_scale(full, CalibrationValidity("GECERSIZ", ("çözünürlük farklı",), "KAL-G"))
    assert not bad.mm_allowed and not bad.validated


@pytest.mark.parametrize("value,gate,want", [
    (18.0, GOOD, QcStatus.PASS), (20.0, GOOD, QcStatus.FAIL), (18.97, GOOD, QcStatus.WARNING),
    (18.0, QUICK, QcStatus.UNVERIFIED), (20.0, QUICK, QcStatus.WARNING), (18.0, CalibrationGate.none(),
                                                                         QcStatus.UNVERIFIED)])
def test_diameter_decision_with_gate(value, gate, want):
    rep = evaluate_product(_db().get("R"), _mm(value), gate=gate)
    assert rep.checks[0].status is want
    assert rep.overall is want
    if gate is not GOOD and want is not QcStatus.FAIL:
        assert rep.overall is not QcStatus.PASS


def test_no_limit_never_passes():
    rep = evaluate_product(_db().get("Y"), _mm(15.0), gate=GOOD)
    assert rep.checks[0].status is QcStatus.UNVERIFIED and rep.overall is QcStatus.UNVERIFIED
    assert "sınır" in rep.summary_tr().lower()
    assert evaluate_product(None, _mm(15.0), gate=GOOD).overall is QcStatus.UNVERIFIED
    assert evaluate((), GOOD).overall is QcStatus.UNVERIFIED


def test_mapping_without_uncertainty_and_low_confidence():
    db = _db()
    no_u = MeasuredValue(18.0, "mm", MeasurementStatus.OK, "t", calibration_id="KAL-OK")
    assert evaluate_product(db.get("R"), no_u, gate=GOOD).checks[0].status is QcStatus.WARNING
    low = _mm(18.0, status=MeasurementStatus.LOW_CONFIDENCE)
    chk = evaluate_product(db.get("R"), low, gate=GOOD).checks[0]
    assert chk.status is QcStatus.WARNING and any("düşük güvenli" in r for r in chk.reasons)


def test_production_mapping():
    assert from_production(PVerdict.PASS, GOOD)[0] is QcStatus.PASS
    assert from_production(PVerdict.PASS, QUICK)[0] is QcStatus.UNVERIFIED
    assert from_production(PVerdict.FAIL, QUICK)[0] is QcStatus.WARNING
    assert from_production(PVerdict.FAIL, GOOD)[0] is QcStatus.FAIL
    assert from_production(PVerdict.UNCERTAIN, GOOD)[0] is QcStatus.WARNING
    assert from_production(PVerdict.NO_SPEC, GOOD)[0] is QcStatus.UNVERIFIED
    assert from_production(PVerdict.NO_MM, GOOD)[0] is QcStatus.UNVERIFIED
    c = QcCounters()
    for s in (QcStatus.PASS, QcStatus.PASS, QcStatus.FAIL, QcStatus.UNVERIFIED):
        c.add(s)
    assert c.text_tr() == "Toplam 4 · GEÇ 2 · UYARI 0 · KAL 1 · DOĞRULANMADI 1 · verim %50.0"


# ---------------------------------------------------------------- damar sayısı, kalınlık


def test_core_count_comparison():
    p = _db().get("R")
    assert compare_core_count(p, 4).verdict is Verdict.UYGUN_BELIRSIZLIKSIZ        # doğrulanmamış sayım
    assert compare_core_count(p, 3).verdict is Verdict.BELIRSIZ
    assert compare_core_count(p, 4, low_confidence=False).verdict is Verdict.UYGUN
    assert compare_core_count(p, 3, low_confidence=False).verdict is Verdict.UYGUN_DEGIL
    assert compare_core_count(p, None).verdict is Verdict.OLCUM_YOK
    assert compare_core_count(_db().get("Y"), 4).verdict is Verdict.SINIR_YOK
    ch = from_comparison(compare_core_count(p, 4), "Damar sayısı", GOOD)
    assert ch.status is QcStatus.WARNING                         # otomatik sayım tek başına GEÇ vermez


def test_min_thickness_needs_sourced_rule():
    p = _db().get("R")
    c = compare_min_thickness(p, "insulation", _mm(0.60, 0.02))
    assert c.verdict is Verdict.SINIR_YOK and "nominal değer sınır değildir" in c.notes[0]
    c = compare_min_thickness(p, "insulation", _mm(0.60, 0.02), RULE_I)
    assert c.lower == pytest.approx(0.9 * 0.7 - 0.1) and c.verdict is Verdict.UYGUN
    assert "TEST KURALI" in c.limit_source
    assert compare_min_thickness(p, "insulation", _mm(0.50, 0.02), RULE_I).verdict is Verdict.UYGUN_DEGIL
    assert compare_min_thickness(p, "insulation", _mm(0.53, 0.02), RULE_I).verdict is Verdict.BELIRSIZ
    assert compare_min_thickness(_db().get("Y"), "sheath", _mm(1.5), RULE_S).verdict is Verdict.SINIR_YOK


def test_rules_require_source_and_roundtrip(tmp_path):
    with pytest.raises(RuleError):
        ThicknessRule("insulation", 0.9, 0.1, "  ")
    with pytest.raises(RuleError):
        ThicknessRule("jacket", 0.9, 0.1, "x")
    with pytest.raises(RuleError):
        ThicknessRule("sheath", 1.2, 0.1, "x")
    assert load_rules(tmp_path) == {}
    save_rules(tmp_path, {"insulation": RULE_I, "sheath": RULE_S})
    assert load_rules(tmp_path) == {"insulation": RULE_I, "sheath": RULE_S}
    (tmp_path / "qc_kurallari.json").write_text("{bozuk", "utf-8")
    with pytest.raises(RuleError):
        load_rules(tmp_path)


# ---------------------------------------------------------------- dış kılıf + uçtan uca


@pytest.mark.parametrize("n", [1, 3, 4])
def test_sheath_thickness_synthetic(n):
    from cross_section.synthetic import render_cross_section
    from measurement.radial_thickness import sheath_thickness

    img, t = render_cross_section(n_cores=n)
    R = t.outer_d / 2
    rt = sheath_thickness(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (t.cx + 1, t.cy, R + 1))
    want = R * 0.16
    assert rt.t_mean_px == pytest.approx(want, abs=0.6)
    assert rt.t_min_px == pytest.approx(want, abs=0.8)
    assert rt.n_rays == 360 and rt.coverage > 0.85


def test_sheath_thickness_fails_loudly_on_uniform_jacket():
    from measurement.radial_thickness import ThicknessError, sheath_thickness

    img = np.full((400, 400), 200, np.uint8)
    cv2.circle(img, (200, 200), 150, 60, -1, cv2.LINE_AA)            # kılıf ile içi aynı renk
    img = cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.float32)
    with pytest.raises(ThicknessError):
        sheath_thickness(img, (200, 200, 150))


def test_end_to_end_section_report():
    from cross_section.analysis import analyze_cross_section
    from cross_section.synthetic import render_cross_section

    img, t = render_cross_section(n_cores=4)
    sc = ScaleCalibration(mm_per_px=0.05, calibration_id="KAL-OK", kind=ShapeKind.ROUND, method="PIN_REGRESSION")
    res = analyze_cross_section(img, scale=sc)
    assert res.sheath is not None and res.sheath["mm"]["t_min_mm"] is not None
    assert "Dış kılıf kalınlığı" in res.summary_tr() and res.as_dict()["sheath"]["n_rays"] == 360
    tv = thickness_value(res.sheath)
    assert tv.unit == "mm" and tv.calibration_id == "KAL-OK"
    db = CatalogDB()
    od = res.outer_diameter.value
    db.upsert({"id": "S", "cable_name": "TEST 4 damar", "family": "N2XY", "main_category": "ALCAK_GERILIM",
               "outer_diameter_min_mm": od - 1.0, "outer_diameter_max_mm": od + 1.0, "core_count": 4,
               "insulation_thickness_mm": 0.5, "sheath_thickness_mm": tv.value, **SRC})
    p = db.get("S")
    rep = evaluate_product(p, section=res, gate=GOOD)
    keys = [c.key for c in rep.checks]
    assert keys[:3] == ["outer_diameter", "ovality", "core_count"] and "sheath_min" in keys
    # kural yok → kalınlıklar DOĞRULANMADI (bilgi); damar sayımı doğrulanmamış → genel en iyi UYARI
    assert all(c.status is QcStatus.UNVERIFIED and not c.required for c in rep.checks if c.key.endswith("_min")
               or "_min_" in c.key)
    assert rep.overall is QcStatus.WARNING
    rep2 = evaluate_product(p, section=res, gate=GOOD, rules={"sheath": RULE_S})
    sh = [c for c in rep2.checks if c.key == "sheath_min"][0]
    assert sh.status is QcStatus.PASS and sh.lower == pytest.approx(0.85 * tv.value - 0.1)
    d = rep2.as_dict()
    assert d["overall"] == rep2.overall.value and len(d["checks"]) == len(rep2.checks)
