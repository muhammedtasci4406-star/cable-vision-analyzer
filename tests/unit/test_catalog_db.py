"""SQLite katalog: kaynak zorunluluğu, VERİ YOK, üretici bazlı kayıt, içe/dışa aktarma, eşleştirme."""

from __future__ import annotations

import pytest

from catalog.catalog_db import CatalogDataError, CatalogDB, make_id, normalize_record
from catalog.schema import FAMILIES, VERI_YOK, MainCategory
from core.status import MeasurementStatus
from core.types import MeasuredValue
from measurement.catalog_check import check_against_catalog, diameter_consistency_score

BASE = dict(cable_name="N2XY 4x16", family="N2XY", main_category="ALCAK_GERILIM", construction="4x16",
            cross_section_mm2="16", core_count="4", outer_diameter_mm="20,5", outer_diameter_kind="YAKLASIK",
            manufacturer="Üretici A", manufacturer_doc="a.pdf s.1", data_source="test")


@pytest.fixture
def seeded():
    db = CatalogDB()
    n, errors = db.load_seed()
    assert errors == [] and n > 100
    return db


def test_families_cover_user_list_and_categories_are_separate():
    codes = {f.code: f for f in FAMILIES}
    for c in ("NYA", "NYM", "N2XY", "N2XH FE180", "NA2XY", "N2XSY", "NA2XS(F)2Y", "YXC8VZ3V",
              "YE3S(AL)E", "2XS(FL)2Y", "CAT6A", "RG59", "LIYCY", "H1Z2Z2-K", "H07RN-F"):
        assert c in codes
    assert codes["H07RN-F"].main_category is MainCategory.EK      # enerji kablolarıyla karışmaz
    assert codes["N2XSY"].main_category is MainCategory.ORTA_GERILIM


def test_dimension_without_source_is_rejected():
    db = CatalogDB()
    with pytest.raises(CatalogDataError, match="kaynak eksik"):
        db.upsert(dict(BASE, manufacturer_doc=""))
    # ölçüsüz kayıt kaynaksız eklenebilir (yalnız tanım)
    db.upsert(dict(cable_name="N2XSY 1x95/16 12/20 kV", family="N2XSY", main_category="ORTA_GERILIM",
                   rated_voltage="12/20 kV"))
    assert db.count() == 1


def test_missing_fields_are_null_and_shown_as_veri_yok():
    db = CatalogDB()
    pid = db.upsert(dict(BASE, conductor_diameter_mm=VERI_YOK))
    p = db.get(pid)
    assert p["conductor_diameter_mm"] is None and p.display("conductor_diameter_mm") == VERI_YOK
    assert p["outer_diameter_mm"] == 20.5 and p.display("outer_diameter_mm") == "20,5"


def test_same_cable_from_two_manufacturers_are_separate_records():
    db = CatalogDB()
    a = db.upsert(BASE)
    b = db.upsert(dict(BASE, manufacturer="Üretici B", outer_diameter_mm="21,3"))
    assert a != b and db.count() == 2
    ods = sorted(e.outer_diameter_nominal_mm for e in db.match_catalog().entries)
    assert ods == [20.5, 21.3]


def test_validation_errors():
    with pytest.raises(CatalogDataError):
        normalize_record(dict(BASE, main_category="YOK"))
    with pytest.raises(CatalogDataError):
        normalize_record(dict(BASE, outer_diameter_min_mm="22", outer_diameter_max_mm="21"))
    with pytest.raises(CatalogDataError):
        normalize_record(dict(BASE, outer_diameter_mm="-1"))
    db = CatalogDB()
    with pytest.raises(CatalogDataError, match="kategorisinde"):
        db.upsert(dict(BASE, main_category="EK"))
    with pytest.raises(CatalogDataError, match="Bilinmeyen aile"):
        db.upsert(dict(BASE, family="XYZ"))


def test_seed_is_from_manufacturer_documents(seeded):
    for p in seeded.products():
        assert p["manufacturer"] and p["manufacturer_doc"] and p["data_source"]
        assert p["verification"] == "KAYNAKTAN_AKTARILDI"
    p = seeded.get("HES_KABLO_N2XY_4X16_0-6_1_KV")
    assert p["outer_diameter_mm"] == 20.5 and p["core_count"] == 4 and "152.pdf" in p["manufacturer_doc"]
    assert p["core_outer_diameter_mm"] is None and p["conductor_diameter_mm"] is None
    assert seeded.get("HES_KABLO_N2XY_3X16+10_0-6_1_KV")["core_count"] == 4
    cov = {c["code"]: c["n"] for c in seeded.coverage()}
    assert cov["N2XY"] > 0 and cov["NYM"] > 0 and cov["H07RN-F"] == 0      # v0.28: NYM HES kataloğundan


def test_csv_and_xlsx_roundtrip(seeded, tmp_path):
    for name in ("k.csv", "k.xlsx"):
        path = tmp_path / name
        (seeded.export_csv if name.endswith("csv") else seeded.export_xlsx)(path)
        db2 = CatalogDB()
        n, errors = (db2.import_csv if name.endswith("csv") else db2.import_xlsx)(path)
        assert errors == [] and n == seeded.count()
        for p in seeded.products():
            assert db2.get(p.id).data == p.data


def test_import_reports_bad_rows(tmp_path):
    path = tmp_path / "k.csv"
    path.write_text("Kablo adı;Aile;Kablo kategorisi;Kablo dış çapı (mm);Üretici;Üretici teknik dokümanı;Veri kaynağı\n"
                    "N2XY 3x2,5;N2XY;ALCAK_GERILIM;12;X;x.pdf;föy\n"
                    "N2XY 3x4;N2XY;ALCAK_GERILIM;13;;;\n", encoding="utf-8-sig")
    db = CatalogDB()
    n, errors = db.import_csv(path)
    assert n == 1 and len(errors) == 1 and "Satır 3" in errors[0]


def test_match_catalog_tolerance_is_labelled_as_assumption(seeded):
    cat = seeded.match_catalog()
    e = next(x for x in cat.entries if x.id == "HES_KABLO_N2XY_4X16_0-6_1_KV")
    assert e.outer_diameter_min_mm == pytest.approx(20.5 - 1.025)
    assert "varsayım" in e.range_source and "HES Kablo" in e.designation


def test_consistency_score_and_ranking(seeded):
    cat = seeded.match_catalog()
    e = next(x for x in cat.entries if x.id == "HES_KABLO_N2XY_4X16_0-6_1_KV")
    assert diameter_consistency_score(20.5, 0.0, e) == pytest.approx(1.0)
    assert diameter_consistency_score(e.outer_diameter_max_mm, 0.0, e) == pytest.approx(0.135, abs=0.01)
    m = MeasuredValue(20.5, "mm", MeasurementStatus.OK, "t", std_uncertainty=0.05, expanded_uncertainty=0.1,
                      coverage_factor=2.0, calibration_id="CAL")
    r = check_against_catalog(m, cat, max_candidates=100)
    assert r.candidates[0].score >= r.candidates[-1].score
    assert any(c.entry.id == "HES_KABLO_N2XY_4X16_0-6_1_KV" and c.score > 0.95 for c in r.candidates)


def test_make_id_is_stable():
    assert make_id("HES Kablo", "N2XY", "4x16", "0,6/1 kV") == "HES_KABLO_N2XY_4X16_0-6_1_KV"
