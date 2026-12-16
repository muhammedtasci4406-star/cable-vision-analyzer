"""v0.28: ölçülen çaptan tahmini kablo + genişletilmiş kaynaklı katalog."""

import csv
from pathlib import Path

import pytest

from catalog.catalog_db import SEED_DIR, CatalogDB, open_default_db
from core.status import MeasurementStatus
from core.types import UNIT_MM, MeasuredValue
from measurement.cable_estimate import EstimateStatus, EstimateTracker, estimate_cable
from measurement.catalog_check import check_against_catalog


def _mm(v, u=0.1, status=MeasurementStatus.OK):
    return MeasuredValue(v, UNIT_MM, status, "test", expanded_uncertainty=u, calibration_id="T1", coverage_factor=2.0)


@pytest.fixture(scope="module")
def catalog():
    db = CatalogDB()
    _, errors = db.load_seed()
    assert errors == []
    yield db.match_catalog()
    db.close()


def test_seed_files_have_sources_and_new_families():
    files = sorted(p.name for p in Path(SEED_DIR).glob("*.csv"))
    assert {"hes_katalog_ag_2026.csv", "icem_harmonize_2026.csv"} <= set(files)
    for name in ("hes_katalog_ag_2026.csv", "icem_harmonize_2026.csv"):
        with open(Path(SEED_DIR) / name, encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh, delimiter=";"))
        assert rows
        for r in rows:
            assert r["Üretici"] and r["Üretici teknik dokümanı"].startswith("https://") and r["Veri kaynağı"]


def test_catalog_counts_and_common_cables(catalog):
    fams = {e.family for e in catalog.entries}
    assert len(catalog.entries) >= 1800
    assert {"NYA", "NYAF", "NYM", "TTR", "NYY", "N2XH", "H07Z1-U", "NAYY"} <= fams
    nym = [e for e in catalog.entries if e.family == "NYM" and e.construction == "3x2,5 RE"]
    assert len(nym) == 1 and nym[0].outer_diameter_nominal_mm == pytest.approx(10.5)   # HES Katalog s.11
    assert "Katalog.pdf (PDF s.11)" in nym[0].source and nym[0].manufacturer == "HES Kablo"
    ttr = [e for e in catalog.entries if e.manufacturer == "I.C.E.M. Snc" and e.construction == "3G1,5"]
    assert len(ttr) == 1 and (ttr[0].outer_diameter_min_mm, ttr[0].outer_diameter_max_mm) == (7.4, 9.4)


def test_existing_database_gets_new_seed_files_without_overwriting(tmp_path):
    p = tmp_path / "k.db"
    db = CatalogDB(p)
    db.import_csv(Path(SEED_DIR) / "hes_0-6_1kv_xlpe.csv")
    first = db.products()[0]
    db.conn.execute("UPDATE product SET notes='kullanıcı notu' WHERE id=?", (first.id,))
    db.conn.commit()
    n_old = db.count()
    db.close()
    db = open_default_db(p)
    assert db.count() > n_old + 1500
    assert db.get(first.id)["notes"] == "kullanıcı notu"          # kullanıcı düzenlemesi korunur
    assert all(db.seed_status().values())
    n = db.count()
    db.delete(first.id)                                          # silinen kayıt geri gelmez
    db.close()
    db = open_default_db(p)
    assert db.count() == n - 1
    db.close()


def test_estimate_nym_like_diameter(catalog):
    chk = check_against_catalog(_mm(10.5), catalog, max_candidates=10_000)
    est = estimate_cable(chk)
    assert est.best is not None and est.n_types >= 2
    assert est.status in (EstimateStatus.BELIRSIZ, EstimateStatus.AYIRT_EDICI)
    assert est.short_text().startswith("Tahmini kablo: ")
    titles = {r.title for r in est.rows}
    assert any(t.startswith("NYM 3x2,5") for t in titles) or est.n_types > len(est.rows)
    # aynı aile+yapı farklı üreticilerde tek satır
    keys = [(r.family, r.construction.replace(" ", "").upper()) for r in est.rows]
    assert len(keys) == len(set(keys))
    d = est.as_dict()
    assert d["rows"][0]["title"] == est.best.title and d["status"] == est.status.value


def test_estimate_family_filter_and_merge(catalog):
    chk = check_against_catalog(_mm(8.4, 0.05), catalog, max_candidates=10_000)
    est = estimate_cable(chk, family_filter=("TTR",))
    assert est.best is not None and {r.family for r in est.rows} == {"TTR"}
    merged = [r for r in est.rows if len(r.manufacturers) > 1]
    assert merged, "HES ve ICEM TTR/H05VV-F kayıtları aynı satırda birleşmeli"
    assert "Aile süzgeci: TTR" in est.notes


def test_estimate_statuses_without_scale_or_match(catalog):
    no_scale = check_against_catalog(MeasuredValue(None, UNIT_MM, MeasurementStatus.NOT_CALIBRATED, "test"), catalog)
    e = estimate_cable(no_scale)
    assert e.status is EstimateStatus.OLCEK_YOK and e.best is None and "ölçek" in e.short_text()
    none = check_against_catalog(_mm(400.0), catalog)
    assert estimate_cable(none).status is EstimateStatus.KATALOGDA_YOK
    assert estimate_cable(None).status is EstimateStatus.OLCUM_YOK


def test_estimate_scale_not_verified_is_flagged(catalog):
    chk = check_against_catalog(_mm(10.5, status=MeasurementStatus.LOW_CONFIDENCE), catalog, max_candidates=10_000)
    est = estimate_cable(chk)
    assert est.estimated_scale and "ölçek doğrulanmamış" in est.short_text()


def test_tracker_requires_repeated_same_estimate(catalog):
    chk = check_against_catalog(_mm(10.5), catalog, max_candidates=10_000)
    est = estimate_cable(chk)
    other = estimate_cable(check_against_catalog(_mm(20.0), catalog, max_candidates=10_000))
    t = EstimateTracker(stable_after=3)
    assert not t.update(est) and not t.update(est) and t.update(est)
    assert not t.update(other)
    t.reset()
    assert t.count == 0
