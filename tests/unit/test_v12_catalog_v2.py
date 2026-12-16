"""Aşama 6: katalog şeması v2, geçiş (migration), JSON içe/dışa aktarım, tolerans karşılaştırması.

Testteki ürün kayıtlarının ölçüleri TEST VERİSİDİR (gerçek ürün değildir) ve yalnızca geçici veritabanına
yazılır; tohum kataloğuna eklenmez.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from catalog.catalog_db import SCHEMA_VERSION, CatalogDataError, CatalogDB
from catalog.compare import (
    Verdict,
    compare_outer_diameter,
    compare_ovality,
    compare_product,
    decide,
)
from catalog.schema import FIELD_NAMES
from core.status import MeasurementStatus
from core.types import MeasuredValue

TEST_SRC = {"manufacturer": "TEST ÜRETİCİ", "manufacturer_doc": "test-belgesi.pdf s.1",
            "data_source": "birim testi (gerçek ürün değil)"}


def _rec(**kw):
    base = {"cable_name": "N2XY 4x16 TEST", "family": "N2XY", "main_category": "ALCAK_GERILIM",
            "construction": "4x16", **TEST_SRC}
    base.update(kw)
    return base


V1_COLS = FIELD_NAMES[:FIELD_NAMES.index("notes") + 1]


def _make_v1_db(path):
    con = sqlite3.connect(path)
    cols = ", ".join(f"{c} TEXT" if c != "id" else "id TEXT PRIMARY KEY" for c in V1_COLS)
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO meta VALUES ('schema_version', '1')")
    con.execute("CREATE TABLE family (code TEXT PRIMARY KEY, alt_names TEXT, main_category TEXT NOT NULL, "
                "sub_category TEXT, note TEXT)")
    con.execute(f"CREATE TABLE product ({cols})")
    con.execute("INSERT INTO product (id, cable_name, family, main_category, outer_diameter_mm, manufacturer, "
                "manufacturer_doc, data_source) VALUES ('ESKI1', 'N2XY 1x10 ESKI', 'N2XY', 'ALCAK_GERILIM', 9.5, "
                "'X', 'd.pdf', 'eski kayıt')")
    con.commit()
    con.close()


def test_migration_from_v1_keeps_data_and_backs_up(tmp_path):
    p = tmp_path / "k.sqlite"
    _make_v1_db(p)
    db = CatalogDB(p)
    assert db.schema_version() == SCHEMA_VERSION == 2
    assert (tmp_path / "k.sqlite.v1.bak").exists()
    r = db.get("ESKI1")
    assert r is not None and float(r["outer_diameter_mm"]) == 9.5 and r["ovality_max_pct"] is None
    db.upsert(_rec(id="YENI", ovality_max_pct=8.0, screen_type="YOK"))
    db.close()
    db2 = CatalogDB(p)                                    # ikinci açılış: tekrar geçiş yok
    assert db2.count() == 2 and db2.get("YENI")["ovality_max_pct"] == 8.0


def test_seed_still_loads_under_v2():
    db = CatalogDB()
    n, errors = db.load_seed()
    assert n == 1895 and not errors                        # v0.28: 174 HES föyü + 1693 HES kataloğu + 28 ICEM


@pytest.mark.parametrize("kw, msg", [
    ({"ovality_max_pct": 150.0}, "100"),
    ({"screen_type": "ALTIN"}, "ekran"),
    ({"winding_type": "HELEZON"}, "sargı"),
    ({"iec_reference": "IEC 60502-1 " + "x" * 300}, "kopyalanmaz"),
    ({"field_sources": "{bozuk"}, "JSON"),
    ({"field_sources": {"olmayan_alan": "a"}}, "biçiminde"),
])
def test_v2_validation(kw, msg):
    db = CatalogDB()
    with pytest.raises(CatalogDataError, match=msg):
        db.upsert(_rec(**kw))


def test_v2_dimension_requires_source():
    db = CatalogDB()
    with pytest.raises(CatalogDataError, match="kaynak"):
        db.upsert({"cable_name": "X", "family": "N2XY", "main_category": "ALCAK_GERILIM", "sheath_thickness_mm": 1.8})


def test_json_roundtrip_and_csv_has_v2_columns(tmp_path):
    db = CatalogDB()
    db.upsert(_rec(id="A", outer_diameter_min_mm=17.0, outer_diameter_max_mm=19.0, ovality_max_pct=10.0,
                   winding_type="CONCENTRIC", screen_type="BAKIR_TEL", iec_reference="IEC 60502-1, madde 13",
                   field_sources={"ovality_max_pct": "test-belgesi.pdf s.2 tablo 3"}))
    js = db.export_json(tmp_path / "k.json")
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 2 and doc["products"][0]["field_sources"]["ovality_max_pct"].startswith("test")
    assert doc["products"][0]["conductor_diameter_mm"] is None          # VERİ YOK → null
    db2 = CatalogDB()
    n, errors = db2.import_json(js)
    assert n == 1 and not errors
    assert db2.get("A").data == db.get("A").data
    csv_text = db.export_csv(tmp_path / "k.csv").read_text(encoding="utf-8-sig")
    assert "İzin verilen ovalite maks (%)" in csv_text.splitlines()[0]
    db3 = CatalogDB()
    assert db3.import_csv(tmp_path / "k.csv")[0] == 1 and db3.get("A")["winding_type"] == "CONCENTRIC"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "baska"}), encoding="utf-8")
    with pytest.raises(CatalogDataError):
        db2.import_json(bad)
    bad.write_text(json.dumps({"format": "cable-vision-catalog", "schema_version": 9}), encoding="utf-8")
    with pytest.raises(CatalogDataError, match="sürüm"):
        db2.import_json(bad)


def _mm(v, U=None, unit="mm", status=MeasurementStatus.OK):
    return MeasuredValue(v, unit, status, "test", std_uncertainty=None if U is None else U / 2,
                         expanded_uncertainty=U, coverage_factor=None if U is None else 2.0, calibration_id="K")


def test_decision_rule():
    assert decide(18.0, 0.2, 17.0, 19.0) is Verdict.UYGUN
    assert decide(18.9, 0.2, 17.0, 19.0) is Verdict.BELIRSIZ
    assert decide(19.5, 0.2, 17.0, 19.0) is Verdict.UYGUN_DEGIL
    assert decide(18.0, None, 17.0, 19.0) is Verdict.UYGUN_BELIRSIZLIKSIZ
    assert decide(5.0, 1.0, None, 8.0) is Verdict.UYGUN


def test_compare_product():
    db = CatalogDB()
    db.upsert(_rec(id="R", outer_diameter_min_mm=17.0, outer_diameter_max_mm=19.0, ovality_max_pct=10.0))
    db.upsert(_rec(id="Y", cable_name="N2XY 4x10 TEST", outer_diameter_mm=15.0))   # yalnızca yaklaşık
    r, y = db.get("R"), db.get("Y")
    c = compare_outer_diameter(r, _mm(18.0, 0.1))
    assert c.verdict is Verdict.UYGUN and c.lower == 17.0 and c.limit_source == "test-belgesi.pdf s.1"
    assert compare_outer_diameter(y, _mm(15.0, 0.1)).verdict is Verdict.SINIR_YOK   # yaklaşık değer şartname değil
    px = MeasuredValue(300.0, "px", MeasurementStatus.OK, "t")
    assert compare_outer_diameter(r, px).verdict is Verdict.OLCUM_YOK
    nc = MeasuredValue.not_measured(MeasurementStatus.NOT_CALIBRATED, "t")
    assert compare_outer_diameter(r, nc).verdict is Verdict.OLCUM_YOK
    ov = compare_ovality(r, _mm(12.0, 1.0, unit="%"))
    assert ov.verdict is Verdict.UYGUN_DEGIL
    assert compare_ovality(y, _mm(3.0, 0.5, unit="%")).verdict is Verdict.SINIR_YOK
    res = compare_product(r, _mm(18.95, 0.2), _mm(4.0, None, unit="%"))
    assert [x.verdict for x in res] == [Verdict.BELIRSIZ, Verdict.UYGUN_BELIRSIZLIKSIZ]
    assert res[0].as_dict()["verdict_tr"]


def test_catalog_io_cli(tmp_path):
    from tools.catalog_io import main

    db = CatalogDB(tmp_path / "k.sqlite")
    db.upsert(_rec(id="A", outer_diameter_mm=18.0))
    db.close()
    assert main([str(tmp_path / "k.sqlite"), "--disari", str(tmp_path / "o.json")]) == 0
    assert main([str(tmp_path / "k2.sqlite"), "--iceri", str(tmp_path / "o.json")]) == 0
    assert CatalogDB(tmp_path / "k2.sqlite").get("A") is not None
    assert main([str(tmp_path / "k.sqlite"), "--disari", str(tmp_path / "o.txt")]) == 1
    assert main([str(tmp_path / "k.sqlite"), "--kapsama"]) == 0
