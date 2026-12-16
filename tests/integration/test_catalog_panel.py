"""Katalog ekranı: SQLite kayıtları, arama, kategori, ölçüme uyanlar, ayrıntı, içe/dışa aktarma."""

from __future__ import annotations

import pytest

from catalog.catalog_db import CatalogDB
from catalog.schema import VERI_YOK
from core.status import MeasurementStatus
from core.types import MeasuredValue
from interface.catalog_panel import COL_SCORE, COLUMNS, CatalogPanel
from measurement.catalog_check import check_against_catalog

N2XY_4X16 = "HES_KABLO_N2XY_4X16_0-6_1_KV"


@pytest.fixture
def panel(qtbot):
    db = CatalogDB()
    db.load_seed()
    p = CatalogPanel(db, db.match_catalog())
    qtbot.addWidget(p)
    return p


def test_all_records_shown_search_and_filters(panel):
    p = panel
    assert p.table.rowCount() == p.db.count() > 100 and p.table.columnCount() == len(COLUMNS)
    p.search.setText("n2xy 4×16")
    ids = p.visible_ids()
    assert N2XY_4X16 in ids and all("N2XY" in i for i in ids)
    p.search.setText("")
    p.category.setCurrentIndex(p.category.findData("ORTA_GERILIM"))
    assert p.visible_ids() == []          # henüz kaynaklı OG kaydı yok
    p.category.setCurrentIndex(0)
    p.manufacturer.setCurrentIndex(p.manufacturer.findData("HES Kablo"))
    assert len(p.visible_ids()) == len(p.db.products(manufacturer="HES Kablo")) > 1800
    assert "Henüz kaynaklı verisi olmayan aileler" in p.coverage_label.text() and "H07RN-F" in p.coverage_label.text()


def test_details_show_veri_yok_and_source(panel):
    html = panel.details_html(N2XY_4X16)
    assert VERI_YOK in html                       # damar çapı vb. föyde yok
    assert "hes.com.tr" in html and "20,5" in html


def test_highlight_scores_and_double_click(qtbot, panel):
    p = panel
    measured = MeasuredValue(20.5, "mm", MeasurementStatus.LOW_CONFIDENCE, "test", expanded_uncertainty=0.1,
                             coverage_factor=2.0, calibration_id="CAL-T")
    res = check_against_catalog(measured, p.catalog, expected_id=N2XY_4X16, max_candidates=10_000)
    p.set_check_result(res)
    assert N2XY_4X16 in p._match
    p.only_matches.setChecked(True)
    assert set(p.visible_ids()) == set(p._match)
    row = next(r for r in range(p.table.rowCount()) if p._row_id(r) == N2XY_4X16)
    assert p.table.item(row, 0).font().bold()
    assert p.table.item(row, COL_SCORE).text() == "%100"
    with qtbot.waitSignal(p.expected_selected) as sig:
        p._on_double_click(row, 0)
    assert sig.args == [N2XY_4X16]
    p.set_check_result(None)
    assert p._match == {}


def test_import_export_roundtrip(qtbot, panel, tmp_path):
    p = panel
    xlsx = p.export_file(tmp_path / "k.xlsx")
    csvp = p.export_file(tmp_path / "k.csv")
    assert xlsx.exists() and VERI_YOK in csvp.read_text(encoding="utf-8-sig")
    db2 = CatalogDB()
    p2 = CatalogPanel(db2, db2.match_catalog())
    qtbot.addWidget(p2)
    with qtbot.waitSignal(p2.catalog_changed):
        n, errors = p2.import_file(xlsx)
    assert errors == [] and n == p.db.count()
    assert db2.get(N2XY_4X16)["outer_diameter_mm"] == 20.5
    assert db2.get(N2XY_4X16)["conductor_diameter_mm"] is None     # VERİ YOK geri NULL olur
