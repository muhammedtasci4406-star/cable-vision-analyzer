"""Katalog tablosu: arama, kategori, ölçüme uyanlar, çift tık."""

from __future__ import annotations

from catalog.cable_catalog import load_catalog
from core.status import MeasurementStatus
from core.types import MeasuredValue
from interface.catalog_panel import COLUMNS, CatalogPanel
from measurement.catalog_check import check_against_catalog


def _panel(qtbot):
    p = CatalogPanel(load_catalog())
    qtbot.addWidget(p)
    return p


def test_all_entries_shown_and_search(qtbot):
    p = _panel(qtbot)
    n = p.table.rowCount()
    assert n == len(p.catalog.entries) and len(COLUMNS) == p.table.columnCount()
    assert len(p.visible_ids()) == n
    p.search.setText("nym 3×2,5")
    ids = p.visible_ids()
    assert "NYM_3X2-5" in ids and all(i.startswith("NYM") for i in ids)
    p.search.setText("")
    idx = p.category.findData("haberlesme_koaksiyel")
    p.category.setCurrentIndex(idx)
    assert p.visible_ids() and all("KOAKSIYEL" in i for i in p.visible_ids())


def test_highlight_matches_and_double_click(qtbot):
    p = _panel(qtbot)
    measured = MeasuredValue(10.3, "mm", MeasurementStatus.LOW_CONFIDENCE, "test", expanded_uncertainty=0.1, coverage_factor=2.0, calibration_id="CAL-T")
    res = check_against_catalog(measured, p.catalog, expected_id="NYM_5X1-5", max_candidates=10_000)
    p.set_check_result(res)
    assert p._match and "NYM_5X1-5" in p._match
    p.only_matches.setChecked(True)
    assert set(p.visible_ids()) == set(p._match)
    assert str(len(p._match)) in p.count_label.text()
    row = next(r for r in range(p.table.rowCount()) if p._row_id(r) == "NYM_5X1-5")
    assert p.table.item(row, 0).font().bold()
    with qtbot.waitSignal(p.expected_selected) as sig:
        p._on_double_click(row, 0)
    assert sig.args == ["NYM_5X1-5"]
    p.set_check_result(None)
    assert p._match == {}
