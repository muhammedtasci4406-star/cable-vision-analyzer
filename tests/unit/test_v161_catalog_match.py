"""v0.16.1: katalog eşleşmesinde damar sayısıyla süzme ve en iyi aday."""

from dataclasses import replace

from catalog.cable_catalog import Catalog, CatalogEntry
from core.status import MeasurementStatus
from core.types import MeasuredValue
from measurement.catalog_check import CatalogMatchStatus, check_against_catalog


def _e(i, nom, cores):
    return CatalogEntry(id=i, family="N2XY", designation=i, construction="", description="", standard="",
                        voltage="", category="", outer_diameter_nominal_mm=nom,
                        outer_diameter_min_mm=nom * 0.95, outer_diameter_max_mm=nom * 1.05,
                        range_source="±%5", verified=False, core_count=cores)


CAT = Catalog("t", "1", "", (_e("3x2,5", 10.0, 3), _e("4x1,5", 10.1, 4), _e("bilinmiyor", 10.05, None),
                             _e("5x1,5", 13.0, 5)))


def _mm(v):
    return MeasuredValue(value=v, unit="mm", status=MeasurementStatus.LOW_CONFIDENCE, method="t",
                         std_uncertainty=0.05, expanded_uncertainty=0.1, coverage_factor=2.0,
                         calibration_id="test")


def test_without_core_count_all_diameter_matches_listed():
    r = check_against_catalog(_mm(10.0), CAT)
    assert r.match_status is CatalogMatchStatus.MULTIPLE_MATCH
    assert {c.entry.id for c in r.candidates} == {"3x2,5", "4x1,5", "bilinmiyor"}
    assert r.best.entry.id == "3x2,5" and r.core_count is None and r.excluded_by_cores == 0


def test_core_count_excludes_conflicting_and_ranks_unknown_last():
    r = check_against_catalog(_mm(10.08), CAT, core_count=3)
    ids = [c.entry.id for c in r.candidates]
    assert ids == ["3x2,5", "bilinmiyor"]          # 4 damarlı elendi; VERİ YOK kalır ama sonda
    assert r.excluded_by_cores == 1 and r.core_count == 3
    assert any("3 damar" in n for n in r.notes)
    d = r.as_dict()
    assert d["core_count"] == 3 and d["excluded_by_cores"] == 1


def test_core_count_can_leave_no_match():
    only = Catalog("t", "1", "", (_e("4x1,5", 10.1, 4),))
    r = check_against_catalog(_mm(10.1), only, core_count=3)
    assert r.match_status is CatalogMatchStatus.NO_MATCH and r.best is None and r.excluded_by_cores == 1
