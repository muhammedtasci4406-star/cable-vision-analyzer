import json

import pytest

from catalog.cable_catalog import DEFAULT_CATALOG_PATH, CatalogError, export_csv, load_catalog
from core.status import MeasurementStatus
from core.types import MeasuredValue
from measurement.catalog_check import CatalogMatchStatus, ExpectedCheckStatus, check_against_catalog


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


def mm(v, status=MeasurementStatus.LOW_CONFIDENCE, u=None):
    return MeasuredValue(v, "mm", status, "test", std_uncertainty=u,
                         expanded_uncertainty=(2 * u if u is not None else None),
                         coverage_factor=(2.0 if u is not None else None), calibration_id="CAL-T")


def test_catalog_loads_and_is_consistent(cat):
    assert len(cat.entries) >= 80
    families = {e.family for e in cat.entries}
    for f in ("NYA", "NYAF", "NYM (NVV)", "NYY", "N2XH", "NHXMH", "H05VV-F (TTR)", "H07RN-F", "Koaksiyel", "Veri (LAN)"):
        assert f in families
    for e in cat.entries:
        assert 0 < e.outer_diameter_min_mm <= e.outer_diameter_nominal_mm <= e.outer_diameter_max_mm
        assert e.standard and e.range_source
        assert e.verified is False  # henüz kaynakla doğrulanmadı
    assert "EKSİKSİZ DEĞİLDİR" in cat.disclaimer


def test_catalog_rejects_bad_files(tmp_path):
    raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    bad = dict(raw, entries=[dict(raw["entries"][0], outer_diameter_min_mm=99.0)])
    p = tmp_path / "k.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog(p)
    dup = dict(raw, entries=[raw["entries"][0], raw["entries"][0]])
    p.write_text(json.dumps(dup), encoding="utf-8")
    with pytest.raises(CatalogError, match="Yinelenen"):
        load_catalog(p)
    with pytest.raises(CatalogError):
        load_catalog(tmp_path / "yok.json")


def test_csv_export(cat, tmp_path):
    p = export_csv(cat, tmp_path / "k.csv")
    text = p.read_text(encoding="utf-8-sig")
    assert text.count("\n") == len(cat.entries) + 1 and "NYA 1x1,5" in text


def test_forward_match_lists_candidates_sorted(cat):
    r = check_against_catalog(mm(10.2), cat, extra_tolerance_mm=0.1)
    assert r.match_status is CatalogMatchStatus.MULTIPLE_MATCH
    ids = [c.entry.id for c in r.candidates]
    assert "NYM_5X1-5" in ids or "H05VV-F_3G2-5" in ids
    for c in r.candidates:
        assert c.entry.outer_diameter_min_mm <= 10.3 and c.entry.outer_diameter_max_mm >= 10.1
    assert r.estimated  # LOW_CONFIDENCE ölçüm → tahmini


def test_no_match(cat):
    r = check_against_catalog(mm(0.5), cat)
    assert r.match_status is CatalogMatchStatus.NO_MATCH and r.candidates == ()


def test_unique_match(cat):
    # katalogda yalnızca tek girişin kapsadığı bir çap bul
    import numpy as np
    for v in np.arange(1.0, 25.0, 0.01):
        covering = [e for e in cat.entries if e.outer_diameter_min_mm <= v <= e.outer_diameter_max_mm]
        if len(covering) == 1:
            break
    r = check_against_catalog(mm(float(v), MeasurementStatus.OK, u=0.0), cat)
    assert r.match_status is CatalogMatchStatus.UNIQUE_MATCH
    assert r.candidates[0].entry.id == covering[0].id
    assert not r.estimated


def test_expected_check_three_outcomes(cat):
    e = cat.get("NYA_1X2-5")  # 3,2–3,9 mm
    assert check_against_catalog(mm(3.5), cat, e.id).expected_status is ExpectedCheckStatus.CONSISTENT
    assert check_against_catalog(mm(3.85), cat, e.id, extra_tolerance_mm=0.1).expected_status \
        is ExpectedCheckStatus.BORDERLINE
    r = check_against_catalog(mm(6.0), cat, e.id)
    assert r.expected_status is ExpectedCheckStatus.INCONSISTENT
    assert r.expected_in_candidates is False
    assert "UYGUN DEĞİL" in r.summary_tr and r.summary_tr.startswith("TAHMİNİ")


def test_uncertainty_widens_interval(cat):
    e = cat.get("NYA_1X2-5")
    tight = check_against_catalog(mm(3.85, MeasurementStatus.OK, u=0.01), cat, e.id)
    wide = check_against_catalog(mm(3.85, MeasurementStatus.OK, u=0.05), cat, e.id)
    assert tight.expected_status is ExpectedCheckStatus.CONSISTENT
    assert wide.expected_status is ExpectedCheckStatus.BORDERLINE


def test_px_or_uncalibrated_never_compared(cat):
    px = MeasuredValue(120.0, "px", MeasurementStatus.OK, "t")
    r = check_against_catalog(px, cat, "NYA_1X2-5")
    assert r.match_status is CatalogMatchStatus.NOT_CALIBRATED and r.candidates == ()
    nc = MeasuredValue.not_measured(MeasurementStatus.NOT_CALIBRATED, "t")
    r = check_against_catalog(nc, cat, "NYA_1X2-5")
    assert r.match_status is CatalogMatchStatus.NOT_CALIBRATED
    assert r.expected_status is ExpectedCheckStatus.NOT_CALIBRATED
    nf = MeasuredValue.not_measured(MeasurementStatus.CABLE_NOT_FOUND, "t")
    assert check_against_catalog(nf, cat).match_status is CatalogMatchStatus.NOT_MEASURED


def test_result_serializable(cat):
    json.dumps(check_against_catalog(mm(7.0), cat, "NYA_1X2-5", 0.1).as_dict())
