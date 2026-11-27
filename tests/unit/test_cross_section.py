"""Uç kesit analizi: gerçek değeri bilinen sentetik kesitlerle damar sayısı, çaplar, renk, katalog.

Bu testler algoritmanın geometrisini doğrular; gerçek kablo başarımını göstermez.
"""

import json
import math

import numpy as np
import pytest

from catalog.catalog_db import CatalogDB
from core.status import MeasurementStatus
from cross_section.analysis import analyze_cross_section, draw_cross_section_overlay
from cross_section.synthetic import render_cross_section


def _match(res, truth):
    pairs = []
    for c in res.cores:
        t = min(truth.cores, key=lambda q: math.hypot(q.cx - c.center_px[0], q.cy - c.center_px[1]))
        pairs.append((c, t))
    return pairs


@pytest.mark.parametrize("kw", [
    dict(n_cores=2), dict(n_cores=3), dict(n_cores=4), dict(n_cores=5), dict(n_cores=4, n_reduced=1),
    dict(n_cores=4, conductor="al"), dict(n_cores=3, outer_d=200), dict(n_cores=5, outer_d=420, width=800, height=600),
])
@pytest.mark.parametrize("seed", [1, 2])
def test_core_count_diameters_and_colors(kw, seed):
    img, tr = render_cross_section(seed=seed, **kw)
    r = analyze_cross_section(img)
    assert r.n_cores == len(tr.cores)
    assert r.core_count_status is MeasurementStatus.LOW_CONFIDENCE
    assert abs(r.outer_diameter_px - tr.outer_d) < 1.0
    for c, t in _match(r, tr):
        assert abs(c.core_diameter.value - t.core_d) < 1.5
        assert c.conductor_diameter.value is not None and abs(c.conductor_diameter.value - t.conductor_d) < 1.5
        assert c.color == t.color
        assert c.core_diameter.unit == "px"


def test_single_core_counts_one_and_measures_conductor():
    img, tr = render_cross_section(1, seed=1)
    r = analyze_cross_section(img)
    assert r.n_cores == 1
    c = r.cores[0]
    assert abs(c.conductor_diameter.value - tr.cores[0].conductor_d) < 1.5


def test_reduced_neutral_is_reported():
    img, _ = render_cross_section(4, n_reduced=1, seed=1)
    r = analyze_cross_section(img)
    assert any("farklı boyutta" in w for w in r.warnings)


def test_mm_scale_area_and_catalog_matching():
    # 4 damarlı kesit, dış çap 360 px = 20,5 mm olacak ölçek → katalogda 4 damarlı ~20,5 mm kayıtlar öne çıkar
    db = CatalogDB(":memory:")
    db.load_seed()
    cat = db.match_catalog()
    img, tr = render_cross_section(4, seed=1)
    k = 20.5 / 360.0
    r = analyze_cross_section(img, mm_per_px=k, scale_id="HIZLI-ROUND-1", catalog=cat, expected_cores=4)
    assert r.outer_diameter.unit == "mm" and r.outer_diameter.value == pytest.approx(20.5, abs=0.06)
    assert r.outer_diameter.status is MeasurementStatus.LOW_CONFIDENCE
    c = r.cores[0]
    assert c.conductor_diameter.calibration_id == "HIZLI-ROUND-1"
    assert c.conductor_area_mm2 == pytest.approx(math.pi * c.conductor_diameter.value ** 2 / 4)
    assert all(0.70 * c.conductor_area_mm2 <= s <= c.conductor_area_mm2 for s in c.compatible_sections)
    top = r.catalog_matches[0]
    assert top.core_count_ok is True and top.core_count == 4
    assert top.od_score is not None and top.od_score > 0.5
    # damar sayısı tutmayanlar sonda
    assert all(m.core_count_ok is not True for m in r.catalog_matches if m.core_count not in (4, None))
    json.dumps(r.as_dict())
    assert "Katalogda damar sayısı tutan" in r.summary_tr()


def test_expected_core_mismatch_warns():
    img, _ = render_cross_section(3, seed=2)
    r = analyze_cross_section(img, expected_cores=4)
    assert any("Beklenen damar sayısı 4, bulunan 3" in w for w in r.warnings)


def test_no_cable_and_low_contrast_sheath():
    blank = np.full((300, 400, 3), 180, np.uint8)
    r = analyze_cross_section(blank)
    assert r.status is MeasurementStatus.CABLE_NOT_FOUND and r.n_cores is None
    img, _ = render_cross_section(4, background=(60, 60, 60), seed=1)
    r = analyze_cross_section(img)
    assert any("zeminden farklı bir katman" in w for w in r.warnings)
    over = draw_cross_section_overlay(img, r)
    assert over.shape == img.shape
