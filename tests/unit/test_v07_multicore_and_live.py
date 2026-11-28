"""v0.7: gerçekçi (bulanık, renkli, birbirine değen damarlı) uç kesitlerde çoklu damar tespiti ve
canlı ölçümde kılıfın birincil nesne seçilmesi. Tüm görüntüler SENTETİKTİR."""

import math

import numpy as np
import pytest

from core.status import MeasurementStatus
from cross_section.analysis import analyze_cross_section, draw_cross_section_overlay
from cross_section.synthetic import CORE_COLORS, render_realistic_section
from image_processing.live_diameter import Roi, analyze_frame

DULL = dict(CORE_COLORS)
DULL.update({"gri": (125, 125, 122), "siyah": (55, 55, 58), "kahverengi": (60, 75, 100)})


def _match(r, tr):
    out = []
    for c in r.cores:
        t = min(tr.cores, key=lambda q: math.hypot(q.cx - c.center_px[0], q.cy - c.center_px[1]))
        out.append((c, t))
    return out


@pytest.mark.parametrize("kw", [
    dict(colors="3G"),                                                    # NYM 3G2,5: kahverengi/mavi/yeşil-sarı
    dict(colors="3x", core_ratio=0.27, envelope_shadow=0.55, blur_sigma=5, filler=(150, 152, 152),
         core_colors=DULL, solid_conductor=False),                        # v0.6'nın 1 damar bulduğu tür
    dict(colors="3x", outer_d=437, core_ratio=0.29, envelope_shadow=0.5, blur_sigma=4.8,
         filler=(150, 152, 152), center_offset=(-44, 19), seed=17),       # bulanık, küçük
    dict(colors="3G", outer_d=500, blur_sigma=3),
])
def test_realistic_three_core_section(kw):
    img, tr = render_realistic_section(**kw)
    r = analyze_cross_section(img)
    assert r.n_cores == 3, r.warnings
    assert abs(r.outer_diameter_px - tr.outer_d) < 0.01 * tr.outer_d
    for c, t in _match(r, tr):
        assert abs(c.core_diameter.value - t.core_d) < 0.04 * t.core_d
        assert c.color == t.color
    assert "3" in r.summary_tr()


@pytest.mark.parametrize("n", [2, 4, 5])
def test_realistic_other_core_counts(n):
    ratio = {2: 0.36, 4: 0.25, 5: 0.22}[n]
    img, tr = render_realistic_section(n_cores=n, outer_d=700, core_ratio=ratio, blur_sigma=3.5, seed=n)
    r = analyze_cross_section(img)
    assert r.n_cores == n


def test_envelope_circle_is_not_a_core():
    """Damar demetini saran gölge çemberi tek damar sayılmamalı (kullanıcı hatası: 593/1053 px)."""
    img, tr = render_realistic_section(colors="3x", core_ratio=0.26, envelope_shadow=0.7, blur_sigma=5,
                                       filler=(150, 152, 152), core_colors=DULL, seed=4)
    r = analyze_cross_section(img)
    env_d = 2 * (tr.cores[0].core_d / 2 / math.sin(math.pi / 3) + tr.cores[0].core_d / 2)
    assert r.n_cores == 3
    assert all(c.core_diameter.value < 0.7 * env_d for c in r.cores)


def test_cross_section_downscales_large_sections_fast_enough():
    img, _ = render_realistic_section(outer_d=1050)
    r = analyze_cross_section(img)
    assert r.n_cores == 3
    assert r.processing_ms < 4000     # CI makinesinde gevşek sınır; yerelde ~0,5–0,8 s
    over = draw_cross_section_overlay(img, r)
    assert over.shape == img.shape


def test_estimated_core_diameter_is_marked():
    """Yalıtım kenarı görünmüyorsa damar çapı komşu mesafesinden TAHMİN edilir ve böyle işaretlenir."""
    gray_core = {**CORE_COLORS, "gri": (150, 152, 152), "siyah": (150, 152, 152), "kahverengi": (150, 152, 152)}
    img, tr = render_realistic_section(colors="3x", filler=(150, 152, 152), core_colors=gray_core, blur_sigma=3,
                                       outer_d=700, seed=2)
    r = analyze_cross_section(img)
    assert r.n_cores == 3
    for c, t in _match(r, tr):
        assert c.core_diameter.method == "kesit_damar_komsu_mesafe_v1"
        assert any("TAHMİNİ" in n for n in c.core_diameter.notes)
        assert c.core_diameter.status is MeasurementStatus.LOW_CONFIDENCE
        assert abs(c.core_diameter.value - t.core_d) < 0.05 * t.core_d
    assert "TAHMİNİ" in r.summary_tr()
    assert any("TAHMİN" in w for w in r.warnings)


# ---- canlı ölçüm -----------------------------------------------------------

def test_live_prefers_cable_over_core_when_roi_fits():
    img, tr = render_realistic_section(outer_d=1050)
    r = analyze_frame(img, Roi.centered(img.shape[1], img.shape[0], 1.0))
    assert abs(r.diameter_px.value - tr.outer_d) < 2.0


def test_live_warns_when_roi_cuts_the_cable():
    img, tr = render_realistic_section(outer_d=1050)
    r = analyze_frame(img, Roi.centered(img.shape[1], img.shape[0], 0.5))
    assert r.status is MeasurementStatus.LOW_CONFIDENCE
    assert any("damar olabilir" in w for w in r.warnings)


def test_live_small_cable_unaffected():
    img, tr = render_realistic_section(outer_d=420)
    for f in (0.5, 1.0):
        r = analyze_frame(img, Roi.centered(img.shape[1], img.shape[0], f))
        assert abs(r.diameter_px.value - 420) < 2.0
        assert not any("damar olabilir" in w for w in r.warnings)
