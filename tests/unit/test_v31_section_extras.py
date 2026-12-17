"""v0.31: HD 308 S2 renk kodu, altı noktalı kalınlık, iletken sınıfı, silindir açma."""

import math

import numpy as np
import pytest

from catalog.conductor_class import conductor_class, from_designation
from cross_section.core_code import core_code
from cross_section.six_point import from_ring_dict, six_point
from ocr.unwrap import unwrap_band


@pytest.mark.parametrize("colors,code", [
    (["kahverengi", "mavi", "yeşil-sarı"], "3G"),
    (["siyah", "kahverengi", "gri"], "3X"),
    (["kahverengi", "siyah", "gri", "yeşil-sarı"], "4G"),
    (["mavi", "kahverengi", "siyah", "gri"], "4X"),
    (["yeşil-sarı", "mavi", "kahverengi", "siyah", "gri"], "5G"),
    (["mavi", "kahverengi", "siyah", "gri", "siyah"], "5X"),
    (["mavi", "kahverengi"], "2X"),
])
def test_hd308_codes(colors, code):
    r = core_code(colors)
    assert r.status == "UYGUN" and r.code == code and code in r.text_tr()


def test_hd308_mismatch_missing_and_out_of_scope():
    assert core_code(["kahverengi", "siyah", "mavi"]).status == "UYUSMUYOR"
    assert core_code(["kahverengi", None, "gri"]).status == "EKSIK"
    assert core_code(["siyah"] * 7).status == "KAPSAM_DISI"
    assert core_code(["yeşil sarı", "mavi"]).status == "UYUSMUYOR"     # 2 damarda PE dizisi yok


def test_six_point_starts_at_thinnest_and_reads_every_60deg():
    ang = np.arange(360.0)
    t = 1.0 + 0.2 * np.cos(np.radians(ang - 200.0))      # en ince nokta 20°
    sp = six_point(ang, t)
    assert sp.angles_deg[0] == pytest.approx(20.0)
    assert sp.angles_deg[3] == pytest.approx(200.0)
    assert sp.minimum == pytest.approx(0.8, abs=1e-3) and sp.values[3] == pytest.approx(1.2, abs=1e-3)
    assert sp.mean == pytest.approx(1.0, abs=1e-3)
    assert sp.concentricity == pytest.approx(0.8 / 1.2, abs=1e-3)
    t2 = t.copy()
    t2[95:106] = np.nan                                   # 80° ve 140° civarı... yalnız 100° boş
    sp2 = six_point(ang, t2, start_deg=40.0)
    assert sp2.values[1] is None and "1 okuma" in sp2.note
    with pytest.raises(ValueError):
        six_point([], [])


def test_six_point_from_ring_dict_mm():
    ang = list(range(360))
    ring = {"angles_deg": ang, "thickness_px": [10.0] * 360, "t_min_angle_deg": 0.0, "t_mean_px": 10.0,
            "mm": {"t_mean_mm": 0.8}}
    sp = from_ring_dict(ring)
    assert sp.unit == "mm" and sp.mean == pytest.approx(0.8)
    assert from_ring_dict({"t_min_px": 1}) is None


def test_conductor_class_from_name_and_camera():
    assert from_designation("H05VV-F 3G1,5") == (5,)
    assert from_designation("H07V-U 1x2,5") == (1,)
    assert from_designation("NYM 3x2,5 RE") == (1,)
    assert from_designation("NYY 4x16 RM") == (2,)
    assert from_designation("N2XH 3x2,5") == ()
    flex = conductor_class("H05VV-F 3G1,5", "TELLI")
    assert flex.classes == (5,) and flex.ferrule_warning and "DIN 46228" in flex.text_tr()
    assert conductor_class(None, "DOLU").classes == (1,)
    amb = conductor_class(None, "TELLI")
    assert amb.classes == (2, 5, 6) and not amb.ferrule_warning and "ayrılamaz" in amb.note
    clash = conductor_class("NYM 3x2,5 RE", "TELLI")
    assert clash.basis == "KOD_ADI" and "kontrol" in clash.note
    assert conductor_class(None, None).classes == ()


def test_unwrap_restores_compressed_edge_stripes():
    # silindir üzerinde eşit aralıklı yatay çizgiler: yan görünüşte kenarlara doğru sıklaşır
    R, w = 100, 50
    y = np.arange(2 * R) - R + 0.5
    theta = np.arcsin(np.clip(y / R, -1, 1))
    band = ((np.sin(theta * 12) > 0) * 255).astype(np.uint8)[:, None].repeat(w, axis=1)
    out = unwrap_band(band, 70.0)
    col = out[:, 0] > 127
    edges = np.flatnonzero(np.diff(col.astype(int)) != 0)
    gaps = np.diff(edges)
    assert gaps.max() - gaps.min() <= 2                   # açılmış şeritte aralıklar eşit
    assert out.shape[0] == round(2 * R * math.radians(70))
    with pytest.raises(ValueError):
        unwrap_band(np.zeros((4, 4), np.uint8))


def test_cross_section_result_reports_code_six_point_and_class():
    from cross_section.analysis import analyze_cross_section
    from cross_section.synthetic import render_cross_section

    out = render_cross_section(n_cores=3)
    img = out[0] if isinstance(out, tuple) else out
    res = analyze_cross_section(img, mm_per_px=0.03, scale_id="T")
    d = res.as_dict()
    assert "core_code" in d and "six_point" in d and "conductor_class" in d
    if res.n_cores == 3 and all(c.color for c in res.cores):
        assert res.core_code is not None
        assert "Damar renk kodu" in res.summary_tr()
