"""CVA 1.0 Faz 4: yalıtım kalınlığı (360 ışın), eş merkezlilik, iletken yapısı, yüzey kusur adayları, manuel ölçüm.

Tüm görüntüler SENTETİKTİR (``cross_section.synthetic.render_insulated_core``, ``surface.synthetic``). Buradaki
eşikler yazılımın tutarlılığını sınar; gerçek kablo doğruluğu değildir.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from calibration.record import CalibrationRecord
from calibration.scale import fit_pin_regression
from core.status import MeasurementStatus
from core.types import MeasuredValue
from cross_section.conductor import analyze_conductor, structure_in_mm
from cross_section.synthetic import render_insulated_core
from measurement.radial_thickness import ThicknessError, ring_thickness, thickness_in_mm
from surface.defects import draw_defects, find_surface_defects
from surface.synthetic import render_side_cable

REG = fit_pin_regression([2, 5, 10, 20], [20.1, 50.0, 100.2, 199.9], 0.001)
CAM = {"camera_id": "c0", "width": 480, "height": 400, "properties": {}}


def _scale(view="ROUND"):
    return CalibrationRecord("KAL-F4", view, CAM, REG, None, None).to_scale()


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _rt(t, img, **kw):
    return ring_thickness(_gray(img), (t.cx_c + 1.5, t.cy_c - 1, t.r_conductor - 2),
                          (t.cx - 1, t.cy + 1, t.r_outer + 2), **kw)


# ---------------------------------------------------------------- kalınlık


def test_concentric_thickness():
    img, t = render_insulated_core(blur_sigma=1.5)
    rt = _rt(t, img)
    assert rt.n_rays == 360 and rt.coverage > 0.95
    assert rt.t_min_px == pytest.approx(t.t_min, abs=0.6)
    assert rt.t_mean_px == pytest.approx(t.t_mean, abs=0.4)
    assert rt.concentricity > 0.97 and rt.center_offset_px < 0.6
    assert rt.u_t_min_px is not None and rt.u_t_min_px > 0
    assert not rt.inner_envelope


@pytest.mark.parametrize("sigma", [2.0, 4.0])
def test_eccentric_thickness(sigma):
    img, t = render_insulated_core(offset=(12, -5), blur_sigma=sigma)
    rt = _rt(t, img)
    assert rt.t_min_px == pytest.approx(t.t_min, abs=0.8)
    assert rt.t_max_px == pytest.approx(t.t_max, abs=0.8)
    assert rt.center_offset_px == pytest.approx(t.offset, abs=0.6)
    assert rt.concentricity == pytest.approx(t.t_min / t.t_max, abs=0.03)
    # en ince nokta iletkenin kaydığı yönde (+x, −y → yaklaşık −22.6°)
    want = math.degrees(math.atan2(-5, 12)) % 360
    assert min(abs(rt.t_min_angle_deg - want), 360 - abs(rt.t_min_angle_deg - want)) < 12
    d = rt.as_dict()
    assert len(d["thickness_px"]) == 360 and d["concentricity"] == pytest.approx(rt.concentricity)


def test_stranded_conductor_uses_envelope():
    img, t = render_insulated_core(offset=(8, 0), strand_layers=2)
    rt = _rt(t, img)
    assert rt.inner_envelope and any("zarf" in n.lower() for n in rt.notes)
    assert rt.t_min_px == pytest.approx(t.t_min, rel=0.04)
    assert rt.t_max_px == pytest.approx(t.t_max, rel=0.04)


def test_thickness_fails_loudly_without_edges():
    g = np.full((400, 480), 128.0, np.float32)
    with pytest.raises(ThicknessError):
        ring_thickness(g, (240, 200, 70), (240, 200, 120))


def test_thickness_in_mm_without_offset_b():
    img, t = render_insulated_core(offset=(12, -5))
    rt = thickness_in_mm(_rt(t, img), _scale())
    m = rt.mm
    assert m["calibration_id"] == "KAL-F4"
    # b eklenmez: kalınlık = a·px
    assert m["t_min_mm"] == pytest.approx(REG.a * rt.t_min_px, rel=1e-6)
    assert m["t_min_U_mm"] is not None and m["t_min_U_mm"] > 0
    assert len(m["profile_mm"]) == 360
    assert any("Fark ölçümü" in n for n in rt.notes)
    assert thickness_in_mm(rt, None) is rt


def test_length_uncertainty_components():
    from uncertainty.engine import diameter_uncertainty, length_uncertainty

    s = _scale()
    lu = length_uncertainty(50.0, 0.1, s, at=(240, 200))
    du = diameter_uncertainty(50.0, 0.1, s, "ROUND")
    assert lu.value_mm == pytest.approx(REG.a * 50.0)
    assert du.value_mm == pytest.approx(REG.a * 50.0 + REG.b)
    assert lu.U_mm == pytest.approx(2 * lu.u_mm)
    assert lu.budget.components["kenar"] == pytest.approx(0.1 * REG.a)


# ---------------------------------------------------------------- iletken yapısı


@pytest.mark.parametrize("layers,n", [(1, 7), (2, 19), (3, 37)])
def test_conductor_strand_count(layers, n):
    img, t = render_insulated_core(strand_layers=layers)
    cs = analyze_conductor(img, t.cx_c + 1, t.cy_c - 1, t.r_conductor - 1)
    assert cs.kind == "TELLI" and cs.n_strands == n and cs.n_outer == 6 * layers
    assert cs.strand_d_px == pytest.approx(t.strand_d, rel=0.08)
    assert cs.metal_area_px2 == pytest.approx(n * math.pi * cs.strand_d_px ** 2 / 4)


@pytest.mark.parametrize("sigma", [2.0, 4.0])
def test_solid_conductor(sigma):
    img, t = render_insulated_core(blur_sigma=sigma)
    cs = analyze_conductor(img, t.cx_c, t.cy_c, t.r_conductor - 1)
    assert cs.kind == "DOLU" and cs.n_outer is None
    assert any("ince telli" in n.lower() for n in cs.notes)       # bulanık ince tel ile karışabilir uyarısı


def test_structure_in_mm():
    img, t = render_insulated_core(strand_layers=2)
    cs = analyze_conductor(img, t.cx_c, t.cy_c, t.r_conductor - 1)
    k = 0.01
    area = cs.metal_area_px2 * k * k
    m = structure_in_mm(cs, k, nominal_sections=(area * 0.5, area, area * 1.05, area * 2)).mm
    assert m["metal_area_mm2"] == pytest.approx(area)
    assert m["compatible_sections"] == [area, area * 1.05]
    assert structure_in_mm(cs, None).mm.get("metal_area_mm2") is None


def test_cross_section_reports_insulation_and_structure():
    from cross_section.analysis import analyze_cross_section
    from cross_section.synthetic import render_realistic_section

    img, truth = render_realistic_section(n_cores=3)
    res = analyze_cross_section(img, mm_per_px=0.02, scale_id="KAL-T")
    with_ins = [c for c in res.cores if c.insulation is not None]
    assert with_ins, res.summary_tr()
    for c in with_ins:
        assert c.insulation["n_rays"] == 360 and c.insulation["t_min_px"] <= c.insulation["t_mean_px"]
        assert c.insulation["mm"].get("t_min_mm") is not None
        assert c.conductor_structure is not None
    assert "Yalıtım" in res.summary_tr() or "yalıtım" in res.summary_tr()
    off = analyze_cross_section(img, mm_per_px=0.02, scale_id="KAL-T", insulation=False)
    assert all(c.insulation is None for c in off.cores)


# ---------------------------------------------------------------- yüzey kusurları

DEFECTS = (("CIZIK", 0.3, 0.1, 60, 4), ("EZIK", 0.6, -0.2, 25, 18), ("KABARCIK", 0.8, 0.15, 14, 14))


def _hits(res, truths, tol=6.0):
    return [min((math.hypot(c.x - t.x, c.y - t.y) for c in res.candidates), default=1e9) < tol for t in truths]


def test_clean_surface_has_no_candidates():
    for kw in ({}, {"winding_period": 22, "angle_deg": 12}):
        img, _, geo = render_side_cable(**kw)
        assert find_surface_defects(img, geo).candidates == ()


@pytest.mark.parametrize("kw", [{}, {"winding_period": 22}, {"winding_period": 22, "angle_deg": 12}])
def test_defects_found(kw):
    img, truths, geo = render_side_cable(defects=DEFECTS, **kw)
    res = find_surface_defects(img, geo)
    assert all(_hits(res, truths)) and len(res.candidates) == len(truths)
    if kw.get("winding_period"):
        assert res.period_px == pytest.approx(kw["winding_period"], rel=0.05)
    assert "ADAY" in res.summary_tr() and "türü söylenmez" in res.summary_tr()
    assert draw_defects(img, res).shape == img.shape


def test_defects_in_mm_with_scale():
    img, truths, geo = render_side_cable(defects=DEFECTS)
    res = find_surface_defects(img, geo, scale=_scale("SIDE"))
    assert res.candidates and all(c.mm.get("length_mm") is not None for c in res.candidates)
    assert all(c.source == "KLASIK" for c in res.candidates)


# ---------------------------------------------------------------- manuel ölçüm


def test_polyline_and_compare():
    from measurement.manual import compare_with_auto, measure_polyline

    r = measure_polyline([(0, 0), (3, 4), (3, 9)])
    assert r.length_px.value == pytest.approx(10.0)
    assert r.length_mm.value is None and r.length_mm.status is MeasurementStatus.NOT_CALIBRATED
    rs = measure_polyline([(0, 0), (30, 40), (30, 90)], _scale("SIDE"))
    assert rs.length_mm.value == pytest.approx(REG.a * 100, rel=0.01)
    a = MeasuredValue(10.0, "mm", MeasurementStatus.OK, "m", calibration_id="K", std_uncertainty=0.05, expanded_uncertainty=0.1, coverage_factor=2)
    b = MeasuredValue(10.05, "mm", MeasurementStatus.OK, "o", calibration_id="K", std_uncertainty=0.05, expanded_uncertainty=0.1, coverage_factor=2)
    c = compare_with_auto(a, b)
    assert c.diff == pytest.approx(-0.05) and c.En == pytest.approx(0.05 / math.hypot(0.1, 0.1)) and c.consistent
    assert compare_with_auto(a, MeasuredValue(10.0, "px", MeasurementStatus.OK, "o")) is None
    nou = compare_with_auto(a, MeasuredValue(11.0, "mm", MeasurementStatus.OK, "o", calibration_id="K"))
    assert nou.En is None and "En hesaplanmadı" in nou.text_tr()


def test_circle_snaps_to_edge():
    from measurement.manual import measure_circle

    ss = 8                                                   # süper örnekleme: alan ortalamalı kenar
    big = np.full((400 * ss, 400 * ss), 200, np.uint8)
    cv2.circle(big, (int(200.5 * ss - 0.5), int(200.5 * ss - 0.5)), 120 * ss, 40, -1, cv2.LINE_8)
    img = cv2.GaussianBlur(cv2.resize(big, (400, 400), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    pts = [(200 + 117 * math.cos(a), 200 + 123 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    r = measure_circle(pts, None, img)
    assert r.n_snapped == 6 and r.diameter_px.value == pytest.approx(240, abs=0.4)
    with pytest.raises(ValueError):
        measure_circle(pts[:2])


def test_line_profile_edges_and_widths():
    from measurement.manual import line_profile

    img = np.full((100, 200), 40, np.uint8)
    img[:, 50:90] = 200
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    lp = line_profile(img, (10, 50), (150, 50))
    pos = sorted(e.x for e in lp.edges)
    assert len(pos) == 2 and pos[0] == pytest.approx(49.5, abs=0.4) and pos[1] == pytest.approx(89.5, abs=0.4)
    assert {e.polarity for e in lp.edges} == {"YUKSELEN", "DUSEN"}
    assert len(lp.widths) == 1 and lp.widths[0].distance_px.value == pytest.approx(40, abs=0.5)
