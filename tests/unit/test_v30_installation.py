"""v0.30: V-blok düzeltmesi, rakor, bükülme yarıçapı, doluluk, I²t kısa devre, ölçüm→hat hesabı aktarımı."""

import math

import pytest

from calibration.scale_model import ScaleCalibration, ShapeKind
from calibration.vblock import VIEW_SIDE, VIEW_TOP, VBlockGeometry, correct_diameter
from installation.calc import (
    bending_radius,
    conduit_fill,
    min_conduit_inner_d,
    select_gland,
)
from line_sizing.calc import LineInput, evaluate_section
from line_sizing.tables import load_tables
from line_sizing.transfer import MeasuredCable, match_cable_type, section_from_r20


def test_vblock_axis_shift_is_dr_sqrt2_for_90deg():
    g = VBlockGeometry(90.0, VIEW_TOP, 300.0, 10.0)
    assert g.axis_shift_mm(20.0) == pytest.approx(5.0 * math.sqrt(2.0))


def test_vblock_top_view_inverts_pinhole_model():
    g = VBlockGeometry(90.0, VIEW_TOP, 300.0, 10.0, distance_u_mm=2.0)
    for true_d in (4.0, 10.0, 19.5, 28.0):
        z = 300.0 - g.axis_shift_mm(true_d)
        measured = true_d * 300.0 / z            # ileri model: kameraya yaklaşan kablo büyük görünür
        c = correct_diameter(measured, g)
        assert c.applied and c.value_mm == pytest.approx(true_d, abs=1e-9)
    assert correct_diameter(10.0, g).value_mm == pytest.approx(10.0)
    assert correct_diameter(20.0, g).u_mm > 0


def test_vblock_not_applied_side_view_regression_or_missing_inputs():
    assert not correct_diameter(20.0, VBlockGeometry(90, VIEW_SIDE, 300, 10)).applied
    c = correct_diameter(20.0, VBlockGeometry(90, VIEW_TOP, 300, 10), regression_ref_mm=(5.0, 10.0, 20.0))
    assert not c.applied and "regresyon" in c.note
    assert not correct_diameter(20.0, VBlockGeometry(90, VIEW_TOP, None, 10)).applied
    with pytest.raises(ValueError):
        VBlockGeometry(10, VIEW_TOP, 300, 10).validate()


def test_vblock_in_live_conversion_quick_scale():
    from core.status import MeasurementStatus
    from core.types import MeasuredValue
    from image_processing.live_diameter import to_mm as _to_mm

    sc = ScaleCalibration.from_reference(10.0, 100.0, ShapeKind.SIDE)
    from dataclasses import replace
    sc_vb = replace(sc, extras={"vblock": VBlockGeometry(90, VIEW_TOP, 300.0, 10.0).as_dict()})
    px = MeasuredValue(200.0, "px", MeasurementStatus.OK, "test")
    plain = _to_mm(px, sc, ShapeKind.SIDE)
    corr = _to_mm(px, sc_vb, ShapeKind.SIDE)
    assert plain.value == pytest.approx(20.0) and corr.value < 20.0
    assert any("V-blok" in n for n in corr.notes)


def test_gland_selection():
    r = select_gland(10.5)
    assert r.best.size == "M20" and r.best.hole_mm == 20.4
    assert {c.size for c in r.choices} == {"M20", "M25"}
    assert select_gland(13.0).best.size == "M25"           # M20 sınırında, M25 ortada
    assert select_gland(80.0).best is None
    assert any("tipik" in w for w in r.warnings)


def test_bending_radius_sources_and_no_data():
    nyy = bending_radius(20.0, "NYY", 1)
    assert nyy.factor == 12 and nyy.radius_mm == 240 and "HES" in nyy.source
    assert bending_radius(20.0, "N2XH", 1).factor == 15
    assert bending_radius(20.0, "N2XH", 4).factor == 12
    assert bending_radius(20.0, "NA2XY", 1).factor == 15     # genel kural, tek damar
    flex = bending_radius(10.0, "H05VV-F", 3)
    assert flex.radius_mm is None and "VERİ YOK" in flex.note
    assert bending_radius(10.0, "H05VV-F", 3, user_factor=4).radius_mm == 40


def test_conduit_and_trunking_fill():
    r = conduit_fill([10.5] * 3, "NEC_CH9_T1", conduit_inner_d_mm=25.0)
    assert r.limit_pct == 40 and not r.ok and r.fill_pct == pytest.approx(52.92, abs=0.05)
    d = min_conduit_inner_d([10.5] * 3)
    assert conduit_fill([10.5] * 3, "NEC_CH9_T1", conduit_inner_d_mm=d + 0.01).ok
    assert conduit_fill([10.0], "NEC_CH9_T1", conduit_inner_d_mm=20).limit_pct == 53
    t = conduit_fill([10.0] * 4, "IET_GN1_TRUNKING", trunking_w_mm=40, trunking_h_mm=25)
    assert t.limit_pct == 45 and t.ok
    b = conduit_fill([8.0], "NEC_CH9_T1", conduit_inner_d_mm=20, bends_deg=450)
    assert b.bends_ok is False and any("360" in w for w in b.warnings)
    assert not conduit_fill([30.0], "NEC_CH9_T1", conduit_inner_d_mm=25).ok


def test_short_circuit_with_let_through_i2t():
    t = load_tables()
    base = dict(system="1F", voltage_v=230, length_m=20, current_a=16, material="CU", insulation="PVC",
                method="C", vdrop_limit_pct=3.0)
    inp = LineInput(**base, let_through_i2t_a2s=25000.0)
    ev = evaluate_section(inp, 1.5, t)
    assert ev.sc_min_section_mm2 == pytest.approx(math.sqrt(25000.0) / 115.0)
    chk = next(c for c in ev.checks if c.name == "Kısa devre ısıl dayanımı")
    assert chk.status.name == "PASS" and "I²t" in chk.detail


def test_transfer_and_r20_check():
    t = load_tables()
    from line_sizing.cable_types import cable_types
    types = cable_types(t)
    assert match_cable_type(types, "NYY") is not None and match_cable_type(types, "BILINMEYEN") is None
    mc = MeasuredCable("NYM", 3, "CU", 2.5, 10.4, "NYM 3x2,5", "BELIRSIZ", 12)
    assert any("IEC 60228" in w for w in mc.warnings()) and len(mc.warnings()) == 2
    ok = section_from_r20(t, "CU", 7.2, 2.5)
    assert ok.nominal_section_mm2 == 2.5 and ok.claimed_ok
    bad = section_from_r20(t, "CU", 8.0, 2.5)
    assert bad.nominal_section_mm2 == 1.5 and bad.claimed_ok is False
