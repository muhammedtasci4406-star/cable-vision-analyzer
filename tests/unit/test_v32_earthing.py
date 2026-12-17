"""v0.32: Zs / TT, PE kesiti, harmonikli nötr, ekonomik kesit, kabul testi."""

import pytest

from line_sizing.advanced import (
    AcceptanceRecord,
    AcceptanceStore,
    disconnection_time,
    economic_section,
    harmonic_neutral,
    load_earth_fault,
    pe_section,
    rcd_tt_check,
    zs_check,
)
from line_sizing.calc import CheckStatus


def test_data_has_source_meta():
    d = load_earth_fault()
    assert d["source_url"].startswith("https://")
    assert d["status"] == "KAYNAKTAN_AKTARILDI"


def test_disconnection_times_only_verified_rows():
    assert disconnection_time(230, "TN") == 0.4
    assert disconnection_time(230, "TT") == 0.2
    assert disconnection_time(400, "TN") == 0.2
    assert disconnection_time(230, "TN", distribution=True) == 5.0
    assert disconnection_time(110, "TN") is None       # doğrulanmadı → VERİ YOK
    assert disconnection_time(230, "TT", distribution=True) is None


def test_zs_hand_calculation():
    # 2,5 mm² Cu, 70 °C: R20 7,41 Ω/km → 7,41·(1+0,00393·50) = 8,866 Ω/km
    r = zs_check(u0=230, ze_ohm=0.35, length_m=30, section=2.5, pe_section=2.5, material="CU",
                 insulation="PVC", device="MCB", curve="B", in_a=16)
    assert r.status is CheckStatus.PASS
    assert r.zs_ohm == pytest.approx(0.35 + 30 * 2 * 8.866 / 1000, abs=2e-3)
    assert r.zs_max_ohm == pytest.approx(230 / 80)
    assert r.max_length_m == pytest.approx((230 / 80 - 0.35) / (2 * 8.866 / 1000), rel=1e-3)


def test_zs_fails_for_long_c_curve_line():
    r = zs_check(u0=230, ze_ohm=0.35, length_m=80, section=2.5, pe_section=2.5, material="CU",
                 insulation="PVC", device="MCB", curve="C", in_a=16)
    assert r.status is CheckStatus.FAIL
    assert "SAĞLANMIYOR" in r.text_tr()


def test_zs_no_data_without_ze_or_ia():
    r = zs_check(u0=230, ze_ohm=None, length_m=30, section=2.5, pe_section=2.5, material="CU",
                 insulation="PVC", device="MCB", curve="B", in_a=16)
    assert r.status is CheckStatus.NO_DATA and r.zs_ohm is None
    r = zs_check(u0=230, ze_ohm=0.3, length_m=30, section=2.5, pe_section=2.5, material="CU",
                 insulation="PVC", device="GG", in_a=16)
    assert r.status is CheckStatus.NO_DATA and r.zs_ohm is not None
    r = zs_check(u0=230, ze_ohm=0.3, length_m=30, section=2.5, pe_section=2.5, material="CU",
                 insulation="PVC", device="GG", in_a=16, ia_user_a=100)
    assert r.status is CheckStatus.PASS


def test_tt_rcd():
    assert rcd_tt_check(100, 0.03).status is CheckStatus.PASS
    r = rcd_tt_check(200, 0.3)
    assert r.status is CheckStatus.FAIL and r.touch_v == pytest.approx(60)
    assert rcd_tt_check(None, 0.03).status is CheckStatus.NO_DATA
    assert rcd_tt_check(None, 0.03).ra_max_ohm == pytest.approx(50 / 0.03)


@pytest.mark.parametrize(("sph", "spe"), [(1.5, 1.5), (16, 16), (25, 16), (35, 16), (50, 25), (70, 35),
                                          (95, 50), (240, 120)])
def test_pe_section(sph, spe):
    assert pe_section(sph)[0] == spe


def test_harmonic_neutral_iec_example():
    # IEC 60364-5-52 Ek E örneği: IB 39 A
    assert harmonic_neutral(39, 20).design_current_a == pytest.approx(39 / 0.86)
    r = harmonic_neutral(39, 40)
    assert r.basis == "NOTR" and r.neutral_current_a == pytest.approx(46.8)
    assert r.design_current_a == pytest.approx(46.8 / 0.86)
    r = harmonic_neutral(39, 50)
    assert r.factor == 1.0 and r.design_current_a == pytest.approx(58.5)


def test_economic_section_prefers_bigger_when_losses_dominate():
    e = economic_section(ib_a=60, length_m=100, loaded_conductors=3,
                         prices_per_m={10: 60, 16: 100, 25: 150, 35: 210, 50: 300}, hours_per_year=4000,
                         energy_price=3.0, years=20, discount_pct=10, material="CU", insulation="PVC",
                         min_section=16)
    assert [r.section for r in e.rows] == [16, 25, 35, 50]      # teknik minimumun altı elenir
    assert e.best.section == 50
    totals = [r.total for r in e.rows]
    assert totals == sorted(totals, reverse=True)
    cheap = economic_section(ib_a=60, length_m=100, loaded_conductors=3, prices_per_m={16: 100, 25: 150},
                             hours_per_year=10, energy_price=3.0, years=20, discount_pct=10, material="CU",
                             insulation="PVC")
    assert cheap.best.section == 16
    assert economic_section(ib_a=1, length_m=1, loaded_conductors=2, prices_per_m={}, hours_per_year=1,
                            energy_price=1, years=1, discount_pct=0, material="CU",
                            insulation="PVC").best is None


def test_acceptance_record_rules():
    a = AcceptanceRecord("D1", ir_mohm=0.8, ir_test_v=500)
    assert a.evaluate() == "KAL"
    a = AcceptanceRecord("D1", ir_mohm=5, ir_test_v=250)        # 230 V devrede 250 V test yetersiz
    assert a.evaluate() == "KAL"
    a = AcceptanceRecord("SELV", selv=True, ir_mohm=0.6, ir_test_v=250)
    assert a.evaluate() == "GEÇ"
    a = AcceptanceRecord("D2", rcd_t1_ms=310)
    assert a.evaluate() == "KAL"
    a = AcceptanceRecord("D2", rcd_t1_ms=25, rcd_t5_ms=41)
    assert a.evaluate() == "KAL"
    a = AcceptanceRecord("D3", zs_measured_ohm=1.2, zs_max_ohm=1.44)
    assert a.evaluate() == "GEÇ"
    assert AcceptanceRecord("D4").evaluate() == "KONTROL EDİLMEDİ"


def test_acceptance_store(tmp_path):
    st = AcceptanceStore(tmp_path / "k.sqlite")
    with pytest.raises(ValueError):
        st.add(AcceptanceRecord(" "))
    rid = st.add(AcceptanceRecord("D1", ir_mohm=200, ir_test_v=500, tester="MT"))
    rows = st.all()
    assert rows[0]["id"] == rid and rows[0]["result"] == "GEÇ" and rows[0]["details"]
    st.close()
    assert AcceptanceStore(tmp_path / "k.sqlite").all()[0]["circuit"] == "D1"
