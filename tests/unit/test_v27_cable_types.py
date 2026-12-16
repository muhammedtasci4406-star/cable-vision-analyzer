"""v0.27: kablo tipi kataloğu, uygunluk kontrolü, tipe özel tablolar (H07V, H07V2, kauçuk 60 °C, kordon, solar DC),
reaktans dizilimi, Türkiye yönetmeliği sınırları, üretici verisi önceliği, güven etiketi ve duyarlılık."""

from __future__ import annotations

import math

import pytest

from line_sizing.cable_types import cable_types, find_type
from line_sizing.calc import (
    CONF_ASSUMED,
    CONF_NO_DATA,
    SOURCE_MANUFACTURER,
    SOURCE_STANDARD,
    CheckStatus,
    LineInput,
    LineInputError,
    evaluate_section,
    size_line,
)
from line_sizing.manufacturer import (
    ManufacturerDataError,
    ManufacturerStore,
    products_from_rows,
    read_file,
)
from line_sizing.tables import FILES, TAB_MODELS, load_tables


@pytest.fixture(scope="module")
def T():
    return load_tables()


def _inp(**kw):
    base = dict(length_m=30, current_a=20, system="3F", vdrop_limit_pct=5.0)
    base.update(kw)
    return LineInput(**base)


# ------------------------------------------------------------------ katalog
def test_catalog_types_have_sources_and_valid_models(T):
    types = cable_types(T)
    assert len(types) >= 15
    for ct in types.values():
        assert ct.sources, ct.id
        assert ct.ampacity_model in (None, "IEC", *TAB_MODELS), ct.id
        assert ct.uo_v and ct.u_v
        for m in ct.forbidden_methods.values():
            assert m["reason_tr"]
    for name in FILES:                          # her dosyanın kaynak meta verisi var (yükleyici zorunlu tutar)
        assert T.meta(name)["source_url"]


@pytest.mark.parametrize("code,tid", [("YVV", "NYY"), ("nyy-j", "NYY"), ("YXV", "N2XY"), ("H07V-K", "H07V"),
                                      ("NYAF", "H07V"), ("NVV", "NYM"), ("H1Z2Z2-K", "H1Z2Z2_K"),
                                      ("N2XH FE180/E30", "N2XH_FE180"), ("YAVV", "NAYY")])
def test_find_type_by_old_and_new_codes(T, code, tid):
    assert find_type(code, T).id == tid


def test_unknown_type_is_input_error(T):
    with pytest.raises(LineInputError):
        size_line(_inp(cable_type="XYZ"), T)


def test_type_overrides_material_and_insulation(T):
    r = size_line(_inp(cable_type="NA2XY", material="CU", insulation="PVC", method="C"), T)
    assert r.inp.material == "AL" and r.inp.insulation == "XLPE"
    assert r.recommended is not None


# --------------------------------------------------------------- uygunluk
@pytest.mark.parametrize("tid", ["NYM", "N2XH", "N2XH_FE180"])
def test_burial_forbidden_types_give_no_result(T, tid):
    r = size_line(_inp(cable_type=tid, method="D"), T)
    assert r.suitability and r.recommended is None and not r.evaluations
    assert r.confidence == CONF_NO_DATA
    assert "UYGUN DEĞİL" in r.summary_tr
    assert size_line(_inp(cable_type=tid, method="C"), T).recommended is not None


def test_single_core_nonsheathed_only_in_conduit(T):
    r = size_line(_inp(cable_type="NYA", method="C"), T)
    assert r.suitability and "A1, B1" in r.suitability[0]


def test_ac_dc_mismatch_and_voltage(T):
    assert size_line(_inp(cable_type="H1Z2Z2-K", method="PV_SURFACE"), T).suitability
    with pytest.raises(LineInputError):
        size_line(_inp(system="DC", voltage_v=600), T)          # DC tipsiz olmaz
    assert size_line(_inp(cable_type="NYY", system="DC", voltage_v=600, method="C"), T).suitability
    assert size_line(_inp(cable_type="NYM", voltage_v=690), T).suitability          # 300/500 V kablo
    assert not size_line(_inp(cable_type="NYY", voltage_v=690), T).suitability     # 0,6/1 kV


def test_wrong_conductor_class_for_type(T):
    assert size_line(_inp(cable_type="H07RN-F", method="E", cores=5, conductor_class=2), T).suitability
    r = size_line(_inp(cable_type="H07RN-F", method="E", cores=5), T)            # sınıf boş → tip varsayılanı 5
    assert r.inp.conductor_class == 5 and not r.suitability


def test_type_without_table_needs_manufacturer(T):
    r = size_line(_inp(cable_type="H05VV-F", system="1F", method="C", current_a=10), T)
    assert r.suitability and r.recommended is None


# ------------------------------------------------------------ tipe özel tablolar
def test_h07v_table_cross_checks_iec(T):
    # A1 (her iki sütun) ve B1 3 yüklü: tam tablo (B.52-2) ile basitleştirilmiş C.52.1 aynı; B1 2 yüklüde
    # basitleştirilmiş tablo daha düşük (ihtiyatlı) — kaynaklar birbiriyle tutarlı.
    for s in (1.5, 2.5, 16):
        assert T.tab_ampacity("H07V_70", "A1", 2, None, s).value == T.ampacity("CU", "PVC", 2, "A1", s).value
        assert T.tab_ampacity("H07V_70", "B1", 3, None, s).value == T.ampacity("CU", "PVC", 3, "B1", s).value
        assert T.tab_ampacity("H07V_70", "B1", 2, None, s).value >= T.ampacity("CU", "PVC", 2, "B1", s).value


def test_rubber60_columns_and_temperature(T):
    ev = evaluate_section(_inp(cable_type="H07RN-F", method="E", cores=5), 2.5, T)
    assert ev.iz_table_a == 23
    ev = evaluate_section(_inp(cable_type="H07RN-F", method="F", system="1F"), 16, T)
    assert ev.iz_table_a == 79
    ev = evaluate_section(_inp(cable_type="H07RN-F", method="E", cores=3, ambient_c=40), 10, T)
    assert ev.factors["k1 ortam sıcaklığı"].value == pytest.approx(0.82)
    assert ev.conductor_temp_c == 60
    ev = evaluate_section(_inp(cable_type="H07RN-F", method="E", cores=3, ambient_c=60), 10, T)
    assert ev.status is CheckStatus.NO_DATA


def test_rubber_multicore_needs_core_count(T):
    r = size_line(_inp(cable_type="H07RN-F", method="E"), T)
    assert r.recommended is None
    assert "damar" in r.evaluations[-1].check("Akım kapasitesi").detail


def test_cord_only_at_reference_conditions(T):
    ok = evaluate_section(_inp(cable_type="H05RN-F", method="CORD", system="1F", current_a=10, length_m=5), 1.0, T)
    assert ok.iz_corrected_a == 10 and ok.status is CheckStatus.PASS
    hot = evaluate_section(_inp(cable_type="H05RN-F", method="CORD", system="1F", current_a=10, ambient_c=35), 1.0, T)
    assert hot.check("Akım kapasitesi").status is CheckStatus.NO_DATA
    grp = evaluate_section(_inp(cable_type="H05RN-F", method="CORD", system="1F", current_a=10, circuits=2), 1.0, T)
    assert grp.check("Akım kapasitesi").status is CheckStatus.NO_DATA


def test_pv_dc_voltage_drop_and_ampacity(T):
    inp = _inp(cable_type="H1Z2Z2-K", system="DC", voltage_v=800, current_a=12, length_m=40, method="PV_SURFACE",
               ambient_c=70, vdrop_limit_pct=1.0)
    ev = evaluate_section(inp, 4, T)
    r120 = 5.09 * (1 + 0.00393 * 100)                    # kalaylı sınıf 5, 120 °C
    assert ev.r_ohm_km == pytest.approx(r120)
    assert ev.vdrop_v == pytest.approx(2 * 12 * 0.040 * r120)
    assert ev.x_ohm_km == 0
    assert ev.iz_corrected_a == pytest.approx(52 * 0.92)
    cool = evaluate_section(_inp(cable_type="H1Z2Z2-K", system="DC", voltage_v=800, method="PV_FREE_AIR",
                                 ambient_c=25), 4, T)
    assert cool.factors["k1 ortam sıcaklığı"].value == 1.0 and cool.iz_table_a == 55
    assert "k5 harmonik" not in ev.factors
    assert ev.check("Hat sonu kısa devrede açma").status is CheckStatus.NOT_CHECKED


def test_dc_rejects_protection_device(T):
    with pytest.raises(LineInputError):
        size_line(_inp(cable_type="H1Z2Z2-K", system="DC", voltage_v=800, method="PV_SURFACE", device="MCB",
                       device_in_a=16), T)


# ----------------------------------------------------------------- reaktans, k
def test_reactance_by_layout_and_priority(T):
    base = dict(cable_type="N2XY", current_a=200, length_m=100)
    assert evaluate_section(_inp(method="E", **base), 95, T).x_ohm_km == pytest.approx(0.08)
    assert evaluate_section(_inp(method="F", **base), 95, T).x_ohm_km == pytest.approx(0.085)
    assert evaluate_section(_inp(method="F", layout="FLAT_SPACED_4R", **base), 95, T).x_ohm_km == pytest.approx(0.19)
    ev = evaluate_section(_inp(method="F", layout="FLAT_SPACED_4R", reactance_ohm_km=0.1, **base), 95, T)
    assert ev.x_ohm_km == 0.1 and not ev.x_typical


def test_short_circuit_k_per_type(T):
    sc = dict(ik_ka=3, clearing_time_s=0.1)
    ev = evaluate_section(_inp(cable_type="H07RN-F", method="E", cores=5, **sc), 10, T)
    c = ev.check("Kısa devre ısıl dayanımı")
    assert c.status is CheckStatus.PASS and "141" in c.detail
    assert ev.sc_min_section_mm2 == pytest.approx(3000 * math.sqrt(0.1) / 141)
    ev = evaluate_section(_inp(cable_type="H07V2-K", method="B1", **sc), 10, T)
    assert ev.check("Kısa devre ısıl dayanımı").status is CheckStatus.NO_DATA


# ------------------------------------------------- güven etiketi ve duyarlılık
def test_confidence_standard_vs_assumed(T):
    r = size_line(_inp(cable_type="NYY", method="C"), T)
    assert r.confidence == SOURCE_STANDARD and not r.assumptions
    big = size_line(_inp(cable_type="N2XY", method="F", layout="FLAT_SPACED_4R", current_a=250, length_m=200,
                         cos_phi=0.8), T)
    assert big.confidence == CONF_ASSUMED and "Reaktans" in big.assumptions[0]
    est = size_line(_inp(cable_type="NYY", method="C", temperature_mode="TAHMINI"), T)
    assert est.confidence == CONF_ASSUMED


def test_sensitivity_marks_marginal_and_robust_section(T):
    r = size_line(_inp(cable_type="H07RN-F", method="E", cores=5, current_a=32, length_m=25), T)
    assert r.recommended.section_mm2 == 6
    assert r.marginal and r.robust_section == 10
    names = [s.name for s in r.sensitivity]
    assert names == ["Ortam sıcaklığı +5 °C", "Hat boyu +%10", "Aynı grupta bir devre daha"]
    assert "SINIRDA" in r.summary_tr
    ok = size_line(_inp(cable_type="NYY", method="C", current_a=10, length_m=10), T)
    assert not ok.marginal and ok.robust_section == ok.recommended.section_mm2


# ------------------------------------------------------------- Türkiye sınırları
def test_turkish_vdrop_presets(T):
    p = T.vdrop_presets_tr()
    assert p["TR_LIGHTING_SOCKET"][1] == 1.5
    assert p["TR_MOTOR"][1] == 3.0
    assert p["TR_TRAFO_TO_BUILDING"][1] == 5.0
    assert "22479" in T.meta("vdrop_limits_tr")["standard_ref"]


# --------------------------------------------------------------- üretici verisi
ROW = dict(uretici="Test A.Ş.", urun="N2XY 4x95", kablo_tipi="N2XY", kesit_mm2="95", r20_ohm_km="0,193",
           x_ohm_km="0,072", yontem="F", yuklu_iletken="3", akim_a="320", referans_ortam_c="30",
           kaynak="test-belgesi.pdf s.4")


def test_manufacturer_rows_validation(T):
    p = products_from_rows([ROW], T)[0]
    assert p.r20(95) == pytest.approx(0.193) and p.x(95) == pytest.approx(0.072)
    for bad in ({"kaynak": ""}, {"kablo_tipi": "ABC"}, {"yontem": "D", "toprak_isil_direnc": "", "yuk_faktoru": ""},
                {"yontem": "PV_SURFACE"}, {"akim_a": "-5"}):
        with pytest.raises(ManufacturerDataError):
            products_from_rows([dict(ROW, **bad)], T)
    with pytest.raises(ManufacturerDataError):                    # aynı kesite iki farklı R20
        products_from_rows([ROW, dict(ROW, r20_ohm_km="0.2", akim_a="", yontem="")], T)


def test_manufacturer_values_have_priority(T):
    p = products_from_rows([ROW], T)[0]
    ev = evaluate_section(_inp(cable_type="N2XY", method="F", current_a=250, length_m=100, product=p), 95, T)
    assert ev.data_source == SOURCE_MANUFACTURER and ev.iz_table_a == 320
    assert ev.r20_ohm_km == pytest.approx(0.193) and ev.x_ohm_km == pytest.approx(0.072) and not ev.x_typical
    other = evaluate_section(_inp(cable_type="N2XY", method="F", current_a=250, length_m=100, product=p), 120, T)
    assert other.data_source == SOURCE_STANDARD


def test_manufacturer_ampacity_with_other_reference_is_not_used(T):
    p = products_from_rows([dict(ROW, referans_ortam_c="25")], T)[0]
    ev = evaluate_section(_inp(cable_type="N2XY", method="F", product=p), 95, T)
    assert ev.data_source == SOURCE_STANDARD
    assert "üretici değeri kullanılmadı" in ev.check("Akım kapasitesi").detail or ev.iz_table_a != 320
    # Türk üretici katalog koşulları (toprak 1,0 K·m/W, yük faktörü 0,7) IEC D referansı değil → kullanılmaz
    pd = products_from_rows([dict(ROW, yontem="D", toprak_isil_direnc="1.0", yuk_faktoru="0.7", referans_ortam_c="20")], T)[0]
    ev = evaluate_section(_inp(cable_type="N2XY", method="D", product=pd), 95, T)
    assert ev.data_source == SOURCE_STANDARD
    pi = products_from_rows([dict(ROW, yontem="D", toprak_isil_direnc="2.5", yuk_faktoru="1", referans_ortam_c="20")], T)[0]
    assert evaluate_section(_inp(cable_type="N2XY", method="D", product=pi), 95, T).data_source == SOURCE_MANUFACTURER


def test_product_type_must_match(T):
    p = products_from_rows([ROW], T)[0]
    with pytest.raises(LineInputError):
        size_line(_inp(cable_type="NYY", method="F", product=p), T)


def test_type_without_table_works_with_manufacturer_data(T):
    rows = [dict(uretici="Test", urun="H05VV-F 3x1,5", kablo_tipi="H05VV-F", kesit_mm2="1.5", yontem="C",
                 yuklu_iletken="2", akim_a="16", referans_ortam_c="30", kaynak="test.pdf")]
    p = products_from_rows(rows, T)[0]
    r = size_line(_inp(cable_type="H05VV-F", system="1F", method="C", current_a=10, length_m=5, product=p), T)
    assert r.recommended is not None and r.recommended.section_mm2 == 1.5
    assert r.confidence == SOURCE_MANUFACTURER


def test_csv_xlsx_import_and_store(T, tmp_path):
    csv = tmp_path / "u.csv"
    head = ";".join(ROW)
    csv.write_text(head + "\n" + ";".join(ROW.values()) + "\n", encoding="utf-8-sig")
    prods = read_file(csv, T)
    assert prods[0].r20(95) == pytest.approx(0.193)
    from openpyxl import Workbook

    wb = Workbook()
    wb.active.append(list(ROW))
    wb.active.append([v.replace(",", ".") for v in ROW.values()])
    xp = tmp_path / "u.xlsx"
    wb.save(xp)
    assert read_file(xp, T)[0].ampacity(95, "F", 3, None, {"ambient_c": 30})[0] == 320
    st = ManufacturerStore(tmp_path)
    st.add(prods)
    st2 = ManufacturerStore(tmp_path)
    assert st2.for_type("N2XY")[0].r20(95) == pytest.approx(0.193)
    (tmp_path / "hat_uretici_verisi.json").write_text("{bozuk", encoding="utf-8")
    st3 = ManufacturerStore(tmp_path)
    assert st3.load_error
    with pytest.raises(ManufacturerDataError):
        st3.add(prods)                                       # bozuk dosyanın üzerine yazılmaz


def test_pdf_with_type_and_sensitivity(T, tmp_path):
    from line_sizing.report import build_line_report

    p = products_from_rows([ROW], T)[0]
    r = size_line(_inp(cable_type="N2XY", method="F", current_a=250, length_m=200, cos_phi=0.8, product=p), T)
    out = build_line_report(r, tmp_path / "h.pdf", T)
    assert out.stat().st_size > 5000
    bad = size_line(_inp(cable_type="NYM", method="D"), T)
    assert build_line_report(bad, tmp_path / "b.pdf", T).is_file()


def test_pv_table_matches_second_source(T):
    # EN 50618 kullanım rehberi tablosunun ayrı bir kopyası (Eupen'den bağımsız yayın), 4–240 mm²
    ref = {4: (55, 52, 44), 10: (98, 93, 79), 50: (276, 262, 221), 240: (775, 736, 620)}
    for s, (air, surf, touch) in ref.items():
        assert T.tab_ampacity("PV", "PV_FREE_AIR", 2, None, s).value == air
        assert T.tab_ampacity("PV", "PV_SURFACE", 2, None, s).value == surf
        assert T.tab_ampacity("PV", "PV_TOUCHING", 2, None, s).value == touch
