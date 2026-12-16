"""v0.26 hat hesabı çekirdeği. Beklenen değerler kaynak sayfalardaki çözümlü örneklerden ve elle hesaptan gelir
(Schneider Electric Electrical Installation Guide, Fig. G30 ve 'Calculation of minimum levels...' örnek 1)."""

from __future__ import annotations

import json
import math

import pytest

from line_sizing import CheckStatus, LineInput, LineInputError, evaluate_section, load_tables, size_line
from line_sizing.tables import DATA_DIR, FILES, TableError, _load


@pytest.fixture(scope="module")
def T():
    return load_tables()


def _inp(**kw):
    base = dict(length_m=50, current_a=20, system="1F", vdrop_limit_pct=3.0, method="C")
    base.update(kw)
    return LineInput(**base)


# ------------------------------------------------------------------ tablolar
def test_every_table_has_source_meta(T):
    for m in T.all_meta():
        assert m["source_url"].startswith("https://") and m["accessed"] and m["status"] == "KAYNAKTAN_AKTARILDI"


def test_table_without_source_is_rejected(tmp_path):
    for fn in FILES.values():
        d = json.loads((DATA_DIR / fn).read_text(encoding="utf-8"))
        if fn == "k1_air.json":
            d["source_url"] = ""
        (tmp_path / fn).write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(TableError):
        _load(str(tmp_path))


def test_ampacity_lookup_matches_source_columns(T):
    # C.52.1 (Fig. G21): B1 3 PVC = sütun 5 (1,5 mm² → 15,5 A), C 2 PVC = sütun 8 (2,5 mm² → 27 A)
    assert T.ampacity("CU", "PVC", 3, "B1", 1.5).value == 15.5
    assert T.ampacity("CU", "PVC", 2, "C", 2.5).value == 27
    assert T.ampacity("CU", "XLPE", 2, "F", 240).value == 679
    assert T.ampacity("AL", "XLPE", 3, "E", 120).value == 263          # sütun 10
    assert T.ampacity("CU", "PVC", 3, "A1", 35).value is None            # tabloda "-": VERİ YOK
    # B.52-1 (Fig. G23), D1/D2
    assert T.ampacity("CU", "XLPE", 3, "D", 300).value == 396
    # A1 sütun düzeltmesi: 3 yüklü < 2 yüklü
    assert T.ampacity("CU", "PVC", 3, "A1", 1.5).value < T.ampacity("CU", "PVC", 2, "A1", 1.5).value


def test_factors_are_conservative_and_never_extrapolated(T):
    assert T.k1_air("PVC", 30).value == 1.0
    assert T.k1_air("PVC", 33).value == 0.94                # tabloda yok → 35 °C (daha kötü)
    assert T.k1_air("PVC", 65).value is None                # PVC 60 °C'den sonrası yok
    assert T.k1_air("XLPE", 80).value == 0.41
    assert T.k1_air("PVC", 0).value == 1.22                 # tablo altı → 10 °C değeri (ihtiyatlı)
    assert T.k4_air("BUNCHED", 10, "C").value == 0.45       # 10 → 12 sütunu
    assert T.k4_air("BUNCHED", 21, "C").value is None
    assert T.k4_air("PERF_TRAY_SINGLE", 2, "C").value is None   # dizilim yönteme uymuyor
    assert T.k4_ground("0.5", 16).value is None             # kaynakta tutarsız değer kullanılmaz
    assert T.k3_soil(1.2, in_duct=True).value == 1.1        # 1,2 → 1,5 satırı
    assert T.k5_harmonic(40).value is None


# ------------------------------------------------------------ gerilim düşümü
@pytest.mark.parametrize("section,system,cos_phi,expected_v_per_a_km", [
    (35, "3F", 0.8, 1.0),     # Fig. G30: 35 mm² bakır, üç faz, cosφ 0,8 → 1 V/A/km
    (70, "3F", 1.0, 0.59),    # Fig. G30: 70 mm², üç faz, aydınlatma → 0,59
    (2.5, "1F", 1.0, 19.0),   # Fig. G30: 2,5 mm², tek faz, aydınlatma → 19
    (10, "1F", 0.8, 3.9),     # Fig. G30: 10 mm², tek faz, motor → 3,9
])
def test_voltage_drop_matches_guide_table_g30(T, section, system, cos_phi, expected_v_per_a_km):
    # Fig. G30 bakır XLPE (90 °C) içindir.
    inp = _inp(length_m=1000, current_a=1, system=system, cos_phi=cos_phi, insulation="XLPE",
               voltage_v=400 if system == "3F" else 230, vdrop_limit_pct=99)
    ev = evaluate_section(inp, section, T)
    assert ev.vdrop_v == pytest.approx(expected_v_per_a_km, rel=0.04)


def test_guide_example_motor_cable(T):
    # EIG örnek 1: 35 mm², 50 m, 100 A, cosφ 0,8, 400 V → kablo ΔU ≈ 5 V
    inp = _inp(length_m=50, current_a=100, system="3F", cos_phi=0.8, insulation="XLPE", vdrop_limit_pct=8)
    ev = evaluate_section(inp, 35, T)
    assert ev.vdrop_v == pytest.approx(5.0, rel=0.03)
    assert ev.vdrop_pct == pytest.approx(100 * ev.vdrop_v / 400)


def test_resistance_uses_conductor_temperature_not_ambient(T):
    # Eski KabloSeç hatası: R ortam sıcaklığına göre düzeltiliyordu. PVC'de 70 °C kullanılmalı.
    ev = evaluate_section(_inp(cos_phi=1.0, reactance_ohm_km=0.0), 10, T)
    assert ev.conductor_temp_c == 70
    assert ev.r_ohm_km == pytest.approx(1.83 * (1 + 0.00393 * 50))
    assert ev.vdrop_pct == pytest.approx(100 * 2 * 20 * 0.05 * ev.r_ohm_km / 230)


def test_estimated_temperature_mode_is_lower_but_bounded(T):
    hot = evaluate_section(_inp(), 16, T)
    est = evaluate_section(_inp(temperature_mode="TAHMINI"), 16, T)
    assert 30 < est.conductor_temp_c < hot.conductor_temp_c == 70
    assert est.vdrop_pct < hot.vdrop_pct


def test_aluminium_uses_own_resistance_and_alpha(T):
    ev = evaluate_section(_inp(material="AL", cos_phi=1.0, reactance_ohm_km=0.0), 16, T)
    assert ev.r20_ohm_km == 1.91 and ev.r_ohm_km == pytest.approx(1.91 * (1 + 0.00403 * 50))
    ev = evaluate_section(_inp(material="AL"), 6, T)          # Al 6 mm² direnç tablosunda yok
    assert ev.check("Gerilim düşümü").status is CheckStatus.NO_DATA and ev.status is CheckStatus.NO_DATA


# ------------------------------------------------------------- seçim ve akım
def test_size_line_picks_smallest_passing_section(T):
    res = size_line(_inp(), T)
    assert res.recommended is not None
    ok = [e for e in res.evaluations if e.status is CheckStatus.PASS]
    assert res.recommended is ok[0]
    smaller = [e for e in res.evaluations if e.section_mm2 < res.recommended.section_mm2]
    assert all(e.status is not CheckStatus.PASS for e in smaller)
    assert "önerilen kesit" in res.summary_tr


def test_grouping_and_temperature_reduce_ampacity(T):
    a = evaluate_section(_inp(), 10, T)
    b = evaluate_section(_inp(circuits=4, ambient_c=40), 10, T)
    assert b.iz_corrected_a == pytest.approx(a.iz_corrected_a * 0.65 * 0.87)


def test_no_section_found_is_reported_not_hidden(T):
    res = size_line(_inp(current_a=2000), T)
    assert res.recommended is None and "BULUNAMADI" in res.summary_tr


def test_buried_method_uses_ground_factors(T):
    ev = evaluate_section(_inp(method="D", ground_c=25, soil_resistivity=1.0, buried_in_duct=False), 16, T)
    assert set(ev.factors) == {"k2 toprak sıcaklığı", "k3 toprak ısıl direnci", "k4 gruplama", "k5 harmonik"}
    assert ev.iz_corrected_a == pytest.approx(81 * 0.95 * 1.5)


# ------------------------------------------------------------ koruma / kısa devre
def test_overload_protection_rules(T):
    ok = evaluate_section(_inp(device="MCB", device_in_a=25), 4, T)        # C 2 PVC 4 mm² = 36 A
    assert ok.check("Aşırı yük koruması").status is CheckStatus.PASS
    bad = evaluate_section(_inp(device="MCB", device_in_a=40), 4, T)
    assert bad.check("Aşırı yük koruması").status is CheckStatus.FAIL and bad.status is CheckStatus.FAIL
    # gG: In ≤ Iz/1,10 → 36/1,1 = 32,7 A: 32 A geçer
    fuse = evaluate_section(_inp(device="GG", device_in_a=32, fuse_ia_a=150), 4, T)
    assert fuse.check("Aşırı yük koruması").status is CheckStatus.PASS
    fuse = evaluate_section(_inp(device="GG", device_in_a=35, fuse_ia_a=150), 4, T)
    assert fuse.check("Aşırı yük koruması").status is CheckStatus.FAIL


def test_thermal_short_circuit_withstand(T):
    ev = evaluate_section(_inp(ik_ka=6, clearing_time_s=0.4), 16, T)
    c = ev.check("Kısa devre ısıl dayanımı")
    assert ev.sc_min_section_mm2 == pytest.approx(6000 * math.sqrt(0.4) / 115)
    assert c.status is CheckStatus.FAIL                     # 16 < 33 mm²
    assert evaluate_section(_inp(ik_ka=6, clearing_time_s=0.4), 35, T).check("Kısa devre ısıl dayanımı").status \
        is CheckStatus.PASS
    small = evaluate_section(_inp(ik_ka=10, clearing_time_s=1.0), 50, T)
    assert small.check("Kısa devre ısıl dayanımı").status is CheckStatus.FAIL     # 10000/115 = 87 mm²
    long_t = evaluate_section(_inp(ik_ka=1, clearing_time_s=6), 16, T)
    assert long_t.check("Kısa devre ısıl dayanımı").status is CheckStatus.NO_DATA


def test_min_short_circuit_length_matches_guide_example(T):
    # EIG örnek 1: 10 mm² Cu, 3 fazlı 3 iletkenli 400 V, Im = 700 A ±%20 → Lmax ≈ 0,8·400·10 / (2·0,0237·840) ≈ 80 m
    inp = _inp(system="3F", has_neutral=False, insulation="XLPE", length_m=50, current_a=40, vdrop_limit_pct=8,
               device="KESICI", device_in_a=50, cb_im_a=700)
    ev = evaluate_section(inp, 10, T)
    assert ev.im_worst_a == pytest.approx(840)
    assert ev.max_length_sc_m == pytest.approx(0.8 * 400 * 10 / (2 * 0.0237 * 840), rel=0.03)
    assert ev.check("Hat sonu kısa devrede açma").status is CheckStatus.PASS
    far = evaluate_section(LineInput(**{**inp.__dict__, "length_m": 120}), 10, T)
    assert far.check("Hat sonu kısa devrede açma").status is CheckStatus.FAIL


def test_optional_checks_are_not_checked_not_passed(T):
    ev = evaluate_section(_inp(), 10, T)
    assert ev.check("Aşırı yük koruması").status is CheckStatus.NOT_CHECKED
    assert ev.check("Kısa devre ısıl dayanımı").status is CheckStatus.NOT_CHECKED
    res = size_line(_inp(), T)
    assert any("Koruma cihazı girilmedi" in w for w in res.warnings)


# ------------------------------------------------------------------ girdiler
@pytest.mark.parametrize("kw,msg", [
    ({"length_m": 0}, "Hat uzunluğu"),
    ({"current_a": -1}, "Yük akımı"),
    ({"vdrop_limit_pct": None}, "sınırı"),
    ({"cos_phi": 1.5}, "cos"),
    ({"material": "AL", "conductor_class": 5}, "Esnek"),
    ({"device": "MCB", "device_in_a": None}, "In"),
    ({"upstream_vdrop_pct": 3.0}, "Önceki"),
])
def test_input_validation_messages(kw, msg):
    with pytest.raises(LineInputError, match=msg):
        size_line(_inp(**kw))


def test_three_phase_voltage_warning():
    res = size_line(_inp(system="3F", voltage_v=230))
    assert any("fazlar arası" in w for w in res.warnings)


def test_pdf_report(tmp_path):
    pytest.importorskip("reportlab")
    from line_sizing.report import build_line_report

    res = size_line(_inp(device="MCB", device_in_a=25, ik_ka=6, clearing_time_s=0.1, label="Test hattı"))
    out = build_line_report(res, tmp_path / "hat.pdf")
    assert out.is_file() and out.stat().st_size > 3000
    try:
        from pypdf import PdfReader
    except ImportError:
        return
    text = "".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "Hat Hesabı Raporu" in text and "Kaynak tablolar" in text and "önerilen kesit" in text
