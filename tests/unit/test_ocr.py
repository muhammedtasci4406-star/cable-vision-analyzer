"""Kılıf baskısı çözümleme, katalog eşleştirme ve OCR akışı testleri.

Görüntü testleri sentetik baskı kullanır; gerçek kablo baskısında başarıyı göstermez.
"""

import numpy as np
import pytest

from catalog.cable_catalog import Catalog, CatalogEntry, load_catalog
from ocr.engine import read_print
from ocr.print_parser import parse_print, match_print
from ocr.synthetic import DEFAULT_TEXT, render_print


@pytest.mark.parametrize("text", [
    "HES KABLO N2XY 4x16 mm² 0,6/1 kV TS IEC 60502-1 2025 0125 m",
    "HESKABL0N2XY4x16mm20.6/1kVTSIEC60502-120250125m",          # boşluksuz OCR çıktısı, O/0
    "HES KABLO N2XY 4×16 mm2 0.6/1 kV TS IEC 60502-1 2025 0125 m",
])
def test_parse_lv_print_clean_and_noisy(text):
    i = parse_print(text)
    assert i.manufacturer == "HES Kablo"
    assert i.family == "N2XY"
    assert i.construction == "4x16" and i.core_count == 4 and i.cross_section_mm2 == 16
    assert i.voltage == "0,6/1 kV"
    assert i.standard == "TS IEC 60502-1"
    assert i.year == 2025 and i.meter_mark == 125


def test_parse_mv_screen_section_is_not_a_core():
    i = parse_print("N2XSY 1x150/25 12/20 kV IEC 60502-2 2024")
    assert i.family == "N2XSY" and i.construction == "1x150/25" and i.core_count == 1
    assert i.voltage == "12/20 kV" and i.standard == "IEC 60502-2" and i.year == 2024
    assert any("ekran" in n for n in i.notes)


def test_parse_reduced_neutral_and_volts():
    i = parse_print("NYY 3x25+16 0,6/1 kV")
    assert i.construction == "3x25+16" and i.core_count == 4
    j = parse_print("H05VV-F 3G1,5 300/500V")
    assert j.construction == "3x1,5" and j.voltage == "0,3/0,5 kV"


def test_parse_merged_voltage_digits():
    i = parse_print("N2XSY1x150/2512/20kV")
    assert i.voltage == "12/20 kV" and i.construction == "1x150/25"


def test_parse_unknown_text_has_no_fields():
    i = parse_print("lorem ipsum")
    assert i.found_fields == 0 and i.family is None and i.voltage is None
    assert any("tanınmadı" in n for n in i.notes)


def _entry(id_, fam, c, man=""):
    return CatalogEntry(id=id_, family=fam, designation=f"{fam} {c}", construction=c, description="",
                        standard="", voltage="", category="", outer_diameter_nominal_mm=10.0,
                        outer_diameter_min_mm=9.0, outer_diameter_max_mm=11.0, range_source="test",
                        verified=False, manufacturer=man)


def _cat():
    return Catalog("test", "0", "", (_entry("a", "N2XY", "4x16", "HES Kablo"), _entry("b", "N2XY", "4x16"),
                                     _entry("c", "N2XY", "4x25"), _entry("d", "NYY", "4x16")))


def test_match_levels_and_order():
    m = match_print(parse_print("HES KABLO N2XY 4x16 0,6/1 kV"), _cat())
    assert [x.level for x in m] == ["TAM", "AILE_YAPI", "AILE"]
    assert m[0].id == "a"
    assert "d" not in {x.id for x in m}           # başka ailenin aynı yapısı eşleşme sayılmaz


def test_match_family_not_in_catalog_gives_nothing():
    assert match_print(parse_print("N2XSY 1x150/25 12/20 kV"), _cat()) == ()


def test_match_structure_only_when_family_unknown():
    m = match_print(parse_print("XYZQ 4x16"), _cat())
    assert m and all(x.level == "YAPI" for x in m)


def test_read_print_without_engine_reports_missing(monkeypatch):
    import ocr.engine as eng

    monkeypatch.setattr(eng, "get_engine", lambda: (None, None, "OCR motoru kurulu değil"))
    r = read_print(render_print())
    assert r.info.raw_text == "" and r.engine is None and r.confidence is None
    assert "kurulu değil" in r.summary_tr()


def test_read_print_with_injected_engine():
    calls = []

    def fake(img):
        calls.append(img.shape)
        return [("N2XY 4x16 0,6/1 kV", 0.9, None)]

    r = read_print(render_print(), catalog=_cat(), engine=fake)
    assert r.info.family == "N2XY" and r.matches and r.matches[0].level == "AILE_YAPI"
    assert calls and calls[0][0] > 0


def test_read_print_empty_engine_output_warns():
    r = read_print(render_print(), engine=lambda img: [])
    assert r.info.raw_text == "" and any("yazı bulunamadı" in w for w in r.warnings)




@pytest.mark.parametrize("kw", [dict(), dict(upside_down=True, angle_deg=-5), dict(angle_deg=10, blur=1.5, noise=6)])
def test_rapidocr_reads_synthetic_print(kw):
    pytest.importorskip("rapidocr_onnxruntime")
    from ocr.engine import get_engine, reset_engine_cache

    reset_engine_cache()
    if get_engine()[0] is None:
        pytest.skip("RapidOCR yüklenemedi")
    r = read_print(render_print(DEFAULT_TEXT, **kw), catalog=load_catalog())
    assert r.info.family == "N2XY" and r.info.construction == "4x16" and r.info.voltage == "0,6/1 kV"
    assert r.engine and r.confidence is not None
