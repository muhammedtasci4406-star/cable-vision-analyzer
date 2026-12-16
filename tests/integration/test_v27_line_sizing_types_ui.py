"""v0.27 hat hesabı penceresi: kablo tipi seçimi, uygunluk, DC, üretici verisi içe aktarma, güven etiketi,
duyarlılık ve Türkiye yönetmeliği sınırları."""

from __future__ import annotations

from interface.line_sizing_window import LineSizingWindow


def _pick(combo, data):
    i = combo.findData(data)
    assert i >= 0, data
    combo.setCurrentIndex(i)


def _win(qtbot, tmp_path):
    w = LineSizingWindow(results_dir=tmp_path)
    qtbot.addWidget(w)
    return w


def test_type_selection_locks_material_and_lists_methods(qtbot, tmp_path):
    w = _win(qtbot, tmp_path)
    assert w.material_combo.isEnabled()
    _pick(w.type_combo, "H07V")
    assert not w.material_combo.isEnabled() and not w.insulation_combo.isEnabled()
    methods = [w.method_combo.itemData(i) for i in range(w.method_combo.count())]
    assert methods == ["A1", "B1"]
    assert w.class_combo.isEnabled() and w.class_combo.count() == 2
    _pick(w.type_combo, "NYM")
    i = w.method_combo.findData("D")
    assert "UYGUN DEĞİL" in w.method_combo.itemText(i)
    _pick(w.type_combo, None)
    assert w.material_combo.isEnabled() and w.insulation_combo.count() == 2


def test_forbidden_method_shows_reason(qtbot, tmp_path):
    w = _win(qtbot, tmp_path)
    _pick(w.type_combo, "NYM")
    _pick(w.method_combo, "D")
    res = w.calculate()
    assert res.recommended is None and res.suitability
    assert "Uygun değil" in w.conf_label.text() and "VERİ YOK" in w.conf_label.text()


def test_solar_type_switches_to_dc_and_calculates(qtbot, tmp_path):
    w = _win(qtbot, tmp_path)
    _pick(w.type_combo, "H1Z2Z2_K")
    assert w.system_combo.currentData() == "DC"
    assert not w.cos_spin.isEnabled() and not w.device_combo.isEnabled()
    _pick(w.method_combo, "PV_SURFACE")
    w.voltage_spin.setValue(800)
    w.current_spin.setValue(12)
    w.length_spin.setValue(40)
    res = w.calculate()
    assert res is not None and res.recommended is not None
    assert "DC" in w.vd_text.toPlainText()


def test_manufacturer_import_and_priority(qtbot, tmp_path):
    w = _win(qtbot, tmp_path)
    src = tmp_path / "u.csv"
    src.write_text("uretici;urun;kablo_tipi;kesit_mm2;r20_ohm_km;x_ohm_km;yontem;yuklu_iletken;akim_a;"
                   "referans_ortam_c;kaynak\nTest;N2XY 95;N2XY;95;0,193;0,072;F;3;320;30;test.pdf\n", encoding="utf-8")
    assert w.on_import_manufacturer(str(src)) == 1
    _pick(w.type_combo, "N2XY")
    assert w.product_combo.count() == 2
    w.product_combo.setCurrentIndex(1)
    _pick(w.system_combo, "3F")
    _pick(w.method_combo, "F")
    w.current_spin.setValue(250)
    w.length_spin.setValue(100)
    res = w.calculate()
    ev95 = next(e for e in res.evaluations if e.section_mm2 == 95)
    assert ev95.iz_table_a == 320 and ev95.data_source == "ÜRETİCİ VERİSİ"
    assert "Test" in w.conf_label.text()
    # bozuk dosya pencereyi düşürmez
    bad = tmp_path / "bad.csv"
    bad.write_text("uretici;urun\nA;B\n", encoding="utf-8")
    assert w.on_import_manufacturer(str(bad)) == 0 and "alınmadı" in w.input_status.text()
    # kalıcı: yeni pencere aynı ürünü görür
    w2 = _win(qtbot, tmp_path)
    _pick(w2.type_combo, "N2XY")
    assert w2.product_combo.count() == 2
    assert w.on_save_template(str(tmp_path / "s.csv")) is not None


def test_turkish_limits_and_sensitivity_panel(qtbot, tmp_path):
    w = _win(qtbot, tmp_path)
    assert tuple(w.limit_combo.currentData()) == ("TR_LIGHTING_SOCKET", 1.5)
    assert w.limit_spin.value() == 1.5 and "bağlantı kutusu" in w.limit_hint.text()
    _pick(w.type_combo, "H07RN_F")
    _pick(w.system_combo, "3F")
    _pick(w.method_combo, "E")
    w.cores_spin.setValue(5)
    w.current_spin.setValue(32)
    w.length_spin.setValue(25)
    keys = [w.limit_combo.itemData(i)[0] for i in range(w.limit_combo.count())]
    w.limit_combo.setCurrentIndex(keys.index("TR_TRAFO_TO_BUILDING"))
    assert w.limit_spin.value() == 5.0
    res = w.calculate()
    assert res.marginal and "SINIRDA" in w.sens_label.text() and "10 mm²" in w.sens_label.text()
