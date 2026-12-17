"""v0.26 hat hesabı penceresi: ayrı sekmeler, hesap, ayrıntı sekmeleri, PDF ve ana menü bağlantısı."""

from __future__ import annotations

from interface.line_sizing_window import LineSizingWindow


def test_window_has_separate_tabs(qtbot):
    w = LineSizingWindow()
    qtbot.addWidget(w)
    names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    assert names == ["1. Hat Bilgileri", "2. Kesit Seçimi", "3. Gerilim Düşümü", "4. Akım Kapasitesi",
                     "5. Koruma ve Kısa Devre", "6. Kaynak Tablolar", "7. Tesisat",
                     "8. Topraklama ve Kabul"]
    assert w.src_table.rowCount() >= 10


def test_calculate_fills_all_tabs(qtbot, tmp_path):
    w = LineSizingWindow()
    qtbot.addWidget(w)
    w.length_spin.setValue(50)
    w.current_spin.setValue(20)
    w.device_combo.setCurrentIndex(w.device_combo.findData("MCB"))
    w.in_edit.setText("25")
    w.ik_edit.setText("6")
    w.t_edit.setText("0,1")
    res = w.calculate()
    assert res is not None and res.recommended is not None
    assert w.tabs.currentIndex() == 1
    assert w.sel_table.rowCount() == len(res.evaluations)
    assert "önerilen kesit" in w.summary_label.text()
    assert w.amp_table.rowCount() >= 3 and w.prot_table.rowCount() == 3
    assert "gerilim düşümü" in w.vd_text.toPlainText()
    # başka satır seçilince ayrıntı değişir
    w.sel_table.selectRow(0)
    assert w.selected.section_mm2 == res.evaluations[0].section_mm2
    out = w.on_export_pdf(str(tmp_path / "hat.pdf"))
    assert out is not None and out.is_file()


def test_input_error_is_shown_not_raised(qtbot):
    w = LineSizingWindow()
    qtbot.addWidget(w)
    w.in_edit.setText("abc")
    w.device_combo.setCurrentIndex(w.device_combo.findData("MCB"))
    assert w.calculate() is None and "Girdi hatası" in w.input_status.text()


def test_method_switch_enables_ground_fields(qtbot):
    w = LineSizingWindow()
    qtbot.addWidget(w)
    w.method_combo.setCurrentIndex(w.method_combo.findData("D"))
    assert w.ground_spin.isEnabled() and not w.ambient_spin.isEnabled()
    w.method_combo.setCurrentIndex(w.method_combo.findData("E"))
    assert w.arr_combo.findData("PERF_TRAY_SINGLE") >= 0 and w.arr_combo.findData("WALL_SINGLE") < 0
    w.system_combo.setCurrentIndex(1)
    assert w.voltage_spin.value() == 400


def test_main_window_menu_opens_line_sizing(qtbot, tmp_path, monkeypatch):
    import interface.main_window as mw
    from interface.navigation import PAGE_BY_KEY

    assert PAGE_BY_KEY["line_sizing"].target == "call:open_line_sizing"
    assert hasattr(mw.MainWindow, "open_line_sizing")
