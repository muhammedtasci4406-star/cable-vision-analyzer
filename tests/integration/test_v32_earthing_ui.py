"""v0.32: hat hesabı penceresi 8. sekme."""

from interface.line_sizing_window import LineSizingWindow


def test_earthing_tab_flow(qtbot, tmp_path):
    w = LineSizingWindow(results_dir=tmp_path)
    qtbot.addWidget(w)
    p = w.earthing_panel
    assert w.tabs.tabText(7) == "8. Topraklama ve Kabul"
    assert "VERİ YOK" in p.zs_label.text()             # Ze girilmedi
    p.ze_edit.setText("0,35")
    p.recompute()
    assert "Zs kontrolü" in p.zs_label.text()
    assert p.last_zs_max is not None
    p.earthing_combo.setCurrentIndex(1)
    p.ra_edit.setText("100")
    p.recompute()
    assert "TT / RCD" in p.zs_label.text() and p.last_zs_max is None
    assert "VERİ YOK" in p.econ_label.text()
    p.prices_edit.setText("2,5:20 4:30 6:45")
    p.recompute()
    assert "En düşük toplam maliyet" in p.econ_label.text()


def test_take_from_line_and_save_record(qtbot, tmp_path):
    w = LineSizingWindow(results_dir=tmp_path)
    qtbot.addWidget(w)
    res = w.calculate()
    p = w.earthing_panel
    assert p.take_from_line()
    if res is not None and res.recommended is not None:
        assert p.section_spin.value() == res.recommended.section_mm2
    p.circuit_edit.setText("D1 - Priz")
    p.ir_edit.setText("250")
    p.t1_edit.setText("22")
    rid = p.save_record()
    assert rid == 1 and p.table.rowCount() == 1
    assert p.table.item(0, 6).text() == "GEÇ"
    p.circuit_edit.setText("")
    assert p.save_record() is None
