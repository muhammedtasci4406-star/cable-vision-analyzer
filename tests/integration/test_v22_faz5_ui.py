"""CVA 1.0 Faz 5 arayüz: uygunluk panelinde kalite kararı, kalibrasyon kapısı, uç kesit karşılaştırması,
kalite kuralları penceresi ve PDF bölümü. Ürün kayıtları TEST VERİSİDİR; görüntüler SENTETİKTİR."""

from __future__ import annotations

from types import SimpleNamespace

from calibration.scale_model import ScaleCalibration, ShapeKind
from catalog.catalog_db import CatalogDB
from core.status import MeasurementStatus
from core.types import MeasuredValue
from interface.conformity_panel import ConformityPanel
from interface.qc_rules_dialog import QcRulesDialog
from quality_control.qc import CalibrationGate, QcStatus
from quality_control.rules import load_rules

SRC = {"manufacturer": "TEST ÜRETİCİ", "manufacturer_doc": "test-belgesi.pdf s.1",
       "data_source": "birim testi (gerçek ürün değil)"}


def _product(**kw):
    db = CatalogDB()
    db.upsert({"id": "R", "cable_name": "TEST 4 damar", "family": "N2XY", "main_category": "ALCAK_GERILIM",
               "outer_diameter_min_mm": 17.0, "outer_diameter_max_mm": 19.0, **kw, **SRC})
    return db.get("R")


def _side(v):
    mm = MeasuredValue(v, "mm", MeasurementStatus.OK, "t", std_uncertainty=0.05, expanded_uncertainty=0.1,
                       coverage_factor=2.0, calibration_id="KAL")
    return SimpleNamespace(kind=ShapeKind.SIDE, diameter_mm=mm, diameter_px=None, shape=None)


def test_panel_quality_label_follows_gate(qtbot):
    p = ConformityPanel()
    qtbot.addWidget(p)
    gate = {"g": CalibrationGate("KAL", True, True)}
    p.gate_provider = lambda: gate["g"]
    p.set_product(_product())
    p.update_result(_side(18.0))
    assert p.qc_report.overall is QcStatus.PASS and p.qc_label.text() == "Kalite kararı: GEÇ"
    assert p.table.columnCount() == 6 and p.table.item(0, 5).text() == "GEÇ"
    gate["g"] = CalibrationGate.from_scale(ScaleCalibration.from_reference(18.0, 400.0, ShapeKind.SIDE))
    p.refresh()
    assert p.qc_report.overall is QcStatus.UNVERIFIED and "DOĞRULANMADI" in p.qc_label.text()
    assert any("GEÇ verilemez" in n for n in p.notes_label.text().splitlines())
    p.update_result(_side(20.0))
    assert p.qc_report.overall is QcStatus.WARNING                 # sınır dışı görünüyor, KAL kesin değil
    assert p.as_dict()["qc"]["overall"] == "WARNING"


def test_panel_uses_section_and_rules(qtbot, tmp_path):
    from cross_section.analysis import analyze_cross_section
    from cross_section.synthetic import render_cross_section

    img, _t = render_cross_section(n_cores=4)
    sc = ScaleCalibration(mm_per_px=0.05, calibration_id="KAL", kind=ShapeKind.ROUND, method="PIN_REGRESSION")
    res = analyze_cross_section(img, scale=sc)
    p = ConformityPanel()
    qtbot.addWidget(p)
    p.gate_provider = lambda: CalibrationGate("KAL", True, True)
    p.rules_provider = lambda: load_rules(tmp_path)
    p.set_product(_product(core_count=3, sheath_thickness_mm=res.sheath["mm"]["t_min_mm"]))
    p.set_section(res)
    labels = [p.table.item(i, 0).text() for i in range(p.table.rowCount())]
    assert "Damar sayısı" in labels and "Dış kılıf en ince" in labels
    cc = [c for c in p.qc_report.checks if c.key == "core_count"][0]
    assert cc.status is QcStatus.WARNING                          # 4 bulundu, kaynakta 3; sayım doğrulanmamış
    sh = [c for c in p.qc_report.checks if c.key == "sheath_min"][0]
    assert sh.status is QcStatus.UNVERIFIED                        # kural yok
    d = QcRulesDialog(tmp_path)
    qtbot.addWidget(d)
    on, a, b, src = d.rows["sheath"]
    on.setChecked(True)
    a.setValue(0.85)
    b.setValue(0.1)
    assert not d.save() and "kaynağı" in d.status.text()           # kaynak zorunlu
    src.setText("TEST KURALI (birim testi)")
    with qtbot.waitSignal(d.rules_changed, timeout=1000):
        assert d.save()
    p.refresh()
    sh = [c for c in p.qc_report.checks if c.key == "sheath_min"][0]
    assert sh.status is QcStatus.PASS and "TEST KURALI" in sh.source


def test_pdf_has_quality_section(tmp_path):
    from reports.pdf_report import _qc_story, _styles, register_fonts
    from quality_control.evaluate import evaluate_product

    register_fonts()
    rep = evaluate_product(_product(), _side(18.0).diameter_mm, gate=CalibrationGate("KAL", True, True))
    story = _qc_story(rep.as_dict(), _styles())
    assert "GEÇ" in story[0].text and len(story) >= 3


def test_main_window_wiring(qtbot, tmp_path):
    from dataclasses import replace

    from camera.camera_worker import CameraController
    from camera.fake_capture import FakeCameraFactory, FakeDevice
    from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
    from interface.main_window import MainWindow

    cam = CameraConfig(backends=("FAKE",), max_probe_index=1)
    cfg = replace(DEFAULT_CONFIG, camera=cam,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "c", logs_dir=tmp_path / "l"))
    ctrl = CameraController(cam, FakeCameraFactory({0: FakeDevice()}), grab_interval_ms=10)
    ctrl.start()
    try:
        win = MainWindow(ctrl, cfg)
        qtbot.addWidget(win)
        assert not win.calibration_gate().mm_allowed
        win.scale = ScaleCalibration.from_reference(10.0, 200.0, ShapeKind.SIDE)
        g = win.calibration_gate()
        assert g.mm_allowed and not g.validated
        assert win.conformity_panel.gate_provider().calibration_id == win.scale.calibration_id
        d = win.open_qc_rules()
        assert d.isVisible() and win.qc_rules() == {}
        win.analysis_panel.last_section = SimpleNamespace(n_cores=2)
        win._on_analysis_finished("section", True)
        assert win.conformity_panel.section.n_cores == 2
        win._on_analysis_finished("section", False)
        assert win.conformity_panel.section is None
        assert any("Kalite kuralları" in a.text() for a in win.menu_meas.actions())
    finally:
        ctrl.shutdown(3000)
