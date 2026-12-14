"""CVA 1.0 Faz 4 arayüz: manuel ölçüm modları (çok nokta, çember, çizgi profili, otomatikle karşılaştırma) ve
analiz panelinde yüzey kusur adayları. Görüntüler SENTETİKTİR."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from calibration.record import CalibrationRecord
from calibration.scale import fit_pin_regression
from core.status import MeasurementStatus
from core.types import MeasuredValue
from interface import analysis_panel as ap
from interface.manual_measure import CSV_HEADER, ManualMeasureDialog
from surface.synthetic import render_side_cable

REG = fit_pin_regression([2, 5, 10, 20], [20.1, 50.0, 100.2, 199.9], 0.001)


def _frame():
    ss = 8
    big = np.full((300 * ss, 400 * ss, 3), 200, np.uint8)
    cv2.circle(big, (int(200.5 * ss - 0.5), int(150.5 * ss - 0.5)), 100 * ss, (40, 40, 40), -1, cv2.LINE_8)
    return cv2.GaussianBlur(cv2.resize(big, (400, 300), interpolation=cv2.INTER_AREA), (0, 0), 1.2)


@pytest.fixture
def dlg(qtbot, tmp_path):
    d = ManualMeasureDialog(tmp_path)
    qtbot.addWidget(d)
    d.set_frame(_frame())
    return d


def test_polyline_mode_and_right_click(dlg):
    dlg.set_mode("COK_NOKTA")
    for p in [(10, 10), (40, 50), (40, 100)]:
        dlg.on_click(*p)
    assert dlg.result_any.length_px.value == pytest.approx(100.0)
    dlg.on_click(0, 0, button=2)                        # sağ tık son noktayı siler
    assert len(dlg.points) == 2 and dlg.result_any.length_px.value == pytest.approx(50.0)
    dlg.on_click(0, 0, button=2)
    assert dlg.rows == [] and not dlg.save_btn.isEnabled()


def test_circle_mode_with_scale_and_auto_compare(dlg):
    rec = CalibrationRecord("KAL-UI4", "ROUND", {"width": 400, "height": 300}, REG, None, None)
    dlg.scale_provider = rec.to_scale
    dlg.auto_provider = lambda: MeasuredValue(20.0, "mm", MeasurementStatus.OK, "oto", calibration_id="KAL-UI4",
                                              std_uncertainty=0.02, expanded_uncertainty=0.04, coverage_factor=2)
    dlg.set_mode("CEMBER")
    for a in np.linspace(0, 2 * math.pi, 6)[:-1]:
        dlg.on_click(200 + 98 * math.cos(a), 150 + 102 * math.sin(a))
    r = dlg.result_any
    assert r.diameter_px.value == pytest.approx(200, abs=0.6)
    assert r.diameter_mm.value is not None and r.diameter_mm.calibration_id == "KAL-UI4"
    assert "Otomatik ölçümle" in dlg.details.toPlainText() and "En =" in dlg.details.toPlainText()
    p = dlg.save_result()
    text = p.read_text("utf-8-sig")
    assert "mod" in CSV_HEADER and "CEMBER" in text and "KAL-UI4" in text


def test_profile_mode_without_calibration(dlg):
    dlg.set_mode("PROFIL")
    dlg.on_click(50, 150)
    dlg.on_click(350, 150)
    lp = dlg.result_any
    assert len(lp.edges) == 2 and len(lp.widths) == 1
    w = lp.widths[0]
    assert w.distance_px.value == pytest.approx(200, abs=0.8)
    assert w.distance_mm.value is None and w.distance_mm.status is MeasurementStatus.NOT_CALIBRATED
    assert "Kenar sayısı: 2" in dlg.readout.text()


def test_analysis_panel_surface_defects(qtbot, monkeypatch):
    monkeypatch.setattr(ap, "_yolo_assist", lambda frame: {})     # klasik bant bulucu yolu
    img, truths, _ = render_side_cable(size=(900, 360), defects=(("CIZIK", 0.3, 0.1, 60, 4),
                                                                ("KABARCIK", 0.7, -0.15, 14, 14)))
    p = ap.AnalysisPanel()
    qtbot.addWidget(p)
    p.frame_provider = lambda: img
    with qtbot.waitSignal(p.analysis_finished, timeout=30000) as blk:
        assert p.run("defects") is True
    assert blk.args == ["defects", True]
    res = p.last_defects
    for t in truths:
        assert min(math.hypot(c.x - t.x, c.y - t.y) for c in res.candidates) < 6
    assert "ADAY" in p.defects_label.text() and "klasik bant bulucu" in p.defects_label.text()
    assert p.results["defects"]["candidates"]


def test_navigation_manual_is_variable():
    from interface import navigation as nav

    item = [i for i in nav.PAGES if i.key == "manual"][0]
    assert item.status == nav.STATUS_VAR
