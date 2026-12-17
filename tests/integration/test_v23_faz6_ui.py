"""CVA 1.0 Faz 6 arayüz: DatabaseWorker sinyalleri, geçmiş grafiği paneli, Excel dışa aktarma, ana pencere
bağlantısı. Kayıtlar TEST VERİSİDİR."""

from __future__ import annotations

from dataclasses import replace

import pytest

from database.worker import DatabaseWorker
from interface.trend_panel import TrendPanel
from workspace.project_db import ProjectDB


def _db(tmp_path):
    p = tmp_path / "w.sqlite"
    db = ProjectDB(p)
    pid = db.ensure_default_project()
    a = db.create_sample(pid, "A")
    s = db.create_session(a)
    for v, q in ((10.0, "PASS"), (10.2, "FAIL"), (None, None)):
        db.add_measurement(s, {"kind": "SIDE", "diameter_mm": {"value": v, "expanded_uncertainty": 0.02},
                               "conformity": {"qc": {"overall": q}} if q else {}})
    db.close()
    return p, a


def test_worker_success_and_failure_signals(qtbot, tmp_path):
    p, _ = _db(tmp_path)
    w = DatabaseWorker(p)
    with qtbot.waitSignal(w.finished, timeout=5000) as ok:
        w.submit("n", lambda repo: len(repo.samples()))
    assert ok.args == ["n", 1]

    def boom(_repo):
        raise ValueError("bilerek")

    with qtbot.waitSignal(w.failed, timeout=5000) as bad:
        w.submit("x", boom)
    assert bad.args[0] == "x" and "ValueError: bilerek" in bad.args[1]
    assert w.shutdown() and w.pending == 0


def test_trend_panel_loads_points_and_writes_excel(qtbot, tmp_path):
    p, a = _db(tmp_path)
    panel = TrendPanel(p)
    qtbot.addWidget(panel)
    qtbot.waitUntil(lambda: panel.sample_combo.count() == 2 and len(panel.points) == 2, timeout=5000)
    assert [round(pt[1], 3) for pt in panel.points] == [10.0, 10.2]          # mm'siz ölçüm çizilmez
    assert "3 ölçüm, 2 tanesinde değer var" in panel.stats_label.text()
    with qtbot.waitSignal(panel.loaded, timeout=5000) as sig:
        panel.view_combo.setCurrentIndex(panel.view_combo.findData("ROUND"))
    assert sig.args == [0]
    out = tmp_path / "rapor.xlsx"
    with qtbot.waitSignal(panel.excel_written, timeout=10000) as ex:
        panel.export_excel(out)
    assert ex.args == [str(out)] and out.exists() and out.stat().st_size > 0
    panel.shutdown()


@pytest.fixture
def window(qtbot, tmp_path):
    from camera.camera_worker import CameraController
    from camera.fake_capture import FakeCameraFactory, FakeDevice
    from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
    from interface.main_window import MainWindow

    cam = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5, disconnect_timeout_s=2.0)
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    ctrl = CameraController(cam, FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="ring")}),
                            grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, replace(DEFAULT_CONFIG, camera=cam, paths=paths))
    qtbot.addWidget(win)
    yield win
    ctrl.shutdown(3000)


def test_main_window_has_history_tab_and_excel_menu(window):
    win = window
    tabs = [win.bottom_tabs.tabText(i) for i in range(win.bottom_tabs.count())]
    assert tabs[:2] == ["Ölçüm Geçmişi", "Geçmiş Grafiği"]     # v0.29: Geçmiş ve Raporlar sayfası
    actions = [a.text() for m in win.menuBar().actions() if m.menu() for a in m.menu().actions()]
    assert "Excel raporu…" in actions
    assert win.trend_panel.db_path == str(win.workspace.path)
    win.close()                                      # closeEvent bekleyen işi bitirip kapatır
    assert win.trend_panel.worker.pool.activeThreadCount() == 0


def test_trend_panel_other_quantity(qtbot, tmp_path):
    db = ProjectDB(tmp_path / "q.sqlite")
    sid = db.create_session(db.create_sample(db.ensure_default_project(), "A"))
    for t in (1.20, 1.25):
        db.add_measurement(sid, {"kind": "ROUND", "diameter_mm": {"value": 12.0},
                                 "analyses": {"section": {"sheath": {"mm": {"t_min_mm": t, "t_min_U_mm": 0.05}}}}})
    db.close()
    panel = TrendPanel(tmp_path / "q.sqlite")
    qtbot.addWidget(panel)
    qtbot.waitUntil(lambda: len(panel.points) == 2, timeout=5000)
    panel.quantity_combo.setCurrentIndex(panel.quantity_combo.findData("kilif_min"))
    qtbot.waitUntil(lambda: panel.rows_with_data and [p[1] for p in panel.points] == [1.20, 1.25], timeout=5000)
    assert "Dış kılıf en ince" in panel.stats_label.text()
    panel.quantity_combo.setCurrentIndex(panel.quantity_combo.findData("ic_cap"))
    qtbot.waitUntil(lambda: panel.rows_with_data and panel.points == [], timeout=5000)
    panel.shutdown()
