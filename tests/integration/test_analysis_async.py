"""v0.11 P0: Analiz sekmesi hesapları arka planda çalışır, arayüz donmaz."""

from __future__ import annotations

import time

import numpy as np
from PyQt5.QtCore import QTimer

import interface.analysis_panel as ap


class _FakeRes:
    n_cores = 2
    warnings = ()
    processing_ms = 1.0

    def summary_tr(self) -> str:
        return "Damar sayısı: 2"

    def as_dict(self) -> dict:
        return {"n_cores": 2}


def _slow_section(frame, scale, catalog, expected):
    time.sleep(0.6)
    return _FakeRes(), {}


def _panel(qtbot, monkeypatch, fn=_slow_section):
    monkeypatch.setattr(ap, "compute_section", fn)
    monkeypatch.setattr(ap.AnalysisPanel, "_apply_section",
                        lambda self, frame, res, extra: setattr(self, "last_section", res) or res)
    p = ap.AnalysisPanel()
    qtbot.addWidget(p)
    p.frame_provider = lambda: np.zeros((40, 40, 3), np.uint8)
    return p


def test_section_runs_in_background_and_gui_stays_responsive(qtbot, monkeypatch):
    p = _panel(qtbot, monkeypatch)
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    timer.start(20)
    t0 = time.perf_counter()
    assert p.run("section") is True
    assert time.perf_counter() - t0 < 0.3            # run() hemen döner
    assert p.busy and not p.section_button.isEnabled()
    assert p.run("winding") is False                  # aynı anda ikinci analiz başlatılmaz
    with qtbot.waitSignal(p.analysis_finished, timeout=5000) as blocker:
        pass
    timer.stop()
    assert blocker.args == ["section", True]
    assert p.last_section is not None and not p.busy and p.section_button.isEnabled()
    assert len(ticks) >= 10                           # analiz sürerken olay döngüsü işledi


def test_error_in_worker_is_reported_not_swallowed(qtbot, monkeypatch):
    def boom(*a):
        raise RuntimeError("bozuk kare")

    p = _panel(qtbot, monkeypatch, boom)
    logs = []
    p.log.connect(logs.append)
    with qtbot.waitSignal(p.analysis_finished, timeout=5000) as blocker:
        p.run("section")
    assert blocker.args == ["section", False]
    assert "bozuk kare" in p.section_label.text()
    assert any("başarısız" in m for m in logs)


def test_result_discarded_if_new_frame_captured_meanwhile(qtbot, monkeypatch):
    p = _panel(qtbot, monkeypatch)
    with qtbot.waitSignal(p.analysis_finished, timeout=5000) as blocker:
        p.run("section")
        p.reset()                                     # yeni kare yakalandı
    assert blocker.args == ["section", False]
    assert p.last_section is None and p.results == {}
