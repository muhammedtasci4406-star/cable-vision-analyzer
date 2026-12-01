"""v0.10: Simülasyon penceresi uçtan uca (arka plan iş parçacığı, tablo, PDF) ve sanal kamera ile canlı analiz."""

from __future__ import annotations

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import CameraConfig
from simulation.cable_model import PRESETS
from simulation.live_scene import SimulationScene
from simulation.virtual_camera import VirtualCamera

CFG = CameraConfig(backends=("FAKE",), max_probe_index=1, disconnect_fail_threshold=5,
                   disconnect_timeout_s=2.0, preview_max_fps=100.0)


def test_simulation_dialog_runs_and_exports_pdf(qtbot, tmp_path):
    from interface.simulation_dialog import SimulationDialog

    dlg = SimulationDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    dlg.preset.setCurrentText("3 damarlı kablo uç kesiti Ø9,8 mm")
    dlg.use_yolo.setChecked(False)
    frames = []
    dlg.run()
    dlg._worker.frame.connect(frames.append)
    qtbot.waitUntil(lambda: bool(dlg.reports), timeout=60000)
    assert dlg.table.rowCount() >= 3
    assert "SİMÜLASYON" in dlg.text.toPlainText()
    out = dlg.export_pdf(str(tmp_path / "r.pdf"))
    assert out.exists() and out.stat().st_size > 10000
    dlg.close()


def test_simulation_dialog_rejects_impossible_spec(qtbot, tmp_path):
    from interface.simulation_dialog import SimulationDialog

    dlg = SimulationDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    dlg.preset.setCurrentText("3 damarlı kablo uç kesiti Ø9,8 mm")
    dlg.cored.setValue(9.0)                 # damar kılıfa sığmaz
    dlg.run()
    assert "Parametre hatası" in dlg.text.toPlainText()
    assert dlg.btn_run.isEnabled()


def test_live_analysis_on_virtual_camera(qtbot):
    spec = PRESETS["Düz kılıflı kablo Ø6 mm — arka ışık (çap)"]
    sc = SimulationScene(spec, VirtualCamera(width=640, height=360), enter_s=0.1, fixture=True)
    dev = FakeDevice(width=640, height=360, supported_resolutions=((640, 360),), frame_source=sc.frame_source)
    ctrl = CameraController(CFG, FakeCameraFactory({0: dev}), grab_interval_ms=20)
    ctrl.start()
    try:
        results = []
        ctrl.analysis_ready.connect(results.append)
        with qtbot.waitSignal(ctrl.opened, timeout=5000):
            ctrl.open_camera(0, "FAKE", 0, 0)
        ctrl.set_roi_fraction(0.9)
        ctrl.set_live_analysis(True)
        qtbot.waitUntil(lambda: any(r.diameter_px.value for r in results), timeout=15000)
        r = [r for r in results if r.diameter_px.value][-1]
        truth_px = sc.truth["outer_d_px"]
        assert abs(r.diameter_px.value - truth_px) / truth_px < 0.03
    finally:
        ctrl.shutdown()
