"""v0.7: kamera MJPG/30 FPS ister; yavaş analiz kare okumayı yavaşlatmaz."""

import time

import cv2
import pytest

from camera.camera_manager import CameraManager
from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import CameraConfig

CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5,
                   disconnect_timeout_s=2.0, preview_max_fps=100.0)


class SpyFactory(FakeCameraFactory):
    def __init__(self, devices):
        super().__init__(devices)
        self.sets = []

    def __call__(self, index, api):
        cap = super().__call__(index, api)
        orig = cap.set

        def spy(prop, value):
            self.sets.append((prop, value))
            return orig(prop, value)
        cap.set = spy
        return cap


def test_manager_requests_mjpg_before_resolution_and_30fps():
    f = SpyFactory({0: FakeDevice()})
    m = CameraManager(CFG, f)
    m.open(0, "FAKE", 1920, 1080)
    props = [p for p, _ in f.sets]
    assert props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FRAME_WIDTH)
    assert (cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter.fourcc(*"MJPG"))) in f.sets
    assert (cv2.CAP_PROP_FPS, 30.0) in f.sets
    m.close()


def test_no_fourcc_request_when_disabled():
    f = SpyFactory({0: FakeDevice()})
    m = CameraManager(CameraConfig(backends=("FAKE",), preferred_fourcc=""), f)
    m.open(0, "FAKE", 640, 480)
    assert cv2.CAP_PROP_FOURCC not in [p for p, _ in f.sets]
    m.close()


def test_slow_analysis_does_not_slow_down_frame_reading(qtbot, monkeypatch):
    from image_processing.robust_locator import LiveLocator

    real = LiveLocator.analyze

    def slow(self, *a, **k):
        time.sleep(0.3)
        return real(self, *a, **k)
    monkeypatch.setattr(LiveLocator, "analyze", slow)
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480)})
    ctrl = CameraController(CFG, factory, grab_interval_ms=10)
    ctrl.start()
    try:
        fps = []
        results = []
        ctrl.fps_updated.connect(fps.append)
        ctrl.analysis_ready.connect(results.append)
        with qtbot.waitSignal(ctrl.opened, timeout=3000):
            ctrl.open_camera(0, "FAKE", 0, 0)
        ctrl.set_live_analysis(True)
        qtbot.waitUntil(lambda: len(fps) >= 2, timeout=5000)
        qtbot.wait(500)
        # v0.6: analiz okuma döngüsündeydi → 0,3 s analizde okuma ~3 FPS'e düşerdi
        assert fps[-1] > 25, fps
        assert 1 <= len(results) <= 6
    finally:
        assert ctrl.shutdown(3000)


def test_controller_seed_and_background_learning(qtbot):
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480)})
    ctrl = CameraController(CFG, factory, grab_interval_ms=10)
    ctrl.start()
    try:
        with qtbot.waitSignal(ctrl.opened, timeout=3000):
            ctrl.open_camera(0, "FAKE", 0, 0)
        with qtbot.waitSignal(ctrl.background_status, timeout=3000,
                              check_params_cb=lambda ok, msg: ok) as b:
            ctrl.learn_background(3)
        assert "öğrenildi" in b.args[1]
        results = []
        ctrl.analysis_ready.connect(results.append)
        ctrl.set_seed((320, 240))
        ctrl.set_live_analysis(True)
        qtbot.waitUntil(lambda: any(r.seed == (320.0, 240.0) for r in results), timeout=4000)
        ctrl.set_seed(None)
        qtbot.waitUntil(lambda: results[-1].seed is None, timeout=4000)
        with qtbot.waitSignal(ctrl.background_status, timeout=3000):
            ctrl.clear_background()
    finally:
        assert ctrl.shutdown(3000)


def test_image_view_maps_click_to_image_coordinates(qtbot):
    import numpy as np
    from interface.camera_widget import ImageView

    v = ImageView("x")
    qtbot.addWidget(v)
    v.resize(800, 600)
    v.show_frame(np.zeros((1080, 1920, 3), np.uint8))   # 800×450 gösterilir, dikey 75 px boşluk
    assert v.widget_to_image(400, 300) == (960.0, 540.0)
    assert v.widget_to_image(400, 10) is None
    x, y = v.widget_to_image(0, 75)
    assert abs(x) < 1e-6 and abs(y) < 1e-6
