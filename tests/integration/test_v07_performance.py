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
    import camera.analysis_worker as aw

    real = aw.analyze_frame

    def slow(*a, **k):
        time.sleep(0.3)
        return real(*a, **k)
    monkeypatch.setattr(aw, "analyze_frame", slow)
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
