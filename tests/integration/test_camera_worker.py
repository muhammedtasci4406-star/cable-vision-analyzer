"""CameraWorker / CameraController: gerçek QThread ile, sahte kamera üzerinden."""

import threading

import numpy as np
import pytest

from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import CameraConfig

CFG = CameraConfig(backends=("FAKE",), max_probe_index=3, disconnect_fail_threshold=5,
                   disconnect_timeout_s=2.0, preview_max_fps=100.0)


@pytest.fixture
def setup(qtbot):
    factory = FakeCameraFactory({0: FakeDevice(), 1: FakeDevice(width=640, height=480)})
    ctrl = CameraController(CFG, factory, grab_interval_ms=5)
    ctrl.start()
    yield ctrl, factory
    assert ctrl.shutdown(3000), "kamera iş parçacığı durmadı"


def _open(qtbot, ctrl, index=0, w=0, h=0):
    with qtbot.waitSignal(ctrl.opened, timeout=3000) as blocker:
        ctrl.open_camera(index, "FAKE", w, h)
    return blocker.args


def test_scan_lists_cameras(qtbot, setup):
    ctrl, _ = setup
    with qtbot.waitSignal(ctrl.cameras_found, timeout=3000) as b:
        ctrl.scan()
    cams = b.args[0]
    assert [c.index for c in cams] == [0, 1]


def test_camera_calls_never_run_on_gui_thread(qtbot):
    gui = threading.get_ident()
    calls = []
    base = FakeCameraFactory({0: FakeDevice()})

    def factory(index, api):
        calls.append(threading.get_ident())
        return base(index, api)

    ctrl = CameraController(CFG, factory, grab_interval_ms=5)
    ctrl.start()
    try:
        with qtbot.waitSignal(ctrl.cameras_found, timeout=3000):
            ctrl.scan()
        _open(qtbot, ctrl)
        with qtbot.waitSignal(ctrl.frame_ready, timeout=3000):
            pass
    finally:
        assert ctrl.shutdown(3000)
    assert calls and all(t != gui for t in calls)


def test_open_emits_info_and_properties_then_frames(qtbot, setup):
    ctrl, _ = setup
    info, props = _open(qtbot, ctrl)
    assert (info.frame_width, info.frame_height) == (1920, 1080)
    assert props.camera_id == "FAKE:0"
    frames = []
    ctrl.frame_ready.connect(frames.append)
    qtbot.waitUntil(lambda: len(frames) >= 5, timeout=3000)
    assert frames[0].shape == (1080, 1920, 3)


def test_capture_returns_independent_full_resolution_copy_with_metadata(qtbot, setup):
    ctrl, _ = setup
    _open(qtbot, ctrl, w=1280, h=720)
    qtbot.waitSignal(ctrl.frame_ready, timeout=3000).wait()
    with qtbot.waitSignal(ctrl.capture_ready, timeout=3000) as b:
        ctrl.capture()
    frame, meta = b.args
    assert frame.shape == (720, 1280, 3) and frame.dtype == np.uint8
    for key in ("timestamp", "software_version", "frame_index", "width", "height", "camera"):
        assert key in meta
    assert meta["camera"]["camera_id"] == "FAKE:0"
    assert meta["width"] == 1280


def test_capture_without_open_camera_gives_turkish_error(qtbot, setup):
    ctrl, _ = setup
    with qtbot.waitSignal(ctrl.error, timeout=3000) as b:
        ctrl.capture()
    code, msg = b.args
    assert code == "CAMERA_NOT_OPEN" and "kamerayı açın" in msg


def test_open_missing_camera_reports_error(qtbot, setup):
    ctrl, _ = setup
    with qtbot.waitSignal(ctrl.error, timeout=3000) as b:
        ctrl.open_camera(7, "FAKE", 0, 0)
    assert b.args[0] == "CAMERA_OPEN_FAILED"


def test_close_stops_frames(qtbot, setup):
    ctrl, _ = setup
    _open(qtbot, ctrl)
    with qtbot.waitSignal(ctrl.closed, timeout=3000):
        ctrl.close_camera()
    frames = []
    ctrl.frame_ready.connect(frames.append)
    qtbot.wait(200)
    assert frames == []


def test_unplug_emits_disconnected_and_releases(qtbot, setup):
    ctrl, factory = setup
    _open(qtbot, ctrl)
    cap = factory.created[-1]
    with qtbot.waitSignal(ctrl.disconnected, timeout=4000) as b:
        factory.unplug(0)
    assert "bağlantısı kesildi" in b.args[0]
    assert cap.released
    # yeniden takıldıktan sonra tekrar açılabilir
    factory.replug(0)
    _open(qtbot, ctrl)


def test_properties_and_resolution_probe(qtbot, setup):
    ctrl, _ = setup
    _open(qtbot, ctrl, w=1280, h=720)
    with qtbot.waitSignal(ctrl.properties_ready, timeout=5000) as b:
        ctrl.request_properties(True)
    props = b.args[0]
    assert props.supported_resolutions == ((640, 480), (1280, 720), (1920, 1080))
    # tarama sonrası canlı görüntü sürüyor
    qtbot.waitSignal(ctrl.frame_ready, timeout=3000).wait()


def test_set_property_result(qtbot, setup):
    ctrl, _ = setup
    _open(qtbot, ctrl)
    with qtbot.waitSignal(ctrl.property_set, timeout=3000) as b:
        ctrl.set_property("zoom", 2)
    assert not b.args[0].applied and "desteklenmiyor" in b.args[0].message_tr


def test_preview_backpressure_does_not_flood_gui(qtbot):
    """GUI kareyi işlemeden yeni kare gönderilmez; kuyruk birikmez."""
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480)})
    ctrl = CameraController(CFG, factory, grab_interval_ms=0)
    ctrl.start()
    try:
        _open(qtbot, ctrl, w=640, h=480)
        got = []
        ctrl.frame_ready.connect(lambda f: got.append(f))
        qtbot.wait(500)
        reads = sum(c._reads for c in factory.created)
    finally:
        assert ctrl.shutdown(3000)
    assert got, "hiç önizleme karesi gelmedi"
    # okuma hızı önizleme hızından çok daha yüksek olabilir; önizleme sınırlı kalmalı
    assert len(got) <= 0.5 * CFG.preview_max_fps + 5
    assert reads > len(got)


def test_shutdown_while_open_releases_camera(qtbot):
    factory = FakeCameraFactory({0: FakeDevice()})
    ctrl = CameraController(CFG, factory, grab_interval_ms=5)
    ctrl.start()
    _open(qtbot, ctrl)
    assert ctrl.shutdown(3000)
    assert factory.created[-1].released
    assert not ctrl.thread.isRunning()


# ---- canlı çap analizi -----------------------------------------------------

def test_live_analysis_emits_results_in_worker(qtbot, setup):
    from core.status import MeasurementStatus
    from image_processing.live_diameter import ShapeKind

    ctrl, _ = setup
    _open(qtbot, ctrl, w=1280, h=720)
    results = []
    ctrl.analysis_ready.connect(results.append)
    ctrl.set_roi_fraction(0.6)
    ctrl.set_live_analysis(True)
    qtbot.waitUntil(lambda: len(results) >= 3, timeout=4000)
    r = results[-1]
    assert r.kind is ShapeKind.SIDE and r.status is MeasurementStatus.OK
    # sahte kameranın bandı yüksekliğin 1/6'sı: 720/6 = 120 px
    assert abs(r.diameter_px.value - 120) < 1.0
    assert r.diameter_mm.status is MeasurementStatus.NOT_CALIBRATED
    ctrl.set_live_analysis(False)
    qtbot.wait(300)
    n = len(results)
    qtbot.wait(300)
    assert len(results) == n


def test_live_analysis_rate_limited(qtbot, setup):
    ctrl, _ = setup
    _open(qtbot, ctrl, w=640, h=480)
    results = []
    ctrl.analysis_ready.connect(results.append)
    ctrl.set_live_analysis(True)
    # Hız sınırı bir ÜST sınırdır (~10 Hz): ilk sonuç gelince 1 sn'lik pencerede sayılır.
    # Alt sınır yalnızca analizin çalıştığını gösterir; yavaş CI makinelerinde 1 sonuç yeter.
    qtbot.waitUntil(lambda: len(results) >= 1, timeout=10000)
    n0 = len(results)
    qtbot.wait(1000)
    assert 1 <= len(results) - n0 <= 12


def test_capture_includes_live_analysis_and_scale(qtbot, setup):
    from image_processing.live_diameter import ScaleCalibration, ShapeKind

    ctrl, _ = setup
    _open(qtbot, ctrl, w=640, h=480)
    ctrl.set_scale(ScaleCalibration.from_reference(10.0, 80.0, ShapeKind.SIDE))
    results = []
    ctrl.analysis_ready.connect(results.append)
    ctrl.set_live_analysis(True)
    qtbot.waitUntil(lambda: len(results) >= 2, timeout=3000)
    assert results[-1].diameter_mm.value is not None
    with qtbot.waitSignal(ctrl.capture_ready, timeout=3000) as b:
        ctrl.capture()
    meta = b.args[1]
    assert meta["live_analysis"]["kind"] == "SIDE"
    assert meta["scale"]["method"] == "QUICK_SINGLE_POINT"


def test_round_object_rescan_cycle_and_ai_fallback(qtbot, monkeypatch, tmp_path):
    """Yuvarlak nesne: belirli aralıkla tam tarama, arada takip; model yoksa klasik yöntem."""
    import ai.learned_detector as ld
    from image_processing.live_diameter import ShapeKind

    monkeypatch.setattr(ld, "DEFAULT_MODEL_PATH", tmp_path / "yok.onnx")
    monkeypatch.setattr(ld, "BUILTIN_MODEL_PATH", tmp_path / "yok2.onnx")
    import ai.yolo_runtime as yr                         # v0.10: yerleşik YOLO modeli de yok sayılır
    monkeypatch.setattr(yr, "USER_DIR", tmp_path)
    monkeypatch.setattr(yr, "BUILTIN_DIR", tmp_path)
    monkeypatch.setattr(yr, "_SEG", None)

    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="round")})
    ctrl = CameraController(CFG, factory, grab_interval_ms=5)
    ctrl.start()
    try:
        qtbot.waitUntil(lambda: "klasik" in ctrl.ai_message, timeout=10000)
        assert ctrl.ai_available is False and "klasik" in ctrl.ai_message
        ctrl.set_ai_enabled(True)                 # model yok: sessizce klasik kalır
        _open(qtbot, ctrl)
        results = []
        ctrl.analysis_ready.connect(results.append)
        ctrl.set_rescan_interval(0.5)
        ctrl.set_live_analysis(True)
        qtbot.waitUntil(lambda: sum(r.full_scan for r in results) >= 2
                        and any(not r.full_scan for r in results), timeout=30000)
        r = results[-1]
        assert r.kind is ShapeKind.ROUND and r.objects and not r.ai_used
        n_full = sum(x.full_scan for x in results)
        ctrl.rescan_now()
        qtbot.waitUntil(lambda: sum(x.full_scan for x in results) > n_full, timeout=10000)
    finally:
        assert ctrl.shutdown(3000)


def test_verifier_runs_in_worker_and_can_reject_everything(qtbot):
    """AI doğrulayıcı çalışan iş parçacığına gönderilir; her şeyi reddeden model nesne bırakmaz."""

    class RejectAll:
        def score(self, gray, grad, o):
            return 0.0

    class AcceptAll:
        def score(self, gray, grad, o):
            return 0.9

    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="round")})
    ctrl = CameraController(CFG, factory, grab_interval_ms=5)
    ctrl.start()
    try:
        _open(qtbot, ctrl)
        results = []
        ctrl.analysis_ready.connect(results.append)
        ctrl.set_rescan_interval(0.5)
        ctrl.set_verifier(AcceptAll(), 0.5)
        ctrl.set_live_analysis(True)
        qtbot.waitUntil(lambda: any(r.objects for r in results), timeout=5000)
        assert [o for r in results for o in r.objects][-1].ai_score == pytest.approx(0.9)
        ctrl.set_verifier(RejectAll(), 0.5)
        n = len(results)
        qtbot.waitUntil(lambda: len(results) > n + 3 and not results[-1].objects, timeout=5000)
    finally:
        assert ctrl.shutdown(3000)
