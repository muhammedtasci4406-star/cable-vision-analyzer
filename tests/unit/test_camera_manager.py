import cv2
import numpy as np
import pytest

from camera.camera_manager import (
    CameraManager,
    CameraState,
    PropertySupport,
    decode_fourcc,
)
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import CameraConfig
from core.errors import CameraDisconnectedError, CameraNotOpenError, CameraOpenError, CameraPropertyError

CFG = CameraConfig(backends=("FAKE",), max_probe_index=5, disconnect_fail_threshold=5,
                   disconnect_timeout_s=3.0)


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(devices=None, clock=None):
    factory = FakeCameraFactory(devices)
    return CameraManager(CFG, factory, clock or FakeClock()), factory


# ---- tarama -------------------------------------------------------------

def test_scan_finds_devices_and_releases_them():
    mgr, factory = make({0: FakeDevice(), 1: FakeDevice(width=640, height=480)})
    cams = mgr.scan()
    assert [(c.index, c.frame_width, c.frame_height) for c in cams] == [(0, 1280, 720), (1, 640, 480)]
    assert all(c.backend == "FAKE" for c in cams)
    assert all(cap.released for cap in factory.created)
    assert mgr.state is CameraState.CLOSED


def test_scan_with_no_camera_returns_empty_list():
    mgr, _ = make({})
    assert mgr.scan() == []


def test_scan_skips_device_that_fails_to_open():
    mgr, _ = make({0: FakeDevice(open_fails=True), 1: FakeDevice()})
    assert [c.index for c in mgr.scan()] == [1]


def test_scan_stops_after_consecutive_misses():
    mgr, factory = make({0: FakeDevice()})
    mgr.scan(stop_after_misses=2)
    assert len(factory.created) == 3  # 0 bulundu, 1 ve 2 yok -> dur


def test_scan_does_not_reopen_the_open_camera():
    mgr, factory = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    n_before = len(factory.requested_indices)
    cams = mgr.scan()
    assert cams[0].index == 0
    assert 0 not in factory.requested_indices[n_before:]
    assert mgr.read() is not None  # açık kamera bozulmadı


# ---- açma / kapama ------------------------------------------------------

def test_open_applies_preferred_resolution_and_reads_real_frame_size():
    mgr, _ = make({0: FakeDevice()})
    info = mgr.open(0, "FAKE")
    assert (info.frame_width, info.frame_height) == (1920, 1080)
    assert mgr.state is CameraState.OPEN and mgr.is_open
    frame = mgr.read()
    assert frame.shape == (1080, 1920, 3) and frame.dtype == np.uint8


def test_open_unsupported_resolution_warns_with_actual_size():
    mgr, _ = make({0: FakeDevice(supported_resolutions=((640, 480), (1280, 720)))})
    info = mgr.open(0, "FAKE", 1920, 1080)
    assert (info.frame_width, info.frame_height) == (1280, 720)
    props = mgr.read_properties()
    assert any("1920×1080 uygulanamadı" in w for w in props.warnings)


def test_open_without_sending_resolution_keeps_device_default():
    mgr, _ = make({0: FakeDevice(width=640, height=480)})
    info = mgr.open(0, "FAKE", -1, -1)
    assert (info.frame_width, info.frame_height) == (640, 480)


def test_open_missing_camera_raises_turkish_error():
    mgr, factory = make({})
    with pytest.raises(CameraOpenError) as ei:
        mgr.open(3, "FAKE")
    assert "açılamadı" in ei.value.message_tr
    assert all(c.released for c in factory.created)
    assert mgr.state is CameraState.CLOSED


def test_open_camera_that_gives_no_frames_is_released():
    mgr, factory = make({0: FakeDevice(empty_first_frames=10_000)})
    with pytest.raises(CameraOpenError, match="görüntü alınamadı"):
        mgr.open(0, "FAKE")
    assert factory.created[-1].released
    assert not mgr.is_open


def test_close_is_idempotent_and_releases():
    mgr, factory = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    mgr.close()
    mgr.close()
    assert factory.created[-1].released
    assert mgr.state is CameraState.CLOSED
    with pytest.raises(CameraNotOpenError):
        mgr.read()


def test_reopen_closes_previous_capture():
    mgr, factory = make({0: FakeDevice(), 1: FakeDevice()})
    mgr.open(0, "FAKE")
    first = factory.created[-1]
    mgr.open(1, "FAKE")
    assert first.released
    assert mgr.current_info.index == 1


# ---- kopma --------------------------------------------------------------

def test_transient_failures_below_threshold_do_not_disconnect():
    mgr, factory = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    factory.unplug(0)
    for _ in range(CFG.disconnect_fail_threshold - 1):
        assert mgr.read() is None
    factory.replug(0)
    assert mgr.read() is not None
    assert mgr.state is CameraState.OPEN


def test_disconnect_after_consecutive_failures():
    mgr, factory = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    cap = factory.created[-1]
    factory.unplug(0)
    with pytest.raises(CameraDisconnectedError) as ei:
        for _ in range(CFG.disconnect_fail_threshold):
            mgr.read()
    assert "bağlantısı kesildi" in ei.value.message_tr
    assert mgr.state is CameraState.DISCONNECTED
    assert cap.released and not mgr.is_open


def test_disconnect_after_timeout_even_with_few_failures():
    clock = FakeClock()
    mgr, factory = make({0: FakeDevice()}, clock)
    mgr.open(0, "FAKE")
    factory.unplug(0)
    assert mgr.read() is None
    clock.t += CFG.disconnect_timeout_s + 0.1
    with pytest.raises(CameraDisconnectedError):
        mgr.read()


def test_exception_inside_driver_read_is_treated_as_failure():
    mgr, factory = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    cap = factory.created[-1]

    def boom():
        raise cv2.error("sürücü hatası")

    cap.read = boom
    for _ in range(CFG.disconnect_fail_threshold - 1):
        assert mgr.read() is None
    with pytest.raises(CameraDisconnectedError):
        mgr.read()


def test_can_reopen_after_disconnect():
    mgr, factory = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    factory.unplug(0)
    with pytest.raises(CameraDisconnectedError):
        for _ in range(CFG.disconnect_fail_threshold):
            mgr.read()
    factory.replug(0)
    mgr.open(0, "FAKE")
    assert mgr.state is CameraState.OPEN and mgr.read() is not None


# ---- özellikler ---------------------------------------------------------

def test_property_reading_support_classification():
    mgr, _ = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    props = mgr.read_properties()
    assert props.get("fourcc").text == "MJPG"
    assert props.get("fps").value == 30.0
    assert props.get("autofocus").support is PropertySupport.REPORTED
    # FakeDevice'ta FOCUS = 0 -> desteklenmiyor mu gerçek mi ayırt edilemez
    assert props.get("focus").support is PropertySupport.UNVERIFIED
    # listede olmayan -> -1 -> bildirilmiyor
    assert props.get("zoom").support is PropertySupport.NOT_REPORTED
    assert props.get("zoom").value is None
    assert props.get("zoom").display_value == "—"
    d = props.as_dict()
    assert d["properties"]["zoom"]["support"] == "NOT_REPORTED"
    assert d["frame_width"] == 1920


def test_set_property_supported_is_verified_by_readback():
    mgr, _ = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    r = mgr.set_property("autofocus", 0)
    assert r.applied and r.accepted_by_driver and r.after == 0.0


def test_set_property_unsupported_reports_without_raising():
    mgr, _ = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    r = mgr.set_property("zoom", 2)
    assert not r.applied and not r.accepted_by_driver
    assert "desteklenmiyor" in r.message_tr


def test_set_property_silently_ignored_by_driver_is_detected():
    dev = FakeDevice()
    dev.silently_ignored = {cv2.CAP_PROP_EXPOSURE}
    mgr, _ = make({0: dev})
    mgr.open(0, "FAKE")
    r = mgr.set_property("exposure", -3)
    assert r.accepted_by_driver and not r.applied
    assert "doğrulanamadı" in r.message_tr


def test_set_unknown_property_raises():
    mgr, _ = make({0: FakeDevice()})
    mgr.open(0, "FAKE")
    with pytest.raises(CameraPropertyError):
        mgr.set_property("lazer", 1)


def test_probe_resolutions_and_restore():
    mgr, _ = make({0: FakeDevice(supported_resolutions=((640, 480), (1280, 720), (1920, 1080)))})
    mgr.open(0, "FAKE", 1280, 720)
    found = mgr.probe_resolutions(((640, 480), (1280, 720), (1920, 1080), (3840, 2160)))
    assert found == ((640, 480), (1280, 720), (1920, 1080))
    assert mgr.read().shape[:2] == (720, 1280)  # orijinal çözünürlük geri yüklendi


def test_properties_require_open_camera():
    mgr, _ = make({0: FakeDevice()})
    with pytest.raises(CameraNotOpenError):
        mgr.read_properties()


@pytest.mark.parametrize("value,text", [(cv2.VideoWriter.fourcc(*"YUY2"), "YUY2"), (0, None), (-1, None)])
def test_decode_fourcc(value, text):
    assert decode_fourcc(value) == text
