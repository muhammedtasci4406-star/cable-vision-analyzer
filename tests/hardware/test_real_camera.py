"""Gerçek kamera testleri — yalnızca kullanıcının bilgisayarında çalışır.

    pytest tests/hardware --run-hardware -s
    pytest tests/hardware --run-hardware -s --camera-index 1 --camera-backend MSMF

Bu testler kameraya bağlı sonuçları *ölçer ve yazdırır*; FPS veya
çözünürlük için sabit bir başarı eşiği koymaz (kamera modeli bilinmiyor).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from camera.camera_manager import CameraManager, CameraState
from config import DEFAULT_CONFIG
from core.errors import CameraDisconnectedError
from core.image_io import load_image, save_png

pytestmark = pytest.mark.hardware


@pytest.fixture
def cam(request):
    backend = request.config.getoption("--camera-backend") or DEFAULT_CONFIG.camera.backends[0]
    index = request.config.getoption("--camera-index")
    mgr = CameraManager(DEFAULT_CONFIG.camera)
    info = mgr.open(index, backend)
    print(f"\nAçılan kamera: {info.camera_id}, kare {info.frame_width}×{info.frame_height}")
    yield mgr
    mgr.close()


def test_scan_finds_at_least_one_camera():
    cams = CameraManager(DEFAULT_CONFIG.camera).scan()
    for c in cams:
        print(c)
    assert cams, "Hiç kamera bulunamadı"


def test_read_frames_and_measure_fps(cam):
    n, t0 = 0, time.monotonic()
    while n < 90 and time.monotonic() - t0 < 15:
        if cam.read() is not None:
            n += 1
    dt = time.monotonic() - t0
    print(f"{n} kare / {dt:.2f} s = {n / dt:.1f} FPS")
    assert n >= 30


def test_properties_report(cam):
    props = cam.read_properties(cam.probe_resolutions())
    for r in props.readings:
        print(f"{r.label_tr:35s} {r.display_value:>10s}  {r.support.value}")
    print("Desteklenen çözünürlükler:", props.supported_resolutions)
    print("Uyarılar:", props.warnings)
    assert props.frame_width and props.frame_height


def test_capture_and_png_roundtrip(cam, tmp_path):
    frame = None
    for _ in range(30):
        frame = cam.read()
        if frame is not None:
            break
    assert frame is not None
    p = save_png(tmp_path / "gerçek_kamera_ş.png", frame, metadata=cam.read_properties().as_dict())
    assert np.array_equal(load_image(p, unchanged=True), frame)


@pytest.mark.skipif("not config.getoption('--manual')", reason='Manuel test: --manual ekleyin')
def test_manual_unplug(cam):
    """MANUEL: test başladıktan sonra 10 s içinde kamerayı USB'den çıkarın."""
    print("\n>>> Kamerayı şimdi USB'den çıkarın (10 s) <<<")
    t0 = time.monotonic()
    with pytest.raises(CameraDisconnectedError):
        while time.monotonic() - t0 < 15:
            cam.read()
    print(f"Kopma {time.monotonic() - t0:.1f} s sonra algılandı")
    assert cam.state is CameraState.DISCONNECTED
