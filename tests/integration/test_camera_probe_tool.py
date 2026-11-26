import json

from camera.fake_capture import FakeCameraFactory, FakeDevice
from tools.camera_probe import probe


def test_probe_report_with_fake_camera():
    report = probe(("FAKE",), 3, 10, factory=FakeCameraFactory({0: FakeDevice()}))
    json.dumps(report)  # JSON'a yazılabilir olmalı
    cam = report["cameras"][0]
    assert cam["camera_id"] == "FAKE:0"
    assert cam["properties"]["supported_resolutions"] == [[640, 480], [1280, 720], [1920, 1080]]
    assert cam["fps_test"]["frames_ok"] == 10
