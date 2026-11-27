"""Kenar tabanlı yuvarlak nesne dedektörü ve 2 sn'lik yeniden tarama."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.status import MeasurementStatus
from image_processing.live_diameter import Roi, analyze_frame
from image_processing.round_detector import Candidate, RoundTracker, detect_round_objects
from tools.make_synthetic import end_view, metal_ring_on_paper, side_view

DATA = Path(__file__).resolve().parents[1] / "data"


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


@pytest.mark.parametrize("outer,inner,seed", [(150, 120, 0), (200, 170, 1), (110, 86, 2)])
def test_metal_ring_on_gray_paper_detected(outer, inner, seed):
    """Kullanıcının durumu: gri kâğıt, parlak/gölgeli metal yüzük."""
    img = metal_ring_on_paper(outer_diameter_px=outer, inner_diameter_px=inner, seed=seed, supersample=2)
    objs = detect_round_objects(_gray(img))
    assert objs, "yüzük bulunamadı"
    o = objs[0]
    assert abs(o.center[0] - 320) < 3 and abs(o.center[1] - 200) < 3
    assert abs(o.outer_d.value - outer) < 2.0
    if o.inner_d.value is not None:
        assert abs(o.inner_d.value - inner) < 2.5


def test_ring_inner_diameter_measured_without_shadow():
    img = metal_ring_on_paper(outer_diameter_px=180, inner_diameter_px=140, shadow=False, supersample=2)
    o = detect_round_objects(_gray(img))[0]
    assert o.is_ring
    assert abs(o.outer_d.value - 180) < 2.0
    assert abs(o.inner_d.value - 140) < 2.0


def test_shadow_is_not_reported_as_second_object():
    img = metal_ring_on_paper(outer_diameter_px=150, inner_diameter_px=120, shadow=True, supersample=2)
    objs = detect_round_objects(_gray(img))
    near = [o for o in objs if np.hypot(o.center[0] - 320, o.center[1] - 200) < 1.2 * 75]
    assert len(near) == 1


def test_tilted_ring_reports_major_axis_and_tilt():
    img = metal_ring_on_paper(outer_diameter_px=160, inner_diameter_px=130, tilt_ratio=0.97, supersample=2)
    o = detect_round_objects(_gray(img))[0]
    assert abs(o.outer_d.value - 160) < 3.0
    assert o.tilt_deg < 25


def test_solid_disc_measured():
    o = detect_round_objects(_gray(end_view(diameter_px=120)))[0]
    assert abs(o.outer_d.value - 120) < 1.0
    assert o.status == MeasurementStatus.OK


def test_real_user_ring_image_regression():
    """Kullanıcının ekran görüntüsünden kırpılan yüzük (önceki sürüm hiç bulamıyordu)."""
    img = cv2.imread(str(DATA / "yuzuk_kucuk.png"))
    assert img is not None
    objs = detect_round_objects(_gray(img))
    assert objs
    assert 75 < objs[0].outer_d.value < 100      # elle ölçülen ≈ 87 px


def test_empty_paper_has_no_objects():
    rng = np.random.default_rng(0)
    paper = np.clip(160 + rng.normal(0, 3, (400, 640)), 0, 255).astype(np.uint8)
    assert detect_round_objects(paper) == []


def test_side_view_cable_still_measured_as_side():
    img = side_view(diameter_px=120)
    res = analyze_frame(img, Roi.centered(img.shape[1], img.shape[0], 0.9))
    assert res.kind.name == "SIDE"
    assert abs(res.diameter_px.value - 120) < 1.0


def test_analyze_frame_reports_ring_inner_and_outer():
    img = metal_ring_on_paper(outer_diameter_px=180, inner_diameter_px=140, shadow=False, supersample=2)
    res = analyze_frame(img, Roi.centered(640, 400, 0.9))
    assert res.kind.name == "ROUND"
    assert abs(res.diameter_px.value - 180) < 2.0
    assert abs(res.inner_diameter_px.value - 140) < 2.0
    assert res.objects and "bbox_xywh" in res.as_dict()["objects"][0]


# ---- takip ve 2 sn'lik tarama -------------------------------------------------

class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_tracker_full_scan_every_interval():
    clock = FakeClock()
    tr = RoundTracker(rescan_interval_s=2.0, clock=clock)
    g = _gray(end_view(diameter_px=120))
    tr.update(g)
    assert tr.last_was_full_scan and len(tr.objects) == 1
    first_id = tr.objects[0].object_id
    clock.t += 0.5
    tr.update(g)
    assert not tr.last_was_full_scan and tr.objects[0].object_id == first_id
    assert tr.seconds_to_next_scan() == pytest.approx(1.5)
    clock.t += 1.6
    tr.update(g)
    assert tr.last_was_full_scan and tr.objects[0].object_id == first_id   # kimlik korunur


def test_tracker_finds_new_object_on_next_scan_and_rescans_when_lost():
    clock = FakeClock()
    tr = RoundTracker(rescan_interval_s=2.0, clock=clock)
    empty = np.full((480, 640), 200, np.uint8)
    disc = _gray(end_view(diameter_px=120))
    assert tr.update(empty) == []
    clock.t += 0.5
    assert tr.update(disc) == []          # tarama zamanı gelmedi
    clock.t += 1.6
    assert len(tr.update(disc)) == 1      # yeni nesne 2 sn içinde bulundu
    clock.t += 0.1
    assert tr.update(empty) == []         # nesne kayboldu
    clock.t += 0.1
    tr.update(disc)
    assert tr.last_was_full_scan          # kayıptan sonra beklemeden tam tarama


def test_tracker_uses_extra_candidate_source():
    calls = []

    def ai(gray):
        calls.append(gray.shape)
        return [Candidate(320, 240, 60, "AI", 0.9)]

    tr = RoundTracker(rescan_interval_s=2.0, clock=FakeClock(), extra_candidate_source=ai)
    objs = tr.update(_gray(end_view(diameter_px=120)))
    assert calls and objs
    assert "AI" in objs[0].sources or len(objs) == 1


@pytest.mark.parametrize("frame_index", [0, 27, 81, 150])
def test_text_letters_do_not_hijack_side_view(frame_index):
    """Hata kaydı: sahte karedeki "SAHTE KAMERA" yazısının O harfi yuvarlak nesne sanılıyordu."""
    from camera.fake_capture import synthetic_frame

    fr = synthetic_frame(1280, 720, frame_index)
    res = analyze_frame(fr, Roi.centered(1280, 720, 0.9), tracker=RoundTracker(2.0))
    assert res.kind.name == "SIDE" and res.status is MeasurementStatus.OK


def test_small_shadowed_ring_is_low_confidence():
    """< 100 px ve kenarı kesintili halka: ölçüm birkaç px kayabilir, OK verilmez."""
    img = metal_ring_on_paper(width=640, height=480, outer_diameter_px=60, inner_diameter_px=48, seed=0,
                              center=(300, 230))
    o = detect_round_objects(_gray(img))[0]
    assert o.status is MeasurementStatus.LOW_CONFIDENCE
    assert any("küçük" in w for w in o.warnings)


def test_tracker_without_objects_waits_for_interval():
    """Nesne yokken her karede tam tarama yapılmaz (yan görünüşte CPU israfı olurdu)."""
    clock = FakeClock()
    tr = RoundTracker(rescan_interval_s=2.0, clock=clock)
    empty = np.full((480, 640), 200, np.uint8)
    tr.update(empty)
    assert tr.last_was_full_scan
    for _ in range(5):
        clock.t += 0.3
        tr.update(empty)
        assert not tr.last_was_full_scan
    clock.t += 0.6
    tr.update(empty)
    assert tr.last_was_full_scan
