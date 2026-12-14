"""v0.8 sağlam kablo bulucu: tıklayarak seçme, zemin öğrenme, çoklu yöntem oylaması, takip.
Tüm görüntüler SENTETİKTİR."""

import cv2
import numpy as np

from core.status import MeasurementStatus
from cross_section.synthetic import render_realistic_section
from image_processing.live_diameter import Roi, ShapeKind
from image_processing.robust_locator import LiveLocator
from image_processing.round_detector import RoundTracker

W, H = 1280, 720
ROI = Roi.centered(W, H, 0.9)


def scene(cable=True, width=120, color=(60, 60, 60), bgcol=(140, 140, 140), tex=25, angle=8, seed=0,
          distractor=False, offset=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.float32)
    img[:] = bgcol
    t = cv2.GaussianBlur(rng.normal(0, tex, (H // 8, W // 8)).astype(np.float32), (0, 0), 1.5)
    img += cv2.resize(t, (W, H))[..., None]
    if distractor:
        cv2.circle(img, (220, 180), 70, (30, 30, 30), -1)
    if cable:
        c = np.array([W / 2, H / 2 + offset])
        u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        n = np.array([-u[1], u[0]])
        pts = np.array([c - 1000 * u + width / 2 * n, c + 1000 * u + width / 2 * n,
                        c + 1000 * u - width / 2 * n, c - 1000 * u - width / 2 * n], np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 2.5) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_methods_agree_on_plain_side_view():
    r = LiveLocator().analyze(scene(), ROI, tracker=RoundTracker())
    assert r.kind is ShapeKind.SIDE and r.status is MeasurementStatus.OK
    assert abs(r.diameter_px.value - 121) < 2.5
    assert len(r.votes) >= 2 and r.method in r.votes


def test_voting_ignores_round_distractor():
    """v0.7 bu sahnede koyu daireyi (140 px) ölçüyordu; oylama kabloyu seçer."""
    r = LiveLocator().analyze(scene(distractor=True), ROI, tracker=RoundTracker())
    assert r.kind is ShapeKind.SIDE and abs(r.diameter_px.value - 121) < 2.5
    assert any(m == "KENAR" for m, _, _ in r.candidates) and "KENAR" not in r.votes


def test_background_learning_finds_light_cable_on_textured_background():
    kw = dict(color=(170, 170, 175), tex=35)
    loc = LiveLocator()
    loc.start_learning(3)
    assert loc.learning
    for _ in range(3):
        done = loc.feed_learning(scene(cable=False, **kw))
    assert done and loc.background is not None and not loc.learning
    r = loc.analyze(scene(**kw), ROI)
    assert "ZEMIN" in r.votes and abs(r.diameter_px.value - 121) < 3


def test_color_method_finds_cable_with_same_brightness_as_background():
    r = LiveLocator().analyze(scene(color=(40, 40, 200), bgcol=(60, 140, 60), tex=10), ROI)
    assert r.diameter_px.value is not None and abs(r.diameter_px.value - 121) < 3
    assert "RENK" in r.votes


def test_click_selects_the_clicked_object():
    img = scene(distractor=True)
    loc = LiveLocator()
    loc.set_seed((220, 180))            # koyu daireye tıklandı
    r = loc.analyze(img, Roi.centered(W, H, 0.5))
    assert r.seed == (220.0, 180.0)
    assert r.roi.x <= 220 <= r.roi.x + r.roi.w and r.roi.y <= 180 <= r.roi.y + r.roi.h
    assert r.kind is ShapeKind.ROUND and abs(r.diameter_px.value - 140) < 4
    loc.set_seed(None)
    r2 = loc.analyze(img, ROI)
    assert r2.seed is None and r2.kind is ShapeKind.SIDE


def test_click_on_core_measures_whole_cable_section():
    img, tr = render_realistic_section(outer_d=600)
    loc = LiveLocator()
    loc.set_seed((tr.cores[0].cx, tr.cores[0].cy))
    r = loc.analyze(img, Roi.centered(img.shape[1], img.shape[0], 0.9), tracker=RoundTracker())
    assert abs(r.diameter_px.value - 600) < 3


def test_tracking_reports_stability_over_frames():
    t = [0.0]
    loc = LiveLocator(clock=lambda: t[0])
    for i in range(6):
        t[0] = i * 0.1
        r = loc.analyze(scene(seed=i), ROI)
    assert r.track["n"] == 6 and r.track["stable"] == 1.0
    assert abs(r.track["median_px"] - 121) < 2.5
    # takip medyanı anlık ölçümün yerine geçmez
    assert r.diameter_px.method != "takip"


def test_nothing_found_gives_hint():
    r = LiveLocator().analyze(scene(cable=False, tex=0), ROI)
    assert r.diameter_px.value is None
    assert any("tıklayın" in w for w in r.warnings)


def test_tracking_stable_at_low_frame_rate():
    """v0.21: 2 kare/s'de (yavaş bilgisayar) de 5 ölçüm birikir ve kararlılık oluşur; 6 s'den eski ölçüm atılır."""
    t = [0.0]
    loc = LiveLocator(clock=lambda: t[0])
    for i in range(6):
        t[0] = i * 0.5
        r = loc.analyze(scene(seed=i), ROI)
    assert r.track["n"] == 5 and r.track["stable"] == 1.0
    t[0] = 20.0
    r = loc.analyze(scene(seed=9), ROI)
    assert r.track["n"] == 1 and r.track["stable"] == 0.0
