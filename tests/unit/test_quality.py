"""Görüntü kalitesi (kenar genişliği, pozlama uyarıları) ve kare ortalama testleri (sentetik)."""

import cv2
import numpy as np
import pytest

from cross_section.synthetic import render_cross_section
from image_processing.quality import assess_quality, average_frames


@pytest.fixture(scope="module")
def sharp():
    return render_cross_section(4, seed=1)[0]


def test_sharp_image_is_good(sharp):
    q = assess_quality(sharp)
    assert q.level == "İYİ" and q.warnings == ()
    assert q.edge_sigma_px < 2.0                     # sentetikte yalnızca 0,8 px işleme bulanıklığı


@pytest.mark.parametrize("sigma", [3.0, 5.0, 8.0])
def test_edge_sigma_tracks_gaussian_blur(sharp, sigma):
    q = assess_quality(cv2.GaussianBlur(sharp, (0, 0), sigma))
    # σ_toplam = √(σ² + σ_iç²); iç bulanıklık ~1,4 px
    assert q.edge_sigma_px == pytest.approx(np.hypot(sigma, 1.4), rel=0.2)


def test_blur_levels(sharp):
    assert assess_quality(cv2.GaussianBlur(sharp, (0, 0), 3)).level == "UYARI"
    bad = assess_quality(cv2.GaussianBlur(sharp, (0, 0), 6))
    assert bad.level == "KÖTÜ" and any("bulanık" in w for w in bad.warnings)


def test_resolution_independent_in_full_res_pixels():
    from camera.fake_capture import synthetic_frame

    big = cv2.GaussianBlur(synthetic_frame(1920, 1080, 0, "side"), (0, 0), 4)
    assert assess_quality(big).edge_sigma_px == pytest.approx(4.3, rel=0.2)   # küçültmeye rağmen tam çözünürlük


def test_exposure_warnings(sharp):
    dark = assess_quality((sharp * 0.12).astype(np.uint8))
    assert dark.level == "KÖTÜ" and any("karanlık" in w for w in dark.warnings)
    white = np.clip(sharp.astype(np.int16) + 120, 0, 255).astype(np.uint8)
    assert any("doygun" in w for w in assess_quality(white).warnings)
    flat = assess_quality(np.full((100, 100, 3), 128, np.uint8))
    assert flat.edge_sigma_px is None and flat.sharpness is None and flat.level == "KÖTÜ"


def test_average_reduces_noise_and_rejects_motion(sharp):
    rng = np.random.default_rng(0)
    clean = sharp.astype(np.float64)
    frames = [np.clip(clean + rng.normal(0, 8, clean.shape), 0, 255).astype(np.uint8) for _ in range(8)]
    a = average_frames(frames)
    assert a.n_used == 8 and np.std(a.image - clean) < 0.45 * np.std(frames[0] - clean)
    moved = [np.roll(f, 30, axis=1) for f in frames[:3]] + frames[3:]
    b = average_frames(moved)
    assert b.n_used == 5 and "3 kare" in b.notes[0]
    assert average_frames(frames[:1]).n_used == 1
    with pytest.raises(ValueError):
        average_frames([])
