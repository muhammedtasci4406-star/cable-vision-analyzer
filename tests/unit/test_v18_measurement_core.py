"""CVA 1.0 ölçüm çekirdeği: ESF alt piksel kenar, çember uydurma, eğrilik düzeltmesi.

Tüm görüntüler SENTETİKTİR (gerçek değer bilinir); gerçek kamera doğruluğu değildir.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from measurement.circle_fit import (CircleFitError, fit_circle, fit_circle_geometric, fit_circle_kasa,
                                    fit_circle_ransac, fit_circle_taubin)
from measurement.edge_subpixel import (curvature_corrected_radius, estimate_noise_sigma, fit_esf,
                                       fit_esf_batch, isolate_edge_windows, norm_cdf, refine_circle,
                                       refine_radial_edges)
from tools.benchmark_measurement_core import render_disk


def _arc(cx, cy, r, a0, a1, n, noise, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(a0, a1, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]) + rng.normal(0, noise, (n, 2))


# ---------------------------------------------------------------- çember uydurma


def test_all_fits_exact_on_clean_points():
    pts = _arc(10.3, -4.7, 25.0, 0, 2 * math.pi, 60, 0.0)
    for f in (fit_circle_kasa, fit_circle_taubin, fit_circle_geometric, fit_circle):
        c = f(pts)
        assert c.cx == pytest.approx(10.3, abs=1e-6)
        assert c.cy == pytest.approx(-4.7, abs=1e-6)
        assert c.r == pytest.approx(25.0, abs=1e-6)


def test_geometric_beats_kasa_on_short_noisy_arc():
    errs_k, errs_g = [], []
    for sd in range(20):
        pts = _arc(0, 0, 40.0, 0, 2 * math.pi / 3, 40, 0.3, seed=sd)
        errs_k.append(abs(fit_circle_kasa(pts).r - 40.0))
        errs_g.append(abs(fit_circle(pts).r - 40.0))
    assert np.mean(errs_g) < np.mean(errs_k)


def test_geometric_fit_reports_uncertainty():
    pts = _arc(0, 0, 30.0, 0, 2 * math.pi, 90, 0.2, seed=3)
    c = fit_circle_geometric(pts)
    assert c.u_r is not None and 0.0 < c.u_r < 0.1
    assert c.u_diameter == pytest.approx(2 * c.u_r)


def test_ransac_ignores_outliers():
    pts = _arc(5, 5, 20.0, 0, 2 * math.pi, 80, 0.05, seed=1)
    rng = np.random.default_rng(2)
    bad = rng.uniform(-30, 40, (25, 2))
    c = fit_circle_ransac(np.vstack([pts, bad]), threshold_px=0.5)
    assert c.r == pytest.approx(20.0, abs=0.05)
    assert c.cx == pytest.approx(5.0, abs=0.05)


def test_fit_rejects_degenerate_input():
    with pytest.raises(CircleFitError):
        fit_circle(np.array([[0.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(CircleFitError):
        fit_circle(np.column_stack([np.arange(10.0), np.arange(10.0)]))     # doğrusal


# ---------------------------------------------------------------- ESF


def test_esf_recovers_edge_position_and_blur():
    s = np.arange(-8, 8.01, 0.25)
    v = 40 + 150 * norm_cdf((s - 0.37) / 2.2)
    f = fit_esf(s, v, 0.0, 1.0)
    assert f.ok and f.s0 == pytest.approx(0.37, abs=1e-4) and f.sigma == pytest.approx(2.2, abs=1e-3)


def test_esf_rejects_flat_profile():
    s = np.arange(-6, 6.01, 0.25)
    assert not fit_esf(s, np.full_like(s, 100.0), 0.0).ok


def test_batch_matches_single_fit():
    rng = np.random.default_rng(0)
    s = np.arange(-8, 8.01, 0.25)
    S = np.tile(s, (5, 1))
    edges = np.array([-1.0, -0.3, 0.0, 0.6, 1.4])
    V = 50 + 120 * norm_cdf((S - edges[:, None]) / 1.8) + rng.normal(0, 1.0, S.shape)
    out = fit_esf_batch(S, V, np.ones_like(S, dtype=bool), np.zeros(5), 1.5)
    assert out["ok"].all()
    for k in range(5):
        single = fit_esf(s, V[k], 0.0, 1.5)
        assert out["s0"][k] == pytest.approx(single.s0, abs=1e-3)
        assert out["s0"][k] == pytest.approx(edges[k], abs=0.05)


def test_isolate_cuts_at_neighbouring_edge_only():
    s = np.arange(-12, 12.01, 0.25)
    single = 200 - 150 * norm_cdf(s / 1.5)
    double = single + 60 * norm_cdf((s + 7.0) / 1.5)         # 7 px içeride ikinci (ters) basamak
    centre = np.full(2, len(s) // 2)
    lo, hi = isolate_edge_windows(np.vstack([single, double]), centre, smooth=6)
    assert lo[0] == 0 and hi[0] == len(s)                       # tek kenar: pencere kesilmez
    assert s[lo[1]] == pytest.approx(-3.5, abs=1.0)             # iki kenar arası vadide kesilir


def test_curvature_correction_sign_and_limits():
    assert curvature_corrected_radius(20.0, 2.0) == pytest.approx(20.1)
    assert curvature_corrected_radius(4.0, 3.0) == 4.0           # σ ≥ r/2: düzeltme yapılmaz
    assert curvature_corrected_radius(0.0, 1.0) == 0.0


def test_noise_estimate_is_reasonable():
    rng = np.random.default_rng(0)
    img = np.full((200, 200), 120.0, np.float32) + rng.normal(0, 4.0, (200, 200)).astype(np.float32)
    assert estimate_noise_sigma(img) == pytest.approx(4.0, rel=0.15)


# ---------------------------------------------------------------- daire iyileştirme (görüntü)


@pytest.mark.parametrize("r,sigma", [(40, 1.0), (40, 4.0), (15, 3.0)])
def test_refine_circle_removes_blur_bias(r, sigma):
    import cv2

    img, truth_d = render_disk(r, sigma, seed=0)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    # kaba başlangıç: 1 px kaydırılmış merkez, %3 hatalı yarıçap
    ref = refine_circle(gray, w / 2 + 1.0, h / 2 - 1.0, 0.97 * truth_d / 2)
    assert ref is not None
    assert ref.diameter == pytest.approx(truth_d, abs=0.1)
    assert ref.sigma == pytest.approx(sigma, rel=0.25)
    assert ref.u_diameter is not None and ref.u_diameter < 0.1


def test_refine_circle_returns_none_without_edge():
    gray = np.full((100, 100), 128.0, np.float32)
    assert refine_circle(gray, 50, 50, 20) is None


def test_radial_edges_skip_rays_outside_image():
    gray = np.full((60, 60), 200.0, np.float32)
    yy, xx = np.mgrid[:60, :60]
    gray[(xx - 30) ** 2 + (yy - 30) ** 2 <= 20 ** 2] = 50.0
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    r, s, u, ok = refine_radial_edges(gray, 30, 30, np.full(16, 20.0), ang, half_window=5)
    assert ok.sum() >= 12
    assert np.nanmedian(r) == pytest.approx(20.0, abs=0.6)       # keskin (σ≈0) kenar, bilineer örnekleme


# ---------------------------------------------------------------- önce/sonra karşılaştırma


def test_benchmark_new_core_not_worse_than_v017():
    from tools.benchmark_measurement_core import run

    rows = run(seeds=2)
    assert rows
    for row in rows:
        if row.old_err is None or row.new_err is None:
            continue
        # yeni çekirdeğin hatası eskiden belirgin biçimde büyük olmamalı (0.05 px + tekrarlar arası saçılım)
        tol = 0.05 + 0.5 * max(row.old_std or 0.0, row.new_std or 0.0)
        assert abs(row.new_err) <= abs(row.old_err) + tol, row
