"""Bilinen geometrili sentetik kablo görüntüleri.

Algoritma testlerinin temeli: gerçek değer (çap, açı, merkez) bilindiği için
hata doğrudan ölçülür. Kenarlar alt-piksel doğrulukla çizilir (4× üst
örnekleme + alan ortalamalı küçültme), isteğe bağlı Gauss bulanıklığı ve
gürültü eklenir.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

SUPERSAMPLE = 4


def _finish(hi: np.ndarray, w: int, h: int, blur_sigma: float, noise_std: float,
            seed: int, color: bool) -> np.ndarray:
    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    if noise_std > 0:
        img += np.random.default_rng(seed).normal(0, noise_std, img.shape).astype(np.float32)
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if color else img


def side_view(
    width: int = 640,
    height: int = 480,
    diameter_px: float = 80.0,
    angle_deg: float = 0.0,
    center: tuple[float, float] | None = None,
    background: int = 230,
    cable: int = 40,
    blur_sigma: float = 1.0,
    noise_std: float = 0.0,
    seed: int = 0,
    color: bool = True,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Yan görünüş: sonsuz uzun silindirin silüeti (açı: yatay eksene göre)."""
    s = supersample
    cx, cy = center if center is not None else (width / 2, height / 2)
    yy, xx = np.mgrid[0 : height * s, 0 : width * s].astype(np.float32)
    # OpenCV kuralı: piksel merkezi tam sayı koordinatta
    xx = (xx + 0.5) / s - 0.5
    yy = (yy + 0.5) / s - 0.5
    a = math.radians(angle_deg)
    # eksene dik uzaklık
    dist = np.abs(-(xx - cx) * math.sin(a) + (yy - cy) * math.cos(a))
    hi = np.where(dist <= diameter_px / 2, cable, background).astype(np.float32)
    return _finish(hi, width, height, blur_sigma, noise_std, seed, color)


def end_view(
    width: int = 640,
    height: int = 480,
    diameter_px: float = 120.0,
    inner_diameter_px: float | None = None,
    center: tuple[float, float] | None = None,
    background: int = 30,
    cable: int = 200,
    inner: int = 60,
    blur_sigma: float = 1.0,
    noise_std: float = 0.0,
    seed: int = 0,
    color: bool = True,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Uç kesit: dairesel kesit (isteğe bağlı iç boşluk)."""
    s = supersample
    cx, cy = center if center is not None else (width / 2, height / 2)
    yy, xx = np.mgrid[0 : height * s, 0 : width * s].astype(np.float32)
    r = np.hypot((xx + 0.5) / s - 0.5 - cx, (yy + 0.5) / s - 0.5 - cy)
    hi = np.where(r <= diameter_px / 2, cable, background).astype(np.float32)
    if inner_diameter_px:
        hi[r <= inner_diameter_px / 2] = inner
    return _finish(hi, width, height, blur_sigma, noise_std, seed, color)
