"""Yan görünüşte yüzey kusuru içeren SENTETİK kablo görüntüleri (kusur adayı bulucunun testleri için).

Gerçek görüntü değildir: silindir gölgelendirmesi, isteğe bağlı sargı (spiral) deseni, gürültü ve bilinen
konumlarda çizik / ezik / kabarcık. Kusurların gerçek görünüşü malzemeye ve ışığa çok bağlıdır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DefectTruth:
    kind: str                 # CIZIK / EZIK / KABARCIK
    x: float                  # kare koordinatı (merkez)
    y: float
    length_px: float
    width_px: float


def render_side_cable(size=(900, 360), d_px: float = 180.0, angle_deg: float = 0.0, winding_period: float = 0.0,
                      winding_contrast: float = 25.0, defects=(), noise: float = 2.5, blur_sigma: float = 1.2,
                      base=(60, 60, 175), background=(210, 210, 210), seed: int = 0
                      ) -> tuple[np.ndarray, tuple[DefectTruth, ...], tuple[tuple[float, float], float, float]]:
    """``defects``: (tür, eksen boyunca konum 0–1, eksene dik konum −0.5..0.5 (çapa göre), uzunluk px, genişlik px).
    Dönüş: (BGR, kusur gerçekleri, (merkez, eksen açısı °, çap px))."""
    rng = np.random.default_rng(seed)
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    a = math.radians(angle_deg)
    u = (xx - cx) * math.cos(a) + (yy - cy) * math.sin(a)          # eksen boyunca
    v = -(xx - cx) * math.sin(a) + (yy - cy) * math.cos(a)         # eksene dik
    R = d_px / 2
    inside = np.abs(v) < R
    shade = np.sqrt(np.clip(1 - (v / R) ** 2, 0, 1))                # silindir (Lambert)
    img = np.empty((h, w, 3), np.float32)
    img[:] = background
    lum = 0.35 + 0.65 * shade
    if winding_period > 0:
        lum = lum + winding_contrast / 255.0 * np.sin(2 * math.pi * (u + 0.5 * v) / winding_period)
    for c in range(3):
        img[..., c] = np.where(inside, base[c] * lum, img[..., c])
    truths = []
    L = w * 0.9
    for kind, pos, off, length, width in defects:
        du, dv = (pos - 0.5) * L, off * d_px
        px, py = cx + du * math.cos(a) - dv * math.sin(a), cy + du * math.sin(a) + dv * math.cos(a)
        m = ((u - du) / (length / 2)) ** 2 + ((v - dv) / (width / 2)) ** 2
        blob = np.exp(-2.5 * m) * inside
        if kind == "CIZIK":
            img *= (1 - 0.55 * blob)[..., None]
        elif kind == "EZIK":
            img *= (1 - 0.35 * blob)[..., None]
        elif kind == "KABARCIK":
            img += (70 * blob)[..., None]
        truths.append(DefectTruth(kind, float(px), float(py), float(length), float(width)))
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8), tuple(truths), ((cx, cy), angle_deg, d_px)
