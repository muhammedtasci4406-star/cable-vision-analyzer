"""Silindir yüzeyini düz şeride açma (v0.31): yan görünüşte kılıf baskısı kenarlara doğru sıkışır.

Yatay duran kablonun bandında eksenden y uzaklığındaki satır, yüzeyde θ = arcsin(y / R) açısındaki noktadır
(ortografik yaklaşım; kamera kablodan çapına göre uzakken geçerli). Açılmış şeritte θ eşit adımlıdır: satır
yüksekliği yay uzunluğu R·Δθ olur ve kenar bölgelerindeki harfler eski boyuna döner. Kenarda (|θ| → 90°) bilgi
yoktur; varsayılan ±70° açılır. Qt içe aktarmaz.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def unwrap_band(band: np.ndarray, theta_max_deg: float = 70.0) -> np.ndarray:
    """``band``: kablo bandı yatay ve satır ekseni çap boyunca olacak şekilde kırpılmış görüntü (gri veya BGR).

    Bandın üst ve alt kenarı kablonun silüet kenarı kabul edilir (R = yükseklik / 2)."""
    if band is None or band.ndim not in (2, 3) or band.shape[0] < 8:
        raise ValueError("Açılacak bant en az 8 satır olmalı")
    h, w = band.shape[:2]
    R = h / 2.0
    tmax = math.radians(min(max(theta_max_deg, 10.0), 85.0))
    out_h = max(8, round(2.0 * R * tmax))
    theta = np.linspace(-tmax, tmax, out_h, dtype=np.float32)
    ys = (R - 0.5 + R * np.sin(theta)).astype(np.float32)
    map_y = np.repeat(ys[:, None], w, axis=1)
    map_x = np.repeat(np.arange(w, dtype=np.float32)[None, :], out_h, axis=0)
    return cv2.remap(band, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
