"""Gerçek değeri bilinen sentetik sargılı kablo yan görünüşleri (test ve geliştirme için).

Silindir yüzeyi "açılmış" koordinatlarda (x: eksen boyunca, s: çevre boyunca yay uzunluğu)
tanımlanır, sonra görüntüye ``y = y0 + R·sin(s/R)`` ile izdüşürülür. Böylece telin eksenle
yaptığı açı α ve helis adımı P = π·D / tan α tam olarak bilinir.

Türler: ``spiral`` (tek yön), ``axial`` (eksene paralel), ``ring`` (eksene dik halkalar),
``cross`` (iki kat, üst kat alttakini örter), ``braid`` (iki yön, altlı üstlü örgü).

Bu görüntüler GERÇEK kamera görüntüsü değildir; algoritmanın geometrisini doğrulamak için
kullanılır, gerçek başarımı göstermez.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class WindingTruth:
    kind: str
    alpha_deg: float              # eksene göre tel açısı (0 = eksene paralel, 90 = halka)
    n_wires: int                  # bir yön ailesindeki tel sayısı (çevre boyunca)
    diameter_px: float
    lay_length_px: float | None   # P = π·D/tan α (tel merkezleri yerine dış çapla)
    perp_period_px: float         # tellere dik periyot (açılmış yüzeyde)
    wire_fraction: float          # periyodun tel kaplayan oranı (kalan = aralık)
    axis_angle_deg: float


def _wire_profile(t: np.ndarray) -> np.ndarray:
    """0..1 tel içi konum → yuvarlak tel parlaklığı (kenarda koyu, ortada parlak)."""
    return np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1))


def render_wound_cable(kind: str = "spiral", alpha_deg: float = 30.0, n_wires: int = 24,
                       diameter_px: float = 240.0, wire_fraction: float = 0.8, width: int = 640,
                       height: int = 400, axis_angle_deg: float = 0.0, seed: int = 0,
                       noise: float = 3.0, blur: float = 0.8, background: float = 40.0,
                       light_gradient: float = 0.15) -> tuple[np.ndarray, WindingTruth]:
    rng = np.random.default_rng(seed)
    R = diameter_px / 2
    circ = math.pi * diameter_px
    # tellere dik periyot (açılmış yüzeyde): çevre / n, tel açısına göre izdüşüm
    a = math.radians(alpha_deg)
    if kind == "ring":
        a = math.radians(90.0)
    if kind == "axial":
        a = 0.0
    d_perp = circ / n_wires * math.cos(a) if kind not in ("ring",) else circ / n_wires
    if kind == "ring":
        d_perp = diameter_px * math.pi / n_wires   # halka aralığı (eksen boyunca)

    s_lo = 2
    H, W = height * s_lo, width * s_lo
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) / s_lo
    cx, cy = width / 2, height / 2
    th = math.radians(axis_angle_deg)
    # görüntü → kablo koordinatı (x boyunca eksen, y dik)
    xr = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
    yr = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
    inside = np.abs(yr) < R
    phi = np.arcsin(np.clip(yr / R, -1, 1))
    s = R * phi                                    # çevre boyunca yay

    def family(sign: float):
        aa = sign * a
        q = -xr * math.sin(aa) + s * math.cos(aa)  # tellere dik koordinat
        u = q / d_perp
        idx = np.floor(u)
        frac = u - idx
        on = frac < wire_fraction
        prof = np.where(on, _wire_profile(np.clip(frac / wire_fraction, 0, 1)), 0.0)
        return on, prof, idx

    if kind in ("spiral", "axial", "ring"):
        on, prof, _ = family(1.0)
        val = np.where(on, 0.35 + 0.65 * prof, 0.12)
    elif kind == "cross":
        on1, p1, _ = family(1.0)          # alt kat
        on2, p2, _ = family(-1.0)         # üst kat
        val = np.where(on2, 0.35 + 0.65 * p2, np.where(on1, 0.25 + 0.4 * p1, 0.1))
    elif kind == "braid":
        # Altlı-üstlü örgü: her tel kesişimlerde sırayla üste çıkar ve alta dalar. Telin
        # "yüksekliği" diğer ailenin tel sayısı boyunca 2 periyotta bir döner; alta dalan kısım
        # gölgede kalır (ön ışık). Bu, kesişim hücrelerinde satranç tahtası deseni üretir.
        on1, p1, i1 = family(1.0)
        on2, p2, i2 = family(-1.0)
        aa = a
        u1 = (-xr * math.sin(aa) + s * math.cos(aa)) / d_perp
        u2 = (xr * math.sin(aa) + s * math.cos(aa)) / d_perp
        h1 = 0.5 + 0.5 * np.cos(math.pi * (u2 - wire_fraction / 2 + i1))
        h2 = 0.5 + 0.5 * np.cos(math.pi * (u1 - wire_fraction / 2 + i2 + 1))
        v1 = 0.2 + 0.8 * p1 * (0.35 + 0.65 * h1)
        v2 = 0.2 + 0.8 * p2 * (0.35 + 0.65 * h2)
        val = np.full(xr.shape, 0.1, np.float32)
        val = np.where(on1 & ~on2, v1, val)
        val = np.where(on2 & ~on1, v2, val)
        both = on1 & on2
        val = np.where(both & (h1 >= h2), v1, val)
        val = np.where(both & (h1 < h2), v2, val)
    else:
        raise ValueError(f"bilinmeyen sargı türü: {kind}")

    shade = np.clip(np.cos(phi), 0, 1) ** 0.6                     # silindir gölgelemesi (ön ışık)
    img = np.full((H, W), background, np.float32)
    lit = 40 + 200 * val * shade
    img = np.where(inside, lit, img)
    img *= 1 + light_gradient * (xx / width - 0.5)
    out = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    out += rng.normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    lay = None if a == 0 else (math.pi * diameter_px / math.tan(a) if a < math.radians(89.9) else None)
    truth = WindingTruth(kind, math.degrees(a), n_wires, diameter_px, lay, d_perp, wire_fraction, axis_angle_deg)
    return out, truth
