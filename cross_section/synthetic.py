"""Gerçek değeri bilinen sentetik kablo uç kesitleri (test ve geliştirme için).

Dış kılıf, içte damarlar (renkli yalıtım + çok telli bakır/alüminyum iletken), damarlar arası
dolgu. Renkler TS HD 308 damar renk kodundan seçilir (kahverengi, siyah, gri, mavi,
yeşil-sarı). GERÇEK görüntü değildir; algoritmanın geometrisini doğrulamak için kullanılır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# BGR
CORE_COLORS = {
    "kahverengi": (30, 60, 110), "siyah": (35, 35, 35), "gri": (140, 140, 140), "mavi": (170, 90, 30),
    "yeşil-sarı": (40, 190, 170), "kırmızı": (40, 40, 180), "beyaz": (225, 225, 225),
}
COLOR_SETS = {
    1: ["siyah"], 2: ["kahverengi", "mavi"], 3: ["kahverengi", "siyah", "gri"],
    4: ["kahverengi", "siyah", "gri", "mavi"], 5: ["kahverengi", "siyah", "gri", "mavi", "yeşil-sarı"],
}


@dataclass(frozen=True)
class CoreTruth:
    cx: float
    cy: float
    core_d: float
    conductor_d: float
    color: str


@dataclass(frozen=True)
class SectionTruth:
    cx: float
    cy: float
    outer_d: float
    cores: tuple[CoreTruth, ...]
    conductor: str


def render_cross_section(n_cores: int = 4, outer_d: float = 360.0, width: int = 640, height: int = 480,
                         conductor_ratio: float = 0.62, sheath_thickness: float = 0.08, n_reduced: int = 0,
                         reduced_ratio: float = 0.75, conductor: str = "bakir", seed: int = 0,
                         sheath_color=(45, 45, 45), background=(200, 200, 200), noise: float = 3.0,
                         strands: bool = True, center_offset=(0.0, 0.0)) -> tuple[np.ndarray, SectionTruth]:
    """``n_reduced`` son damarın küçültülmüş (ör. 3x16+10'daki nötr) olduğu yapı."""
    rng = np.random.default_rng(seed)
    ss = 2
    W, H = width * ss, height * ss
    img = np.zeros((H, W, 3), np.float32)
    img[:] = background
    cx, cy = width / 2 + center_offset[0], height / 2 + center_offset[1]
    R = outer_d / 2
    Rin = R * (1 - 2 * sheath_thickness)          # iç boşluk (yatak) yarıçapı
    # damar yarıçapı: n eşit damar iç çembere sığar
    if n_cores == 1:
        rc_full, ring = Rin * 0.92, 0.0
    else:
        s = math.sin(math.pi / n_cores)
        rc_full = Rin * s / (1 + s) * 0.98
        ring = Rin - rc_full / 0.98
    cv2.circle(img, (int(cx * ss), int(cy * ss)), int(R * ss), sheath_color, -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx * ss), int(cy * ss)), int(Rin * ss), (90, 95, 95), -1, cv2.LINE_AA)   # dolgu
    names = COLOR_SETS.get(n_cores, list(CORE_COLORS)[:n_cores])
    cores = []
    phase = rng.uniform(0, 2 * math.pi)
    for k in range(n_cores):
        reduced = k >= n_cores - n_reduced
        rc = rc_full * (reduced_ratio if reduced else 1.0)
        rpos = ring + (rc_full - rc) if n_cores > 1 else 0.0
        g = phase + 2 * math.pi * k / n_cores
        px, py = cx + rpos * math.cos(g), cy + rpos * math.sin(g)
        col = CORE_COLORS[names[k % len(names)]]
        cv2.circle(img, (int(px * ss), int(py * ss)), int(rc * ss), col, -1, cv2.LINE_AA)
        rcond = rc * conductor_ratio
        metal = (60, 120, 200) if conductor == "bakir" else (190, 190, 185)
        cv2.circle(img, (int(px * ss), int(py * ss)), int(rcond * ss), metal, -1, cv2.LINE_AA)
        if strands and rcond > 6:
            sr = rcond / 3.6
            for ringk, cnt in ((0, 1), (1, 6), (2, 12)):
                for j in range(cnt):
                    a = 2 * math.pi * j / cnt + 0.3 * ringk
                    qx, qy = px + ringk * 1.9 * sr * math.cos(a) * 0.86, py + ringk * 1.9 * sr * math.sin(a) * 0.86
                    if math.hypot(qx - px, qy - py) + sr * 0.9 <= rcond:
                        c = tuple(min(255, v + 35) for v in metal)
                        cv2.circle(img, (int(qx * ss), int(qy * ss)), int(sr * 0.85 * ss), c, -1, cv2.LINE_AA)
        cores.append(CoreTruth(px, py, 2 * rc, 2 * rcond, names[k % len(names)]))
    out = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    out = cv2.GaussianBlur(out, (0, 0), 0.8)
    out += rng.normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out, SectionTruth(cx, cy, outer_d, tuple(cores), conductor)
