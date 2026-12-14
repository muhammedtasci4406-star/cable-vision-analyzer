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


# ---------------------------------------------------------------------------
# v0.7: gerçek webcam koşullarına yakın uç kesit (NYM / H05VV-F 3x2,5 benzeri)
# ---------------------------------------------------------------------------

REALISTIC_COLOR_SETS = {
    "3G": ["kahverengi", "mavi", "yeşil-sarı"],      # 3G2,5: L, N, PE
    "3x": ["kahverengi", "siyah", "gri"],            # 3x2,5: L1, L2, L3
}


def render_realistic_section(n_cores: int = 3, outer_d: float = 1050.0, width: int = 1920, height: int = 1080,
                             core_ratio: float = 0.34, colors: str = "3G", jacket=(175, 178, 180),
                             filler=(205, 208, 210), background=(95, 100, 105), blur_sigma: float = 4.0,
                             noise: float = 4.0, vignette: float = 0.25, solid_conductor: bool = True,
                             conductor_ratio: float = 0.55, seed: int = 0, center_offset=(0.0, 0.0),
                             gap_px: float = 0.0, highlight: bool = True, envelope_shadow: float = 0.0,
                             core_colors: dict | None = None) -> tuple[np.ndarray, SectionTruth]:
    """Kameraya yakın tutulmuş, odağı tam olmayan gerçekçi kesit.

    * Kılıf açık gri (NYM), iç dolgu daha açık; damarlar birbirine **değer** (gap_px=0).
    * Odak bulanıklığı ``blur_sigma`` (σ=4 px → kenar genişliği ≈ 10 px; kullanıcının kamerasında
      7,7–13 px ölçüldü), kenar kararması (vignette), sensör gürültüsü, kesim yüzeyi dokusu,
      iletkende parlama.
    * ``core_ratio`` = damar çapı / dış çap (NYM 3x2,5: ≈ 3,4 / 9,8 ≈ 0,35).
    * ``envelope_shadow`` > 0: damar demetinin çevresinde koyu bir gölge halkası (damarlar dolgudan
      biraz içeride kesildiğinde görülür). Bu halka, damarları içine alan **büyük bir çember** gibi
      görünür; v0.6 bu çemberi tek damar sanıyordu (kullanıcının 593 px / 1053 px sonucu).
    GERÇEK görüntü değildir.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), np.float32)
    img[:] = background
    # zemin dokusu
    tex = cv2.GaussianBlur(rng.normal(0, 12, (height, width)).astype(np.float32), (0, 0), 6)
    img += tex[..., None]
    cx, cy = width / 2 + center_offset[0], height / 2 + center_offset[1]
    R = outer_d / 2
    cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(R)), jacket, -1, cv2.LINE_AA)
    rin = R * 0.84
    cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(rin)), filler, -1, cv2.LINE_AA)
    rc = core_ratio * outer_d / 2
    if n_cores == 1:
        ring = 0.0
    else:
        ring = (rc + gap_px / 2) / math.sin(math.pi / n_cores)
    names = REALISTIC_COLOR_SETS.get(colors, COLOR_SETS.get(n_cores, []))
    names = (names + list(CORE_COLORS))[:n_cores] if len(names) < n_cores else names[:n_cores]
    phase = rng.uniform(0, 2 * math.pi)
    cores = []
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    if envelope_shadow > 0 and n_cores > 1:
        renv = ring + rc
        cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(renv + 6)),
                   [v * (1 - envelope_shadow) for v in filler], -1, cv2.LINE_AA)
    for k in range(n_cores):
        g = phase + 2 * math.pi * k / n_cores
        px, py = cx + ring * math.cos(g), cy + ring * math.sin(g)
        col = np.array((core_colors or CORE_COLORS)[names[k]], np.float32)
        cv2.circle(img, (int(round(px)), int(round(py))), int(round(rc)), col.tolist(), -1, cv2.LINE_AA)
        if names[k] == "yeşil-sarı":     # şerit: yarısı yeşil
            m = ((xx - px) ** 2 + (yy - py) ** 2 < rc ** 2) & ((xx - px) * 0.8 + (yy - py) * 0.6 > rc * 0.2)
            img[m] = (60, 150, 60)
        rk = rc * conductor_ratio
        cu = np.array((70, 125, 205), np.float32)
        cv2.circle(img, (int(round(px)), int(round(py))), int(round(rk)), cu.tolist(), -1, cv2.LINE_AA)
        dd = np.hypot(xx - px, yy - py)
        inside = dd < rk
        if solid_conductor:
            if highlight:   # kesim izi: parlak şerit
                band = inside & (np.abs((xx - px) * 0.6 - (yy - py) * 0.8) < rk * 0.25)
                img[band] = np.minimum(255, img[band] + 45)
        else:
            sr = max(2.0, rk / 9)
            for _ in range(int((rk / sr) ** 2 * 0.8)):
                a, rr = rng.uniform(0, 2 * math.pi), rk * math.sqrt(rng.uniform(0, 1)) * 0.95
                cv2.circle(img, (int(px + rr * math.cos(a)), int(py + rr * math.sin(a))), int(sr),
                           (cu + rng.uniform(-20, 40)).tolist(), -1, cv2.LINE_AA)
        cores.append(CoreTruth(px, py, 2 * rc, 2 * rk, names[k]))
    # kesim yüzeyi dokusu (kılıf ve damarlarda)
    cut = cv2.GaussianBlur(rng.normal(0, 8, (height, width)).astype(np.float32), (0, 0), 2)
    msk = (np.hypot(xx - cx, yy - cy) < R)[..., None]
    img = np.where(msk, img + cut[..., None], img)
    # yandan ışık: doğrusal parlaklık eğimi + kenar kararması
    grad_l = 1.0 + 0.12 * (xx - cx) / width
    r2 = ((xx - width / 2) ** 2 + (yy - height / 2) ** 2) / ((width / 2) ** 2 + (height / 2) ** 2)
    img *= (grad_l * (1 - vignette * r2))[..., None]
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    img += rng.normal(0, noise, img.shape)
    out = np.clip(img, 0, 255).astype(np.uint8)
    return out, SectionTruth(cx, cy, outer_d, tuple(cores), "bakir")


@dataclass(frozen=True)
class InsulatedCoreTruth:
    """Tek damar: iletken (cx_c, cy_c, r_c) ve yalıtım dışı (cx, cy, r_o). Kalınlık iletken merkezinden ölçülür."""
    cx: float
    cy: float
    r_outer: float
    cx_c: float
    cy_c: float
    r_conductor: float
    n_strands: int                    # 1 = dolu iletken
    strand_d: float | None

    @property
    def offset(self) -> float:
        return math.hypot(self.cx_c - self.cx, self.cy_c - self.cy)

    @property
    def t_min(self) -> float:
        return self.r_outer - self.offset - self.r_conductor

    @property
    def t_max(self) -> float:
        return self.r_outer + self.offset - self.r_conductor

    @property
    def t_mean(self) -> float:
        """Iletken merkezinden eşit açılı ışınlarla ortalama kalınlık (sayısal)."""
        a = np.linspace(0, 2 * math.pi, 3600, endpoint=False)
        dx, dy = self.cx_c - self.cx, self.cy_c - self.cy
        b = np.cos(a) * dx + np.sin(a) * dy
        d = -b + np.sqrt(b * b - (dx * dx + dy * dy - self.r_outer ** 2))
        return float(np.mean(d) - self.r_conductor)


def _strand_layout(n_layers: int, d: float) -> list[tuple[float, float]]:
    """Konsantrik telli iletken (1 + 6 + 12 + …) tel merkezleri, tel çapı d."""
    pts = [(0.0, 0.0)]
    for k in range(1, n_layers + 1):
        n = 6 * k
        for i in range(n):
            a = 2 * math.pi * i / n + (0.0 if k % 2 else math.pi / n)
            pts.append((k * d * math.cos(a), k * d * math.sin(a)))
    return pts


def render_insulated_core(r_outer: float = 120.0, r_conductor: float = 70.0, offset=(0.0, 0.0),
                          size=(480, 400), blur_sigma: float = 2.0, noise: float = 2.0, strand_layers: int = 0,
                          insulation=(170, 90, 30), conductor=(60, 130, 200), background=(215, 215, 215),
                          gap=(30, 50, 80), seed: int = 0) -> tuple[np.ndarray, InsulatedCoreTruth]:
    """Tek yalıtımlı damar kesiti (renkli yalıtım, bakır iletken, açık zemin). ``offset``: iletken merkezinin
    yalıtım merkezine göre kayması (px). ``strand_layers`` > 0: 1+6+12… telli iletken (tel arası koyu boşluk).
    Kenarlar 4× süper örnekleme + Gauss bulanıklık (σ). SENTETİKTİR."""
    rng = np.random.default_rng(seed)
    ss = 4
    w, h = size
    W, H = w * ss, h * ss
    img = np.empty((H, W, 3), np.float32)
    img[:] = background
    cx, cy = w / 2.0, h / 2.0
    ccx, ccy = cx + offset[0], cy + offset[1]

    def P(x, y):
        return (int(round((x + 0.5) * ss - 0.5)), int(round((y + 0.5) * ss - 0.5)))

    sh = 8
    sc = 1 << sh

    def circle(c, r, color):
        x, y = (c[0] + 0.5) * ss - 0.5, (c[1] + 0.5) * ss - 0.5
        cv2.circle(img, (int(round(x * sc)), int(round(y * sc))), int(round(r * ss * sc)), color, -1, cv2.LINE_AA, sh)

    circle((cx, cy), r_outer, insulation)
    n_str, sd = 1, None
    if strand_layers > 0:
        sd = 2 * r_conductor / (2 * strand_layers + 1)
        circle((ccx, ccy), r_conductor, gap)
        lay = _strand_layout(strand_layers, sd)
        for (px, py) in lay:
            circle((ccx + px, ccy + py), sd / 2 * 0.98, conductor)
        n_str = len(lay)
    else:
        circle((ccx, ccy), r_conductor, conductor)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma * ss)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    del P
    return out, InsulatedCoreTruth(cx, cy, r_outer, ccx, ccy, r_conductor, n_str, sd)
