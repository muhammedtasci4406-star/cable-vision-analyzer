"""Sanal kablo tanımı (mm cinsinden) ve sanal kamerada görüntüsünün oluşturulması.

Hazır örnekler (``PRESETS``) **simülasyon girdisidir, katalog verisi değildir**: ölçüler
yalnızca simülasyonun hangi büyüklükte bir kabloyu taklit edeceğini belirler; hiçbir
üreticinin ürününü temsil etmez ve katalog veritabanına yazılmaz.

Görüntü oluşturma, mevcut sentetik üreticileri kullanır (``winding.synthetic``,
``cross_section.synthetic``) ama boyutları piksel olarak değil, sanal kameranın
geometrisinden (``VirtualCamera``) hesaplar. Kablo katmanı + saydamlık maskesi bir kez
çizilir; hareket (kameraya gösterme) bu katmanın kaydırılmasıyla yapılır.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np

from simulation.virtual_camera import VirtualCamera

# tel ve kılıf renkleri (BGR, doğrusal parlaklık 0..255)
WIRE_MATERIALS = {
    "bakir": ((70, 125, 205), "Bakır"),
    "kalay": ((190, 192, 196), "Kalaylı bakır"),
    "celik": ((160, 165, 170), "Çelik"),
    "siyah": ((60, 60, 62), "Siyah plastik"),
}
JACKET_COLORS = {
    "siyah": ((38, 38, 40), "Siyah"),
    "gri": ((175, 178, 180), "Gri"),
    "beyaz": ((225, 226, 228), "Beyaz"),
    "turuncu": ((40, 120, 230), "Turuncu"),
    "mavi": ((170, 95, 40), "Mavi"),
    "kirmizi": ((40, 40, 185), "Kırmızı"),
}
WINDING_KINDS = {
    "plain": "Düz kılıf (sargı görünmez)",
    "spiral": "Spiral",
    "axial": "Paralel (eksene paralel teller)",
    "ring": "Paralel (halka)",
    "cross": "Çapraz sarım",
    "braid": "Örgü",
}
# sentetik tür → WindingClass değeri
WINDING_TO_CLASS = {"spiral": "SPIRAL", "axial": "PARALLEL_AXIAL", "ring": "PARALLEL_RING",
                    "cross": "CROSS_WOUND", "braid": "BRAIDED"}


@dataclass(frozen=True)
class CableSpec:
    name: str
    view: str = "side"                  # "side" yan görünüş | "end" uç kesit
    outer_d_mm: float = 10.0
    lighting: str = "both"              # "both" arka ışık (çap) + ön ışık (sargı) | "front" | "back"
    winding: str = "plain"
    winding_angle_deg: float = 30.0     # eksene göre tel açısı α
    n_wires: int = 24                   # bir yöndeki tel sayısı (çevre boyunca) / halka sayısı
    wire_fraction: float = 0.8          # periyodun tel kaplayan kısmı (kalanı boşluk)
    wire_material: str = "bakir"
    jacket_color: str = "siyah"
    n_cores: int = 0                    # uç kesitte damar sayısı (0 = damarsız / boru)
    core_d_mm: float | None = None      # yalıtım dahil damar çapı
    conductor_d_mm: float | None = None
    inner_d_mm: float | None = None     # boru/hortum iç çapı (yalnızca n_cores == 0)
    axis_angle_deg: float = 3.0         # yan görünüşte kablo ekseninin görüntüdeki eğimi
    notes: str = ""

    def validate(self) -> None:
        if self.view not in ("side", "end"):
            raise ValueError("Görünüş 'side' veya 'end' olmalı")
        if not 0.5 <= self.outer_d_mm <= 80:
            raise ValueError("Dış çap 0,5–80 mm aralığında olmalı")
        if self.lighting not in ("both", "front", "back"):
            raise ValueError("Işık 'both', 'front' veya 'back' olmalı")
        if self.winding not in WINDING_KINDS:
            raise ValueError(f"Bilinmeyen sargı türü: {self.winding}")
        if self.view == "end" and self.n_cores > 0:
            if not self.core_d_mm or self.core_d_mm >= self.outer_d_mm:
                raise ValueError("Damar çapı dış çaptan küçük olmalı")
            if self.n_cores > 1 and self.core_d_mm / math.sin(math.pi / self.n_cores) > self.outer_d_mm * 0.84:
                raise ValueError("Damarlar kılıfın içine sığmıyor")
        if self.inner_d_mm is not None and not 0 < self.inner_d_mm < self.outer_d_mm:
            raise ValueError("İç çap dış çaptan küçük olmalı")

    def as_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, CableSpec] = {p.name: p for p in [
    CableSpec("Düz kılıflı kablo Ø6 mm — arka ışık (çap)", "side", 6.0, lighting="back", winding="plain"),
    CableSpec("Düz kılıflı kablo Ø6 mm — yalnızca ön ışık (zor durum)", "side", 6.0, lighting="front",
              winding="plain", jacket_color="gri"),
    CableSpec("Spiral sargı Ø12 mm, α=30°, 24 tel (bakır)", "side", 12.0, winding="spiral",
              winding_angle_deg=30, n_wires=24),
    CableSpec("Örgü blendaj Ø8 mm, α=35°, 24 tel (kalaylı)", "side", 8.0, winding="braid",
              winding_angle_deg=35, n_wires=24, wire_material="kalay"),
    CableSpec("Çapraz sargı Ø15 mm, α=40°, 30 tel (çelik)", "side", 15.0, winding="cross",
              winding_angle_deg=40, n_wires=30, wire_material="celik"),
    CableSpec("Eksenel paralel teller Ø10 mm, 36 tel", "side", 10.0, winding="axial", n_wires=36,
              winding_angle_deg=0),
    CableSpec("Halka sargı Ø10 mm, 40 halka/çevre adımı", "side", 10.0, winding="ring", n_wires=40,
              winding_angle_deg=90),
    CableSpec("3 damarlı kablo uç kesiti Ø9,8 mm", "end", 9.8, n_cores=3, core_d_mm=3.4,
              conductor_d_mm=1.8, jacket_color="gri"),
    CableSpec("5 damarlı kablo uç kesiti Ø14 mm", "end", 14.0, n_cores=5, core_d_mm=3.9,
              conductor_d_mm=2.2, jacket_color="siyah"),
    CableSpec("Boru/hortum uç kesiti Ø12 mm, iç Ø8 mm", "end", 12.0, n_cores=0, inner_d_mm=8.0,
              jacket_color="beyaz"),
]}


@dataclass
class RenderedCable:
    """Kanonik pozda (görüntü ortası) çizilmiş kablo katmanı."""

    layer: np.ndarray            # float32 BGR
    alpha: np.ndarray            # float32 0..1
    background: np.ndarray       # float32 BGR
    truth: dict
    polygons: dict = field(default_factory=dict)   # sınıf adı → [N×2 dizi, ...] (tam görüntü, kanonik poz)


def truth_for(spec: CableSpec, cam: VirtualCamera) -> dict:
    """Bilinen gerçek değerler (mm). Ölçüm değil: simülasyonun girdisi."""
    D = spec.outer_d_mm
    t = {"outer_d_mm": D, "view": spec.view, "lighting": spec.lighting, "px_per_mm": cam.px_per_mm,
         "mm_per_px": cam.mm_per_px}
    if spec.view == "side":
        d_px = cam.side_diameter_px(D)
        t.update(outer_d_px=d_px, outer_d_px_axis_plane=D * cam.px_per_mm,
                 perspective_bias_pct=(d_px / (D * cam.px_per_mm) - 1) * 100,
                 axis_angle_deg=spec.axis_angle_deg)
        if spec.winding != "plain":
            a = {"axial": 0.0, "ring": 90.0}.get(spec.winding, spec.winding_angle_deg)
            if spec.winding == "ring":
                perp = math.pi * D / spec.n_wires
            else:
                perp = math.pi * D / spec.n_wires * math.cos(math.radians(a))
            lay = None if a <= 0 or a >= 89.9 else math.pi * D / math.tan(math.radians(a))
            t.update(winding=spec.winding, winding_class=WINDING_TO_CLASS[spec.winding], angle_deg=a,
                     n_wires=spec.n_wires, perp_period_mm=perp, gap_mm=perp * (1 - spec.wire_fraction),
                     wire_width_mm=perp * spec.wire_fraction, lay_length_mm=lay)
        else:
            t.update(winding="plain", winding_class=None)
    else:
        t.update(outer_d_px=cam.end_diameter_px(D), n_cores=spec.n_cores, core_d_mm=spec.core_d_mm,
                 conductor_d_mm=spec.conductor_d_mm, inner_d_mm=spec.inner_d_mm)
    return t


# ---------------------------------------------------------------------------
# Çizim
# ---------------------------------------------------------------------------

def _background(cam: VirtualCamera, lighting: str, rng: np.random.Generator) -> np.ndarray:
    h, w = cam.height, cam.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if lighting == "back":
        base = rng.uniform(220, 238)
        g = base * (1 + 0.04 * (xx / w - 0.5) + 0.03 * (yy / h - 0.5))
        bg = np.repeat(g[..., None], 3, axis=2)
        bg *= np.array([1.0, 1.0, 0.98], np.float32)
    else:
        base = rng.uniform(120, 175)
        g = base * (1 + rng.uniform(-0.12, 0.12) * (xx / w - 0.5) + rng.uniform(-0.1, 0.1) * (yy / h - 0.5))
        tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3) * rng.uniform(2, 6)
        tint = np.array(rng.uniform(0.92, 1.05, 3), np.float32)
        bg = (g + tex)[..., None] * tint
    return bg.astype(np.float32)


def _side_coords(cam: VirtualCamera, axis_angle_deg: float):
    h, w = cam.height, cam.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = math.radians(axis_angle_deg)
    cx, cy = w / 2, h / 2
    xr = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
    yr = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
    return xr, yr


def _render_side(spec: CableSpec, cam: VirtualCamera, rng: np.random.Generator, seed: int) -> RenderedCable:
    d_px = cam.side_diameter_px(spec.outer_d_mm)
    R = d_px / 2
    if R * 2 > cam.height * 0.95:
        raise ValueError("Kablo görüntüye sığmıyor: kamerayı uzaklaştırın (mesafeyi artırın)")
    xr, yr = _side_coords(cam, spec.axis_angle_deg)
    alpha = np.clip(R - np.abs(yr) + 0.5, 0, 1).astype(np.float32)
    phi = np.arcsin(np.clip(yr / max(R, 1e-6), -1, 1))
    shade = np.clip(np.cos(phi), 0, 1) ** 0.6

    if spec.winding == "plain":
        col = np.array(JACKET_COLORS[spec.jacket_color][0], np.float32)
        spec_hl = 0.35 * np.exp(-((yr / R + 0.35) ** 2) / 0.02)            # parlama şeridi
        val = (0.45 + 0.55 * shade)
        layer = val[..., None] * col + (spec_hl * 120)[..., None]
    else:
        from winding.synthetic import render_wound_cable

        a = {"axial": 0.0, "ring": 90.0}.get(spec.winding, spec.winding_angle_deg)
        g, _ = render_wound_cable(spec.winding, alpha_deg=a, n_wires=spec.n_wires, diameter_px=d_px,
                                  wire_fraction=spec.wire_fraction, width=cam.width, height=cam.height,
                                  axis_angle_deg=spec.axis_angle_deg, seed=seed, noise=0.0, blur=0.0,
                                  background=0.0, light_gradient=0.0)
        val = g.astype(np.float32) / 240.0
        col = np.array(WIRE_MATERIALS[spec.wire_material][0], np.float32)
        layer = val[..., None] * col * 1.25
    if spec.lighting == "back":
        # arka ışık: nesne koyu siluet, yüzeyden çok az ışık gelir
        layer = layer * 0.18 + 12.0
    bg = _background(cam, spec.lighting, rng)
    if spec.lighting != "back":    # kablonun altındaki yumuşak gölge
        sh = np.clip(R * 1.15 - np.abs(yr - 0.25 * R), 0, None)
        sh = cv2.GaussianBlur((sh > 0).astype(np.float32), (0, 0), max(2.0, 0.2 * R))
        bg *= (1 - 0.35 * sh)[..., None]
    # YOLO için çokgen: eğik bant (görüntü dışına taşan uçlar kırpılır)
    th = math.radians(spec.axis_angle_deg)
    ux, uy = math.cos(th), math.sin(th)
    nx, ny = -uy, ux
    L = math.hypot(cam.width, cam.height)
    cx, cy = cam.width / 2, cam.height / 2
    poly = np.array([[cx - ux * L + nx * R, cy - uy * L + ny * R], [cx + ux * L + nx * R, cy + uy * L + ny * R],
                     [cx + ux * L - nx * R, cy + uy * L - ny * R], [cx - ux * L - nx * R, cy - uy * L - ny * R]],
                    np.float32)
    return RenderedCable(layer.astype(np.float32), alpha, bg, truth_for(spec, cam), {"kablo_yan": [poly]})


def _circle_poly(cx: float, cy: float, r: float, n: int = 48) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]).astype(np.float32)


def _render_end(spec: CableSpec, cam: VirtualCamera, rng: np.random.Generator, seed: int) -> RenderedCable:
    D_px = cam.end_diameter_px(spec.outer_d_mm)
    R = D_px / 2
    if D_px > min(cam.width, cam.height) * 0.95:
        raise ValueError("Kesit görüntüye sığmıyor: kamerayı uzaklaştırın (mesafeyi artırın)")
    w, h = cam.width, cam.height
    cx, cy = w / 2, h / 2
    jacket = JACKET_COLORS[spec.jacket_color][0]
    polys: dict[str, list] = {"kablo_uc": [_circle_poly(cx, cy, R)]}
    truth = truth_for(spec, cam)
    if spec.n_cores > 0:
        from cross_section.synthetic import render_realistic_section

        cr = (spec.conductor_d_mm or spec.core_d_mm * 0.55) / spec.core_d_mm
        img, st = render_realistic_section(
            n_cores=spec.n_cores, outer_d=D_px, width=w, height=h, core_ratio=spec.core_d_mm / spec.outer_d_mm,
            colors=f"{spec.n_cores}G" if spec.n_cores in (3, 5) else "", jacket=jacket,
            filler=tuple(min(255, c + 25) for c in jacket), background=(0, 0, 0), blur_sigma=0.0, noise=0.0,
            vignette=0.0, conductor_ratio=cr, seed=seed)
        layer = img.astype(np.float32)
        polys["damar"] = [_circle_poly(c.cx, c.cy, c.core_d / 2, 32) for c in st.cores]
        truth["core_colors"] = [c.color for c in st.cores]
        truth["core_centers_px"] = [(c.cx, c.cy) for c in st.cores]
    else:
        layer = np.zeros((h, w, 3), np.float32)
        layer[:] = jacket
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rr = np.hypot(xx - cx, yy - cy)
        layer *= (1 + 0.1 * (xx - cx) / max(R, 1))[..., None]
        layer += cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), 2)[..., None]
        if spec.inner_d_mm:
            ri = spec.inner_d_mm * cam.px_per_mm / 2
            hole = np.clip(ri - rr + 0.5, 0, 1)[..., None]
            layer = layer * (1 - hole) + 18.0 * hole      # boru içi karanlık
            truth["inner_d_px"] = 2 * ri
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    alpha = np.clip(R - np.hypot(xx - cx, yy - cy) + 0.5, 0, 1).astype(np.float32)
    bg = _background(cam, "back" if spec.lighting == "back" else "front", rng)
    return RenderedCable(layer, alpha, bg, truth, polys)


def render_cable(spec: CableSpec, cam: VirtualCamera, seed: int = 0) -> RenderedCable:
    spec.validate()
    rng = np.random.default_rng(seed)
    return _render_side(spec, cam, rng, seed) if spec.view == "side" else _render_end(spec, cam, rng, seed)


def compose(rc: RenderedCable, dx: float = 0.0, dy: float = 0.0, rot_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Kablo katmanını (dx, dy) kaydırıp rot_deg döndürerek zemine yerleştirir. (float BGR, 2×3 matris)"""
    h, w = rc.alpha.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot_deg, 1.0)
    M[0, 2] += dx
    M[1, 2] += dy
    if dx == 0 and dy == 0 and rot_deg == 0:
        layer, alpha = rc.layer, rc.alpha
    else:
        layer = cv2.warpAffine(rc.layer, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpAffine(rc.alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if "kablo_yan" in rc.polygons:     # yan görünüşte bant sonsuz uzunlukta: kenarda kesilmemeli
        alpha_side = cv2.warpAffine(rc.alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if abs(dy) > 0 or abs(dx) > 0:
            alpha = alpha_side
    a = alpha[..., None]
    return rc.background * (1 - a) + layer * a, M


def transform_polygons(polys: dict, M: np.ndarray) -> dict:
    out = {}
    for k, lst in polys.items():
        out[k] = [(np.c_[p, np.ones(len(p))] @ M.T).astype(np.float32) for p in lst]
    return out


def auto_distance_mm(spec: CableSpec, cam: VirtualCamera, fill: float = 0.33,
                     lo: float = 50.0, hi: float = 400.0) -> float:
    """Kablo kare yüksekliğinin ≈ ``fill`` kadarını kaplayacak mesafe (web kamerası yakın odak sınırıyla)."""
    z = cam.f_px * spec.outer_d_mm / (fill * cam.height)
    return float(min(max(z, lo), hi))


def with_overrides(spec: CableSpec, **kw) -> CableSpec:
    return replace(spec, **kw)
