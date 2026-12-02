"""Görev bazlı veri artırma (augmentation) politikaları — Aşama 4.5.

Amaç: artırma fiziksel geometriyi veya sınıf etiketini bozmasın.

* ``measurement`` (çap/ölçüm etiketi taşıyan görüntüler): yalnızca fotometrik işlemler (parlaklık,
  kontrast, gama, gürültü, hafif Gauss bulanıklığı) + piksel ölçeğini değiştirmeyen geometrik işlemler
  (yatay/dikey çevirme, 90° döndürme). Ölçek değiştiren (kırpıp büyütme, perspektif, serbest döndürme)
  işlemler YASAKTIR: px → mm etiketi geçersizleşir. Simetrik bulanıklık adım kenarının %50 geçiş noktasını
  kaydırmaz; yine de σ ≤ 1,2 px ile sınırlıdır.
* ``winding_cls`` (düzleştirilmiş sargı yaması; kablo ekseni yatay): 90° döndürme YASAK — eksenel paralel
  (PARALLEL_AXIAL) ile halka (PARALLEL_RING) sınıfları yer değiştirir. Döndürme ±8° ile sınırlı. Çevirme
  sarım yönünü (S/Z) tersine çevirir; mevcut sınıflar yön taşımadığı için etiket değişmez, kayıtta belirtilir.
* ``segmentation``: geometrik işlemler serbest (perspektif, kırpma, döndürme) ama maske ve poligon
  noktaları aynı dönüşümle taşınır. Perspektif/kırpma sonrası px cinsinden ölçüm etiketleri geçersiz sayılır.

Her çağrı, uygulanan işlemleri ve ``px_scale`` (piksel ölçeği çarpanı; bilinmiyorsa ``None``) kaydını döndürür.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

PHOTOMETRIC = ("brightness", "contrast", "gamma", "noise", "blur")
GEOMETRIC_EXACT = ("hflip", "vflip", "rot90")            # ölçek ve uzaklık birebir korunur
GEOMETRIC_SCALE = ("rotate", "crop_resize", "perspective")


@dataclass(frozen=True)
class Policy:
    name: str
    ops: tuple[str, ...]
    forbidden: tuple[str, ...]
    p: float = 0.5                          # her işlemin uygulanma olasılığı
    max_rotate_deg: float = 0.0
    max_blur_sigma: float = 1.2
    brightness: float = 0.15                # ± oran
    contrast: float = 0.15
    gamma: tuple[float, float] = (0.8, 1.25)
    noise_sigma: float = 4.0                # 8 bit gri düzey
    crop_min: float = 0.8                   # kırpma: kenarın en az oranı
    perspective: float = 0.04               # köşe kayması / kenar
    notes_tr: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        bad = set(self.ops) & set(self.forbidden)
        if bad:
            raise ValueError(f"{self.name}: yasak işlem politikaya eklenemez: {sorted(bad)}")
        unknown = set(self.ops) - set(PHOTOMETRIC + GEOMETRIC_EXACT + GEOMETRIC_SCALE)
        if unknown:
            raise ValueError(f"Bilinmeyen işlem: {sorted(unknown)}")


POLICIES: dict[str, Policy] = {
    "measurement": Policy(
        "measurement", PHOTOMETRIC + GEOMETRIC_EXACT, GEOMETRIC_SCALE,
        notes_tr=("Ölçek değiştiren işlem yok: px ölçüm etiketleri ve kalibrasyon geçerli kalır.",)),
    "winding_cls": Policy(
        "winding_cls", PHOTOMETRIC + ("hflip", "vflip", "rotate", "crop_resize"), ("rot90", "perspective"),
        max_rotate_deg=8.0, crop_min=0.85,
        notes_tr=("90° döndürme eksenel/halka sınıflarını karıştırır: yasak.",
                  "Çevirme sarım yönünü (S/Z) tersine çevirir; sınıflar yön taşımıyor.")),
    "segmentation": Policy(
        "segmentation", PHOTOMETRIC + GEOMETRIC_EXACT + GEOMETRIC_SCALE, (), max_rotate_deg=20.0,
        notes_tr=("Maske ve poligon aynı dönüşümle taşınır; ölçek değişince px etiketleri geçersiz.",)),
}


@dataclass
class AugResult:
    image: np.ndarray
    mask: np.ndarray | None
    points: np.ndarray | None
    applied: list[str]
    px_scale: float | None                  # piksel uzunluk çarpanı (1.0 = değişmedi); None = tanımsız
    handedness_flipped: bool = False


def _warp(img, mask, pts, M, size, perspective=False):
    w, h = size
    border = cv2.BORDER_REFLECT_101
    if perspective:
        img = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)
        mask = None if mask is None else cv2.warpPerspective(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if pts is not None:
            pts = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
    else:
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)
        mask = None if mask is None else cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if pts is not None:
            pts = pts @ M[:, :2].T + M[:, 2]
    return img, mask, pts


def augment(image: np.ndarray, policy: str | Policy, rng: np.random.Generator, mask: np.ndarray | None = None,
            points: np.ndarray | None = None) -> AugResult:
    """``points``: (N, 2) piksel koordinatları (poligon köşeleri, ölçüm uç noktaları …)."""
    pol = POLICIES[policy] if isinstance(policy, str) else policy
    img = image.copy()
    m = None if mask is None else mask.copy()
    pts = None if points is None else np.asarray(points, np.float64).copy()
    applied: list[str] = []
    scale: float | None = 1.0
    flipped = False
    h, w = img.shape[:2]

    def on(op):
        return op in pol.ops and rng.random() < pol.p

    # --- geometrik (birebir)
    if on("hflip"):
        img = img[:, ::-1].copy()
        m = None if m is None else m[:, ::-1].copy()
        if pts is not None:
            pts[:, 0] = (w - 1) - pts[:, 0]
        applied.append("hflip")
        flipped = not flipped
    if on("vflip"):
        img = img[::-1].copy()
        m = None if m is None else m[::-1].copy()
        if pts is not None:
            pts[:, 1] = (h - 1) - pts[:, 1]
        applied.append("vflip")
        flipped = not flipped
    if on("rot90"):
        k = int(rng.integers(1, 4))
        for _ in range(k):                   # saat yönünün tersine 90°: (x, y) → (y, W-1-x)
            hh, ww = img.shape[:2]
            img = np.ascontiguousarray(np.rot90(img))
            m = None if m is None else np.ascontiguousarray(np.rot90(m))
            if pts is not None:
                pts = np.stack([pts[:, 1], (ww - 1) - pts[:, 0]], axis=1)
        applied.append(f"rot90x{k}")
        h, w = img.shape[:2]
    # --- geometrik (ölçek/uzaklık değişebilir)
    if on("rotate") and pol.max_rotate_deg > 0:
        a = float(rng.uniform(-pol.max_rotate_deg, pol.max_rotate_deg))
        M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), a, 1.0)
        img, m, pts = _warp(img, m, pts, M, (w, h))
        applied.append(f"rotate{a:+.1f}")
    if on("crop_resize"):
        f = float(rng.uniform(pol.crop_min, 1.0))
        cw, ch = max(2, int(w * f)), max(2, int(h * f))
        x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        sx, sy = w / cw, h / ch
        M = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]], np.float64)
        img, m, pts = _warp(img, m, pts, M, (w, h))
        scale = None if scale is None or abs(sx - sy) > 1e-9 else scale * sx
        applied.append(f"crop_resize{f:.2f}")
    if on("perspective"):
        d = pol.perspective * min(w, h)
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = (src + rng.uniform(-d, d, src.shape)).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        img, m, pts = _warp(img, m, pts, M, (w, h), perspective=True)
        scale = None
        applied.append("perspective")
    # --- fotometrik (maske/nokta değişmez)
    f32 = img.astype(np.float32)
    if on("brightness"):
        f32 *= 1.0 + float(rng.uniform(-pol.brightness, pol.brightness))
        applied.append("brightness")
    if on("contrast"):
        c = 1.0 + float(rng.uniform(-pol.contrast, pol.contrast))
        f32 = (f32 - f32.mean()) * c + f32.mean()
        applied.append("contrast")
    if on("gamma"):
        g = float(rng.uniform(*pol.gamma))
        f32 = 255.0 * np.power(np.clip(f32, 0, 255) / 255.0, g)
        applied.append("gamma")
    if on("noise"):
        f32 += rng.normal(0, pol.noise_sigma, f32.shape).astype(np.float32)
        applied.append("noise")
    img = np.clip(f32, 0, 255).astype(image.dtype)
    if on("blur") and pol.max_blur_sigma > 0:
        s = float(rng.uniform(0.3, pol.max_blur_sigma))
        img = cv2.GaussianBlur(img, (0, 0), s)
        applied.append(f"blur{s:.2f}")
    return AugResult(img, m, pts, applied, scale, flipped)


def polygon_length(points: np.ndarray) -> float:
    d = np.diff(np.vstack([points, points[:1]]), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def segment_length(a, b) -> float:
    return math.dist(tuple(a), tuple(b))
