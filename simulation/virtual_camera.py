"""Sanal kamera: iğne deliği geometrisi + sensör/mercek etkileri.

Geometri
--------
Odak uzaklığı piksel cinsinden ``f_px = f_mm / piksel_boyu_mm``. Nesne düzlemi kameradan
``Z`` mm uzaktaysa ölçek ``px/mm = f_px / Z`` olur.

* **Uç kesit** (kesim yüzü optik eksene dik bir düzlem): görüntü çapı ``D·f_px / Z`` (tam).
* **Yan görünüş** (ekseni Z mesafesinde, görüntü düzlemine paralel silindir): kameradan
  silindire çizilen teğet ışınlar yüzünden görünen yarıçap ``f_px·R / sqrt(Z² − R²)``;
  yani silindir, ekseninin bulunduğu düzlemdeki ölçekle hesaplanandan biraz büyük görünür.
  Bu sistematik etki simülasyonda bilerek korunur (ör. Z = 100 mm, D = 10 mm → +%0,13).

Sensör/mercek
-------------
Odak dışı bulanıklık (Gauss σ), radyal bozulma (k1, Brown modeli), kenar kararması,
pozlama kazancı, foton (atış) + okuma gürültüsü, JPEG/MJPEG sıkıştırması, hareket bulanıklığı.
Değerler tipik bir USB web kamerasını taklit eder; **belirli bir kamera modelinin ölçülmüş
değerleri değildir**.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass(frozen=True)
class VirtualCamera:
    width: int = 1280
    height: int = 720
    focal_mm: float = 3.6           # odak uzaklığı
    pixel_um: float = 3.0           # piksel boyu (1280 px genişlikte ≈ 3,84 mm sensör)
    distance_mm: float = 100.0      # kamera ↔ kablo ekseni / kesim yüzü
    blur_sigma_px: float = 1.0      # odak dışı bulanıklık (Gauss σ, px)
    k1: float = 0.0                 # radyal bozulma (negatif = fıçı)
    vignette: float = 0.15          # köşede parlaklık kaybı oranı
    exposure: float = 1.0           # pozlama kazancı
    read_noise: float = 2.0         # okuma gürültüsü (gri düzey, σ)
    shot_noise: float = 0.6         # atış gürültüsü katsayısı (σ = k·sqrt(I))
    jpeg_quality: int | None = 85   # None = sıkıştırma yok
    name: str = "Sanal web kamerası (USB, 720p)"

    # --- geometri --------------------------------------------------------
    @property
    def f_px(self) -> float:
        return self.focal_mm / (self.pixel_um / 1000.0)

    @property
    def px_per_mm(self) -> float:
        """Kablo ekseninin / kesim yüzünün bulunduğu düzlemdeki ölçek."""
        return self.f_px / self.distance_mm

    @property
    def mm_per_px(self) -> float:
        return 1.0 / self.px_per_mm

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / 2 / self.f_px))

    def end_diameter_px(self, d_mm: float) -> float:
        return d_mm * self.px_per_mm

    def side_diameter_px(self, d_mm: float) -> float:
        r = d_mm / 2
        z = self.distance_mm
        if z <= r * 1.05:
            raise ValueError("Kamera kabloya çok yakın (mesafe yarıçaptan büyük olmalı)")
        return 2 * self.f_px * r / math.sqrt(z * z - r * r)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(f_px=self.f_px, px_per_mm=self.px_per_mm, hfov_deg=self.hfov_deg)
        return d

    # --- sensör / mercek etkileri ---------------------------------------
    def apply(self, img: np.ndarray, rng: np.random.Generator, motion_px: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """``img``: float32 BGR, 0..255 doğrusal parlaklık. uint8 BGR döner."""
        out = img.astype(np.float32, copy=True)
        h, w = out.shape[:2]
        if self.k1:
            out = _radial_distort(out, self.k1)
        if self.blur_sigma_px > 0:
            out = cv2.GaussianBlur(out, (0, 0), self.blur_sigma_px)
        mx, my = motion_px
        L = math.hypot(mx, my)
        if L >= 1.0:
            k = int(math.ceil(L)) | 1
            ker = np.zeros((k, k), np.float32)
            c = k // 2
            cv2.line(ker, (int(c - mx / 2), int(c - my / 2)), (int(c + mx / 2), int(c + my / 2)), 1.0, 1)
            ker /= max(ker.sum(), 1e-6)
            out = cv2.filter2D(out, -1, ker)
        if self.vignette:
            out *= _vignette_map(w, h, float(self.vignette))[..., None]
        out *= self.exposure
        if self.shot_noise or self.read_noise:
            sig = np.sqrt(self.shot_noise ** 2 * np.clip(out, 0, 255) + self.read_noise ** 2)
            out += rng.standard_normal(out.shape).astype(np.float32) * sig
        u8 = np.clip(out, 0, 255).astype(np.uint8)
        if self.jpeg_quality:
            ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(self.jpeg_quality)])
            if ok:
                u8 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return u8


@lru_cache(maxsize=8)
def _vignette_map(w: int, h: int, v: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    return (1 - v * r2).astype(np.float32)


def _radial_distort(img: np.ndarray, k1: float) -> np.ndarray:
    """Brown radyal bozulması: ideal görüntüden bozulmuş görüntüyü üretir (ters eşleme yaklaşık)."""
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    norm = math.hypot(cx, cy)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xd, yd = (xx - cx) / norm, (yy - cy) / norm
    r2 = xd * xd + yd * yd
    # bozulmuş (xd) → ideal (xu) için tek adımlı yaklaşım: xu = xd·(1 + k1·r²)
    f = 1 + k1 * r2
    mapx = (xd * f * norm + cx).astype(np.float32)
    mapy = (yd * f * norm + cy).astype(np.float32)
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


CAMERA_PRESETS: dict[str, VirtualCamera] = {
    "Web kamerası 720p (varsayılan)": VirtualCamera(),
    "Web kamerası 1080p": VirtualCamera(width=1920, height=1080, pixel_um=2.0, name="Sanal web kamerası (USB, 1080p)"),
    "Dizüstü kamerası 720p (bulanık, gürültülü)": VirtualCamera(blur_sigma_px=2.2, read_noise=4.0, shot_noise=1.0,
                                                               jpeg_quality=70, vignette=0.3, k1=-0.04,
                                                               name="Sanal dizüstü kamerası (720p)"),
    "İdeal kamera (gürültüsüz)": VirtualCamera(blur_sigma_px=0.5, read_noise=0.0, shot_noise=0.0,
                                                jpeg_quality=None, vignette=0.0, name="İdeal sanal kamera"),
}
