"""90° (veya başka açılı) V-blokta çapa bağlı eksen kayması ve ölçek düzeltmesi (v0.30).

Fizik: açısı θ olan bir V-bloğa yatırılan silindirin ekseni, V'nin tepe çizgisinden h = r / sin(θ/2) yüksekte
durur. 90° V-blokta h = r·√2; referans pimden farklı çaptaki kablonun ekseni Δz = (D − D_ref)/2 · 1/sin(θ/2)
kadar kayar (90°: Δz = Δr·√2).

Bu kayma ölçeği YALNIZCA kamera bu kayma doğrultusunda bakıyorsa (V'nin ağzına üstten) değiştirir: kablo kameraya
yaklaşır, büyük görünür. Kamera yandan bakıyorsa (optik eksen kayma doğrultusuna dik) kablo görüntüde yalnızca
yukarı kayar; ölçek değişmez ve düzeltme UYGULANMAZ.

Üstten bakışta iğne deliği modeliyle D_ölçülen = D·Z0/(Z0 − Δz(D)); çözüm kapalı biçimdedir:
    D = D_ölçülen · (Z0 + c·D_ref) / (Z0 + c·D_ölçülen),   c = 1 / (2·sin(θ/2))
Z0: kameranın izdüşüm merkezinden referans pimin eksenine uzaklık (kullanıcı ölçer; bilinmiyorsa düzeltme yok).

Pim regresyonu (D = a·px + b) farklı çaplı pimlerle AYNI V-blokta yapıldıysa bu etkiyi doğrusal olarak zaten
içerir; o durumda düzeltme iki kez uygulanmasın diye atlanır. Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

VIEW_TOP = "TOP"     # kamera V'nin ağzına bakıyor (kayma optik eksen boyunca)
VIEW_SIDE = "SIDE"   # kamera yandan bakıyor (kayma optik eksene dik)


@dataclass(frozen=True)
class VBlockGeometry:
    angle_deg: float = 90.0
    camera_view: str = VIEW_TOP
    camera_distance_mm: float | None = None       # Z0, referans pim eksenine
    ref_diameter_mm: float | None = None          # ölçeğin alındığı pim çapı
    distance_u_mm: float | None = None            # Z0'ın standart belirsizliği (k=1), bilinmiyorsa None

    def validate(self) -> None:
        if not 30.0 <= self.angle_deg <= 150.0:
            raise ValueError("V-blok açısı 30–150° olmalı")
        if self.camera_view not in (VIEW_TOP, VIEW_SIDE):
            raise ValueError("Kamera yönü TOP veya SIDE olmalı")
        for name, v in (("Kamera uzaklığı", self.camera_distance_mm), ("Referans çap", self.ref_diameter_mm)):
            if v is not None and v <= 0:
                raise ValueError(f"{name} pozitif olmalı")

    @property
    def c(self) -> float:
        return 1.0 / (2.0 * math.sin(math.radians(self.angle_deg) / 2.0))

    def axis_shift_mm(self, d_mm: float) -> float | None:
        """Referans pime göre eksen kayması Δz (mm); referans çap bilinmiyorsa None."""
        if self.ref_diameter_mm is None:
            return None
        return (d_mm - self.ref_diameter_mm) * self.c

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> VBlockGeometry:
        return cls(**{k: d.get(k) for k in ("angle_deg", "camera_view", "camera_distance_mm", "ref_diameter_mm",
                                             "distance_u_mm") if k in d})


@dataclass(frozen=True)
class VBlockCorrection:
    value_mm: float          # düzeltilmiş çap
    raw_mm: float            # düzeltmeden önce
    applied: bool
    axis_shift_mm: float | None
    u_mm: float | None       # Z0 belirsizliğinden gelen standart belirsizlik (k=1); bilinmiyorsa None
    note: str


def correct_diameter(d_meas_mm: float, geom: VBlockGeometry, regression_ref_mm: tuple[float, ...] = ()
                     ) -> VBlockCorrection:
    """Ölçülen çapı (referans pim ölçeğiyle) V-blok eksen kaymasına göre düzeltir."""
    geom.validate()
    shift_raw = geom.axis_shift_mm(d_meas_mm)
    if geom.camera_view == VIEW_SIDE:
        return VBlockCorrection(d_meas_mm, d_meas_mm, False, shift_raw, None,
                                "V-blok: kamera yandan bakıyor; eksen kayması optik eksene dik, ölçek değişmez "
                                "(düzeltme gerekmez)")
    if len({round(r, 3) for r in regression_ref_mm}) >= 2:
        return VBlockCorrection(d_meas_mm, d_meas_mm, False, shift_raw, None,
                                "V-blok: ölçek farklı çaplı pimlerle aynı V-blokta regresyonla alındı; eksen kayması "
                                "regresyona zaten dahil (çift düzeltme yapılmadı)")
    if geom.camera_distance_mm is None or geom.ref_diameter_mm is None:
        return VBlockCorrection(d_meas_mm, d_meas_mm, False, None, None,
                                "V-blok düzeltmesi açık ama kamera uzaklığı veya referans pim çapı girilmedi: "
                                "düzeltme yapılmadı")
    z0, c, dr = geom.camera_distance_mm, geom.c, geom.ref_diameter_mm
    if z0 <= c * max(d_meas_mm, dr):
        raise ValueError("Kamera uzaklığı kablo boyutuna göre çok küçük")
    d = d_meas_mm * (z0 + c * dr) / (z0 + c * d_meas_mm)
    u = None
    if geom.distance_u_mm is not None:
        dz = d_meas_mm * c * (d_meas_mm - dr) / (z0 + c * d_meas_mm) ** 2      # ∂D/∂Z0
        u = abs(dz) * geom.distance_u_mm
    shift = (d - dr) * c
    return VBlockCorrection(d, d_meas_mm, True, shift, u,
                            f"V-blok {geom.angle_deg:g}°: eksen kayması Δz = {shift:+.2f} mm, düzeltme "
                            f"{d - d_meas_mm:+.3f} mm (Z0 = {z0:g} mm, pim {dr:g} mm)")
