"""Çalışma düzleminde ölçek: kalibre pim (veya mastar) regresyonu ``D_mm = a·D_px + b``.

Şartname v1.0: tek noktalı ölçek yerine en az 3 (önerilen 5+) bilinen çaplı pim, ölçüm aralığını
(2–30 mm) kapsayacak şekilde, kablonun konacağı V-blok konumunda ve AYNI kamera ayarlarıyla ölçülür.
``b`` kenar bulucunun sistematik sapmasını (bulanıklık, eşik), ``a`` ölçeği taşır. Yan görünüşte
perspektif büyümesi (≈ 1/√(1−(R/Z)²)) doğrusal değildir; aralık geniş ve Z küçükse artık hatada görünür.

Belirsizlik: en küçük kareler parametre kovaryansı (A tipi) + pim sertifikası (B tipi, her pim için u_ref).
Aralık dışı (ekstrapolasyon) tahminlerde uyarı verilir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MIN_PINS = 3


class ScaleFitError(ValueError):
    pass


@dataclass(frozen=True)
class PinRegression:
    a: float                                  # mm/px
    b: float                                  # mm
    cov: tuple[tuple[float, float], tuple[float, float]]   # (a, b) kovaryansı
    residual_std_mm: float
    n: int
    px_range: tuple[float, float]
    ref_mm: tuple[float, ...]
    measured_px: tuple[float, ...]
    residuals_mm: tuple[float, ...]
    u_ref_mm: float = 0.0                     # pim sertifika standart belirsizliği (ortalama)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def predict(self, d_px: float, u_px: float | None = None) -> tuple[float, float, list[str]]:
        """Dönüş: (D_mm, standart belirsizlik u_mm, uyarılar)."""
        (vaa, vab), (_, vbb) = self.cov
        d = self.a * d_px + self.b
        u2 = d_px * d_px * vaa + vbb + 2 * d_px * vab           # regresyon parametreleri
        if u_px is not None:
            u2 += (self.a * u_px) ** 2                          # bu ölçümün kenar tekrarlanabilirliği
        notes = []
        lo, hi = self.px_range
        span = hi - lo
        if d_px < lo - 0.02 * span or d_px > hi + 0.02 * span:
            notes.append(f"Ekstrapolasyon: {d_px:.1f} px kalibrasyon aralığının ({lo:.1f}–{hi:.1f} px) dışında")
        return d, math.sqrt(max(u2, 0.0)), notes

    def as_dict(self) -> dict:
        return {"a_mm_per_px": self.a, "b_mm": self.b, "cov": [list(r) for r in self.cov],
                "residual_std_mm": self.residual_std_mm, "n": self.n, "px_range": list(self.px_range),
                "ref_mm": list(self.ref_mm), "measured_px": list(self.measured_px),
                "residuals_mm": list(self.residuals_mm), "u_ref_mm": self.u_ref_mm, "warnings": list(self.warnings)}

    @classmethod
    def from_dict(cls, d: dict) -> "PinRegression":
        return cls(d["a_mm_per_px"], d["b_mm"], tuple(tuple(r) for r in d["cov"]), d["residual_std_mm"], d["n"],
                   tuple(d["px_range"]), tuple(d["ref_mm"]), tuple(d["measured_px"]), tuple(d["residuals_mm"]),
                   d.get("u_ref_mm", 0.0), tuple(d.get("warnings", ())))


def fit_pin_regression(ref_mm: list[float], measured_px: list[float], u_ref_mm: list[float] | float = 0.0,
                       min_pins: int = MIN_PINS) -> PinRegression:
    """Her pim için birden çok ölçüm verilebilir (aynı ref_mm tekrarlanır)."""
    x = np.asarray(measured_px, np.float64)
    y = np.asarray(ref_mm, np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ScaleFitError("ref_mm ve measured_px aynı uzunlukta olmalı")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) or (x <= 0).any() or (y <= 0).any():
        raise ScaleFitError("Değerler pozitif ve sonlu olmalı")
    n_distinct = len(np.unique(np.round(y, 6)))
    if n_distinct < min_pins:
        raise ScaleFitError(f"En az {min_pins} farklı çaplı pim gerekli (verilen {n_distinct})")
    ur = np.broadcast_to(np.asarray(u_ref_mm, np.float64), y.shape)
    A = np.column_stack([x, np.ones_like(x)])
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (a * x + b)
    dof = len(x) - 2
    s2 = float(res @ res / dof) if dof > 0 else 0.0
    s2 = max(s2, float(np.mean(ur ** 2)))                      # sertifika belirsizliğinden küçük olamaz
    cov = s2 * np.linalg.inv(A.T @ A)
    warns = []
    if dof <= 1:
        warns.append("Serbestlik derecesi çok düşük: daha fazla pim veya tekrar ölçümü ekleyin")
    if a <= 0:
        raise ScaleFitError("Eğim negatif/sıfır: pim ölçümleri hatalı")
    span = (float(x.min()), float(x.max()))
    rel_b = abs(b) / max(abs(a * x.mean()), 1e-9)
    if rel_b > 0.05:
        warns.append(f"Sabit terim büyük (b = {b:.3f} mm): kenar bulma yanlılığı veya pim konumu kontrol edilmeli")
    return PinRegression(float(a), float(b), ((float(cov[0, 0]), float(cov[0, 1])), (float(cov[1, 0]), float(cov[1, 1]))),
                         math.sqrt(float(res @ res / dof)) if dof > 0 else 0.0, len(x), span,
                         tuple(map(float, y)), tuple(map(float, x)), tuple(map(float, res)),
                         float(np.sqrt(np.mean(ur ** 2))), tuple(warns))
