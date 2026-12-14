"""Yan görünüşte çap profili: kablo ekseni boyunca kesit kesit çap ve değişimi.

Girdi: eksen boyunca konum (px, eksene göre) ve o konumdaki dik kesit genişliği (px). Çıktı:
* ortalama / medyan / en küçük / en büyük / standart sapma,
* doğrusal eğim (koniklik): çapın eksen boyunca değişimi (px/px → mm / 100 mm),
* yerel sapmalar: medyandan sağlam (MAD) ölçütle 3σ'dan fazla ayrılan kesitler (şişkinlik, ezik, kir),
* dalgalanma: eğim çıkarıldıktan sonra kalan tepe–çukur.

mm dönüşümü ölçek EĞİMİYLE yapılır (fark büyüklükleri); mutlak çaplar ``ScaleCalibration.convert`` ile.
Yorum notu: tek görüntü, kablonun YALNIZCA bir yöndeki genişliğini verir; ovalite değildir.
Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MIN_SECTIONS = 5
OUTLIER_K = 3.0


@dataclass(frozen=True)
class DiameterProfile:
    positions_px: tuple[float, ...]       # eksen boyunca konum (ilk kesit 0)
    diameters_px: tuple[float, ...]
    mean_px: float
    median_px: float
    min_px: float
    max_px: float
    std_px: float
    slope: float                           # d(çap)/d(konum), px/px (boyutsuz)
    u_slope: float | None
    ripple_px: float                       # eğim çıkarıldıktan sonra tepe–çukur
    outliers: tuple[int, ...]              # sağlam ölçütle aykırı kesit indeksleri
    length_px: float
    mm: dict[str, Any] = field(default_factory=dict)   # ölçek varsa mm karşılıkları
    notes: tuple[str, ...] = ()

    @property
    def n(self) -> int:
        return len(self.diameters_px)

    @property
    def range_px(self) -> float:
        return self.max_px - self.min_px

    def as_dict(self) -> dict[str, Any]:
        return {"positions_px": list(self.positions_px), "diameters_px": list(self.diameters_px),
                "mean_px": self.mean_px, "median_px": self.median_px, "min_px": self.min_px, "max_px": self.max_px,
                "std_px": self.std_px, "slope": self.slope, "u_slope": self.u_slope, "ripple_px": self.ripple_px,
                "outliers": list(self.outliers), "length_px": self.length_px, "range_px": self.range_px,
                "mm": dict(self.mm), "notes": list(self.notes)}


def _theil_sen(t: np.ndarray, d: np.ndarray, max_n: int = 400) -> float:
    """Çiftler arası eğimlerin medyanı (aykırı değerlere dayanıklı eğim)."""
    if len(t) > max_n:                      # O(n²) çift sayısını sınırla: eşit aralıklı alt örnek
        idx = np.linspace(0, len(t) - 1, max_n).astype(int)
        t, d = t[idx], d[idx]
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt != 0
    if not ok.any():
        return 0.0
    return float(np.median((d[j] - d[i])[ok] / dt[ok]))


def analyze_profile(positions_px, diameters_px, scale=None) -> DiameterProfile | None:
    """``scale``: ``calibration.scale_model.ScaleCalibration`` (yan görünüş) veya None."""
    t = np.asarray(positions_px, np.float64).reshape(-1)
    d = np.asarray(diameters_px, np.float64).reshape(-1)
    ok = np.isfinite(t) & np.isfinite(d) & (d > 0)
    t, d = t[ok], d[ok]
    if len(d) < MIN_SECTIONS:
        return None
    order = np.argsort(t)
    t, d = t[order] - t[order][0], d[order]
    med = float(np.median(d))
    # Aykırı kesitler sağlam (Theil–Sen) doğrudan sapmaya göre aranır: koniklik MAD'ı şişirip
    # gerçek bir şişkinliği gizlemesin.
    rob = d - _theil_sen(t, d) * t
    rob = rob - float(np.median(rob))
    mad = 1.4826 * float(np.median(np.abs(rob)))
    out = tuple(int(i) for i in np.flatnonzero(np.abs(rob) > OUTLIER_K * max(mad, 0.05)))
    keep = np.ones(len(d), bool)
    keep[list(out)] = False
    A = np.column_stack([t[keep], np.ones(keep.sum())])
    (a, b), *_ = np.linalg.lstsq(A, d[keep], rcond=None)
    res = d[keep] - (a * t[keep] + b)
    dof = int(keep.sum()) - 2
    u_a = None
    if dof > 0:
        s2 = float(res @ res) / dof
        cov = s2 * np.linalg.inv(A.T @ A)
        u_a = math.sqrt(max(cov[0, 0], 0.0))
    notes = []
    if out:
        notes.append(f"{len(out)} kesit medyandan {OUTLIER_K:g}σ'dan fazla sapıyor (şişkinlik, ezik, kir veya "
                     "kenar hatası); eğim hesabından çıkarıldı")
    if u_a is not None and abs(a) > 3 * u_a and abs(a) * (t[-1] - t[0]) > 0.01 * med:
        notes.append("Eksen boyunca anlamlı çap değişimi (koniklik) var: kablo eğik duruyor olabilir "
                     "(perspektif) veya gerçekten konik")
    mm: dict[str, Any] = {}
    if scale is not None and getattr(scale, "kind", None) is not None and scale.kind.value == "SIDE":
        k = scale.mm_per_px
        mm = {"range_mm": (float(d.max()) - float(d.min())) * k, "std_mm": float(np.std(d, ddof=1)) * k,
              "ripple_mm": float(np.ptp(res)) * k if len(res) else 0.0,
              # eğim boyutsuz (px/px = mm/mm); 100 mm uzunluk başına çap değişimi
              "taper_mm_per_100mm": float(a) * 100.0, "length_mm": float(t[-1] - t[0]) * k,
              "calibration_id": scale.calibration_id}
    return DiameterProfile(tuple(map(float, t)), tuple(map(float, d)), float(d.mean()), med, float(d.min()),
                           float(d.max()), float(np.std(d, ddof=1)), float(a), u_a,
                           float(np.ptp(res)) if len(res) else 0.0, out, float(t[-1] - t[0]), mm, tuple(notes))
