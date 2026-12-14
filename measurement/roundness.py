"""Dairesellik (ISO 1101 tolerans tanımı, ISO 12181 referans daireleri).

Dairesellik sapması, profili içine alan iki eş merkezli çember arasındaki en küçük radyal uzaklıktır.
Merkez seçimine göre dört referans vardır:

* **MZC** (minimum zone): iki çember arası farkı en küçük yapan merkez — ISO 1101 tanımı, varsayılan.
* **LSC** (least squares): en küçük kareler çemberi merkezi (tepe–çukur).
* **MCC** (minimum circumscribed): profili saran en küçük çember (dış çap kontrolüne uygun).
* **MIC** (maximum inscribed): profilin içine sığan en büyük çember (iç çap / delik kontrolüne uygun).

Daima MZC ≤ LSC (aynı noktalar için). Sınırlar ve dürüstlük notları:
* ISO 12181 profil filtresi (Gauss, UPR) uygulanmaz; profil ışın sayısıyla örneklenir (n ışın → en çok n/2 dalga/tur).
* Kenar noktalarındaki ölçüm gürültüsü tepe–çukur değerini büyütür; ``noise_floor_px`` bu tabanı verir.
  Sonuç bu tabanın 2 katından küçükse gerçek dairesellik sapması ölçülemeyecek kadar küçüktür.
* Görüntüde eğik bakış daireyi elipse çevirir; uç kesitte kesim yüzü dik değilse sonuç anlamsızdır
  (``diameter.shape`` bunu ayrıca işaretler).
Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MIN_POINTS = 12


@dataclass(frozen=True)
class RoundnessResult:
    mzc_px: float                   # ISO 1101 dairesellik sapması (en küçük bölge), px
    lsc_px: float                   # en küçük kareler merkezine göre tepe–çukur, px
    mcc_d_px: float                 # en küçük çevreleyen çember çapı
    mic_d_px: float                 # en büyük iç teğet çember çapı
    lsc_d_px: float                 # en küçük kareler çember çapı
    mzc_center: tuple[float, float]
    lsc_center: tuple[float, float]
    n_points: int
    noise_floor_px: float | None    # nokta gürültüsünün tek başına üreteceği beklenen tepe–çukur
    upr: int                        # dalga/tur çözünürlüğü (≈ n/2)

    @property
    def resolved(self) -> bool | None:
        """Sapma gürültü tabanının 2 katından büyük mü (gerçek biçim bozukluğu)?"""
        return None if self.noise_floor_px is None else self.mzc_px > 2.0 * self.noise_floor_px

    def as_dict(self) -> dict:
        return {"mzc_px": self.mzc_px, "lsc_px": self.lsc_px, "mcc_d_px": self.mcc_d_px, "mic_d_px": self.mic_d_px,
                "lsc_d_px": self.lsc_d_px, "mzc_center": list(self.mzc_center), "lsc_center": list(self.lsc_center),
                "n_points": self.n_points, "noise_floor_px": self.noise_floor_px, "upr": self.upr,
                "resolved": self.resolved}


def _radii(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])


def _nelder_mead(f, x0: np.ndarray, step: float, tol: float = 1e-7, max_iter: int = 600) -> np.ndarray:
    """2 boyutlu Nelder–Mead (SciPy bağımlılığı olmadan)."""
    pts = [np.asarray(x0, float), x0 + np.array([step, 0.0]), x0 + np.array([0.0, step])]
    vals = [f(p) for p in pts]
    for _ in range(max_iter):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol and np.max(np.abs(pts[-1] - pts[0])) < tol:
            break
        c = (pts[0] + pts[1]) / 2
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[1]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (q - pts[0]) for q in pts[1:]]
                vals = [vals[0]] + [f(q) for q in pts[1:]]
    return pts[int(np.argmin(vals))]


def _minimize(f, x0: np.ndarray, scale: float) -> np.ndarray:
    """Parçalı düzgün (max/min) amaç için birkaç yeniden başlatmalı Nelder–Mead."""
    best = np.asarray(x0, float)
    fb = f(best)
    for step in (0.05 * scale, 0.01 * scale, 0.002 * scale):
        x = _nelder_mead(f, best, max(step, 1e-6))
        fx = f(x)
        if fx < fb:
            best, fb = x, fx
    return best


def roundness(points, u_point_px: float | None = None) -> RoundnessResult:
    """Kenar noktalarından (N, 2) dairesellik. ``u_point_px``: tek noktanın radyal konum belirsizliği (k=1)."""
    from measurement.circle_fit import fit_circle

    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < MIN_POINTS:
        raise ValueError(f"Dairesellik için en az {MIN_POINTS} nokta gerekli ({len(p)})")
    lsc = fit_circle(p)
    c0 = np.array([lsc.cx, lsc.cy])
    r0 = _radii(p, c0)
    lsc_pv = float(r0.max() - r0.min())
    scale = max(lsc_pv, 1e-3 * lsc.r, 1e-6)

    c_mz = _minimize(lambda c: float(np.ptp(_radii(p, c))), c0, scale)
    r_mz = _radii(p, c_mz)
    mzc = float(r_mz.max() - r_mz.min())
    if mzc > lsc_pv:                       # sayısal güvenlik: tanım gereği MZC ≤ LSC
        mzc, c_mz = lsc_pv, c0
    c_cc = _minimize(lambda c: float(_radii(p, c).max()), c0, scale)
    c_ic = _minimize(lambda c: -float(_radii(p, c).min()), c0, scale)
    mcc = 2.0 * float(_radii(p, c_cc).max())
    mic = 2.0 * float(_radii(p, c_ic).min())
    n = len(p)
    floor = None
    if u_point_px is not None and u_point_px > 0:
        # n bağımsız Gauss gürültüsünün beklenen tepe–çukur genişliği ≈ 2·σ·√(2·ln n)
        floor = 2.0 * u_point_px * math.sqrt(2.0 * math.log(n))
    return RoundnessResult(mzc, lsc_pv, mcc, mic, 2.0 * lsc.r, (float(c_mz[0]), float(c_mz[1])),
                           (float(c0[0]), float(c0[1])), n, floor, n // 2)
