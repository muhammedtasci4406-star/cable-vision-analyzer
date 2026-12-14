"""Çember uydurma çekirdeği (CVA 1.0 ölçüm çekirdeği).

Yöntemler:

* ``fit_circle_kasa``     — cebirsel en küçük kareler (Kåsa). Hızlı ve kapalı biçimli, fakat cebirsel hatayı
  küçültür: gürültüde ve yalnızca bir yay göründüğünde yarıçapı **sistematik olarak küçük** bulur.
  Önceki sürümlerin kullandığı yöntemdir; karşılaştırma ve başlangıç değeri için korunur.
* ``fit_circle_taubin``   — cebirsel, Taubin normalizasyonu; Kåsa'nın yay yanlılığını büyük ölçüde giderir.
  Geometrik uydurmaya başlangıç değeri olarak kullanılır.
* ``fit_circle_geometric``— **geometrik** (gerçek) en küçük kareler: Σ(‖pᵢ − c‖ − r)² en küçüklenir
  (Levenberg–Marquardt). Parametre kovaryansı s²·(JᵀJ)⁻¹ ile merkez ve yarıçap belirsizliği verilir.
* ``fit_circle_ransac``   — aykırı noktaları (komşu damar, toz, yansıma) RANSAC ile ayıklar, iç noktalara
  geometrik uydurma yapar.
* ``fit_circle``          — önerilen tek giriş: Taubin → (gerekirse RANSAC) → geometrik LM.

Belirsizlik notu: verilen u değerleri yalnızca **uydurma** (A tipi, kenar noktası saçılması) belirsizliğidir.
Kalibrasyon, mercek, konumlandırma gibi bileşenler ayrıca belirsizlik bütçesine eklenmelidir (calibration.budget).
Qt içe aktarmaz; yalnızca NumPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MIN_POINTS = 5


class CircleFitError(ValueError):
    """Çember uydurulamadı (yetersiz / dejenere nokta)."""


@dataclass(frozen=True)
class CircleFit:
    cx: float
    cy: float
    r: float
    method: str
    n_used: int
    n_total: int
    rms: float                                  # geometrik artık RMS (px)
    u_cx: float | None = None                   # standart belirsizlik (k=1), uydurma kaynaklı
    u_cy: float | None = None
    u_r: float | None = None
    iterations: int = 0
    inliers: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def diameter(self) -> float:
        return 2.0 * self.r

    @property
    def u_diameter(self) -> float | None:
        return None if self.u_r is None else 2.0 * self.u_r

    def as_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "r": self.r, "method": self.method, "n_used": self.n_used,
                "n_total": self.n_total, "rms": self.rms, "u_cx": self.u_cx, "u_cy": self.u_cy, "u_r": self.u_r,
                "iterations": self.iterations}


def _as_points(points) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 3:
        raise CircleFitError(f"Çember için en az 3 nokta gerekir ({len(p)} geçerli nokta)")
    return p


def _residuals(p: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    return np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r


def fit_circle_kasa(points) -> CircleFit:
    p = _as_points(points)
    a = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    b = -(p[:, 0] ** 2 + p[:, 1] ** 2)
    (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = -d / 2.0, -e / 2.0
    r2 = cx * cx + cy * cy - f
    if not np.isfinite(r2) or r2 <= 0:
        raise CircleFitError("Kåsa uydurması dejenere (noktalar doğrusal olabilir)")
    r = math.sqrt(r2)
    res = _residuals(p, cx, cy, r)
    return CircleFit(float(cx), float(cy), float(r), "KASA", len(p), len(p), float(np.sqrt(np.mean(res ** 2))))


def fit_circle_taubin(points) -> CircleFit:
    """Taubin (1991) cebirsel uydurma; N. Chernov'un SVD'li uygulamasını izler."""
    p = _as_points(points)
    mean = p.mean(axis=0)
    x, y = p[:, 0] - mean[0], p[:, 1] - mean[1]
    z = x * x + y * y
    zmean = z.mean()
    if zmean <= 0:
        raise CircleFitError("Noktalar çakışık")
    z0 = (z - zmean) / (2.0 * math.sqrt(zmean))
    zxy = np.column_stack([z0, x, y])
    _, _, vt = np.linalg.svd(zxy, full_matrices=False)
    a = vt[2, :]
    a0 = a[0] / (2.0 * math.sqrt(zmean))
    if abs(a0) < 1e-15:
        raise CircleFitError("Taubin uydurması dejenere (noktalar doğrusal olabilir)")
    a_full = np.array([a0, a[1], a[2], -zmean * a0])
    cx = -a_full[1] / a_full[0] / 2.0 + mean[0]
    cy = -a_full[2] / a_full[0] / 2.0 + mean[1]
    r = math.sqrt(a_full[1] ** 2 + a_full[2] ** 2 - 4 * a_full[0] * a_full[3]) / abs(a_full[0]) / 2.0
    res = _residuals(p, cx, cy, r)
    return CircleFit(float(cx), float(cy), float(r), "TAUBIN", len(p), len(p), float(np.sqrt(np.mean(res ** 2))))


def fit_circle_geometric(points, init: tuple[float, float, float] | None = None, max_iter: int = 100,
                         tol: float = 1e-10) -> CircleFit:
    """Levenberg–Marquardt ile geometrik çember uydurma ve parametre belirsizliği."""
    p = _as_points(points)
    n = len(p)
    if init is None:
        t = fit_circle_taubin(p)
        init = (t.cx, t.cy, t.r)
    cx, cy, r = (float(v) for v in init)
    lam = 1e-3
    res = _residuals(p, cx, cy, r)
    cost = float(res @ res)
    it = 0
    for it in range(1, max_iter + 1):
        dx, dy = p[:, 0] - cx, p[:, 1] - cy
        d = np.hypot(dx, dy)
        d = np.where(d < 1e-12, 1e-12, d)
        jac = np.column_stack([-dx / d, -dy / d, -np.ones(n)])
        g = jac.T @ res
        h = jac.T @ jac
        improved = False
        for _ in range(20):
            step = np.linalg.solve(h + lam * np.diag(np.diag(h) + 1e-12), -g)
            ncx, ncy, nr = cx + step[0], cy + step[1], r + step[2]
            nres = _residuals(p, ncx, ncy, nr)
            ncost = float(nres @ nres)
            if ncost <= cost:
                improved = True
                break
            lam *= 10.0
        if not improved:
            break
        rel = abs(cost - ncost) / max(cost, 1e-300)
        cx, cy, r, res, cost = ncx, ncy, nr, nres, ncost
        lam = max(lam / 10.0, 1e-12)
        if rel < tol or float(np.max(np.abs(step))) < 1e-10:
            break
    if r <= 0 or not np.isfinite([cx, cy, r]).all():
        raise CircleFitError("Geometrik uydurma yakınsamadı")
    rms = float(np.sqrt(cost / n))
    u = (None, None, None)
    if n > 3:
        dx, dy = p[:, 0] - cx, p[:, 1] - cy
        d = np.maximum(np.hypot(dx, dy), 1e-12)
        jac = np.column_stack([-dx / d, -dy / d, -np.ones(n)])
        s2 = cost / (n - 3)
        try:
            cov = s2 * np.linalg.inv(jac.T @ jac)
            u = tuple(float(math.sqrt(max(v, 0.0))) for v in np.diag(cov))
        except np.linalg.LinAlgError:
            pass
    return CircleFit(float(cx), float(cy), float(abs(r)), "GEOMETRIC_LM", n, n, rms, u[0], u[1], u[2], it)


def _circle_from_3(p: np.ndarray) -> tuple[float, float, float] | None:
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return ux, uy, math.hypot(x1 - ux, y1 - uy)


def fit_circle_ransac(points, threshold_px: float = 1.0, iterations: int = 300, seed: int = 0,
                      min_inlier_fraction: float = 0.5) -> CircleFit:
    """RANSAC ile aykırı nokta ayıklama + iç noktalara geometrik uydurma (deterministik tohum)."""
    p = _as_points(points)
    n = len(p)
    if n < MIN_POINTS:
        raise CircleFitError(f"RANSAC için en az {MIN_POINTS} nokta gerekir ({n})")
    rng = np.random.default_rng(seed)
    best_mask, best_count, best_rms = None, 0, math.inf
    for _ in range(iterations):
        c = _circle_from_3(p[rng.choice(n, 3, replace=False)])
        if c is None:
            continue
        res = np.abs(_residuals(p, *c))
        mask = res < threshold_px
        cnt = int(mask.sum())
        if cnt < 3:
            continue
        rms = float(np.sqrt(np.mean(res[mask] ** 2)))
        if cnt > best_count or (cnt == best_count and rms < best_rms):
            best_mask, best_count, best_rms = mask, cnt, rms
    if best_mask is None or best_count < max(MIN_POINTS, min_inlier_fraction * n):
        raise CircleFitError(f"RANSAC yeterli iç nokta bulamadı ({best_count}/{n})")
    fit = fit_circle_geometric(p[best_mask])
    # son iç nokta kümesini geometrik çembere göre yeniden belirle ve bir kez daha uydur
    mask = np.abs(_residuals(p, fit.cx, fit.cy, fit.r)) < threshold_px
    if mask.sum() >= MIN_POINTS:
        fit = fit_circle_geometric(p[mask], init=(fit.cx, fit.cy, fit.r))
    return CircleFit(fit.cx, fit.cy, fit.r, "RANSAC+GEOMETRIC_LM", int(mask.sum()), n, fit.rms,
                     fit.u_cx, fit.u_cy, fit.u_r, fit.iterations, inliers=mask)


def fit_circle(points, outlier_threshold_px: float | None = None, seed: int = 0) -> CircleFit:
    """Önerilen uydurma. ``outlier_threshold_px`` verilirse veya Taubin artıkları ağır kuyruklıysa RANSAC kullanılır.

    Ağır kuyruk ölçütü: en büyük |artık| > 4 × (1.4826·MAD) ve > 1 px.
    """
    p = _as_points(points)
    t = fit_circle_taubin(p)
    res = np.abs(_residuals(p, t.cx, t.cy, t.r))
    mad = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-9
    heavy = float(res.max()) > max(4.0 * mad, 1.0)
    if outlier_threshold_px is not None or (heavy and len(p) >= MIN_POINTS):
        thr = outlier_threshold_px if outlier_threshold_px is not None else max(3.0 * mad, 0.5)
        try:
            return fit_circle_ransac(p, threshold_px=thr, seed=seed)
        except CircleFitError:
            pass   # aykırı ayıklama başarısız: tüm noktalarla geometrik uydurmaya düş (sonuç rms ile görünür)
    return fit_circle_geometric(p, init=(t.cx, t.cy, t.r))
