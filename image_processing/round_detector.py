"""Yuvarlak nesne (uç kesit, halka, yüzük, pim) tespiti ve alt-piksel çap ölçümü.

Neden ayrı bir modül: ilk sürüm Otsu eşiklemeyle "düzgün renkli dolu disk"
varsayıyordu. Gerçek bir metal halkada (yüzük) parlak taraf zeminle aynı
gri seviyede, gölgeli taraf ise koyu kalır; eşikleme yalnızca C biçimli bir
parça bulur (dairesellik 0,18) ve nesne kaçırılır. Bu modül **kenar
tabanlıdır** ve parlaklık kutbundan bağımsızdır.

Aşamalar
--------
1. **Aday üretimi** (küçültülmüş görüntüde, hızlı):
   * Hough çemberi (HOUGH_GRADIENT_ALT ve klasik HOUGH_GRADIENT),
   * Canny kenar konturlarına elips uydurma,
   * Otsu bileşenleri (dolu, düzgün kontrastlı kesitler için),
   * isteğe bağlı öğrenilmiş dedektör kutuları (``ai.learned_detector``).
2. **Doğrulama ve ölçüm** (tam çözünürlükte): aday merkezinden 120 ışın
   boyunca gradyan büyüklüğü profili; tepe noktaları parabol ile alt-piksel
   konumlanır. Tüm ışınlardaki tepe yarıçaplarının histogramından **dış** ve
   (varsa) **iç** kenar kümeleri bulunur. Kenar noktalarına elips uydurulur,
   aykırı noktalar 3·MAD ile ayıklanır.
3. **Birleştirme:** aynı merkezli adaylar tek nesneye (halka: dış + iç çap)
   indirgenir.

Çap tanımı: perspektif altında daire elips olarak görünür; elipsin **büyük
ekseni** dairenin gerçek çapına karşılık gelir (zayıf perspektif varsayımı).
Eğiklik açısı ≈ arccos(küçük/büyük) olarak raporlanır.

Gradyan tepe konumu, simetrik bulanık bir basamak kenarında %50 geçişine
denk gelir; bu yüzden ölçüm kutup (parlak/koyu) bağımsızdır.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable

import cv2
import numpy as np

from core.status import MeasurementStatus
from core.types import UNIT_PX, MeasuredValue

DETECT_MAX_SIDE = 800       # aday üretimi için küçültme
N_RAYS = 120
RAY_STEP = 0.5              # px
MIN_RADIUS_PX = 6.0         # tam çözünürlükte
MIN_SUPPORT = 0.55          # kenar bulunan ışın oranı (nesne kabulü)
OK_SUPPORT = 0.75
MIN_RELIABLE_D_PX = 100.0    # bunun altında kenarı kesintili (gölgeli/parlak) halkada hata 4–9 px'e çıkabiliyor
COVERAGE_K = 2.0


@dataclass(frozen=True)
class Candidate:
    cx: float
    cy: float
    r: float
    source: str        # HOUGH, KONTUR, ESIK, AI, TAKIP
    score: float = 0.0


@dataclass(frozen=True)
class EdgeFit:
    center: tuple[float, float]
    major: float          # eksen uzunlukları (çap, px)
    minor: float
    angle_deg: float
    points: tuple[tuple[float, float], ...]
    support: float        # 0..1
    residual_std: float   # px
    mean_strength: float  # ortalama gradyan büyüklüğü
    axes: tuple[float, float] = (0.0, 0.0)  # cv2.fitEllipse sırasıyla (döndürülmüş x, y) çaplar
    u_point_px: float | None = None         # v0.19: tek kenar noktası konum belirsizliği (ESF çekirdeği, k=1)


@dataclass(frozen=True)
class RoundObject:
    object_id: int
    outer: EdgeFit
    inner: EdgeFit | None
    outer_d: MeasuredValue
    inner_d: MeasuredValue
    status: MeasurementStatus
    sources: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    ai_score: float | None = None      # AI doğrulayıcının sınıflandırma skoru (ölçüm belirsizliği DEĞİL)

    @property
    def center(self) -> tuple[float, float]:
        return self.outer.center

    @property
    def radius(self) -> float:
        return self.outer.major / 2

    @property
    def is_ring(self) -> bool:
        return self.inner is not None

    @property
    def tilt_deg(self) -> float:
        ratio = min(1.0, self.outer.minor / self.outer.major) if self.outer.major > 0 else 1.0
        return math.degrees(math.acos(ratio))

    def as_dict(self) -> dict:
        def fit(f: EdgeFit | None):
            if f is None:
                return None
            return {"center": list(f.center), "major_px": f.major, "minor_px": f.minor,
                    "angle_deg": f.angle_deg, "support": f.support, "residual_std_px": f.residual_std,
                    "n_points": len(f.points)}
        return {"id": self.object_id, "status": self.status.value, "sources": list(self.sources),
                "outer": fit(self.outer), "inner": fit(self.inner),
                "outer_d_px": self.outer_d.value, "inner_d_px": self.inner_d.value,
                "inner_status": self.inner_d.status.value, "tilt_deg": self.tilt_deg,
                "ai_score": self.ai_score,
                "warnings": list(self.warnings)}


# --------------------------------------------------------------------------
# 1. Aday üretimi
# --------------------------------------------------------------------------


def _prep(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)
    g = cv2.medianBlur(g, 5)
    return cv2.GaussianBlur(g, (0, 0), 1.2)


def _hough(g: np.ndarray, rmin: float, rmax: float) -> list[Candidate]:
    out: list[Candidate] = []
    rmin_i, rmax_i = max(3, int(rmin)), max(int(rmin) + 2, int(rmax))
    try:
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(4, rmin_i),
                             param1=120, param2=0.6, minRadius=rmin_i, maxRadius=rmax_i)
        if c is not None:
            out += [Candidate(float(x), float(y), float(r), "HOUGH", 1.0) for x, y, r in c[0][:15]]
    except cv2.error:
        pass
    try:
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(4, rmin_i),
                             param1=80, param2=28, minRadius=rmin_i, maxRadius=rmax_i)
        if c is not None:
            out += [Candidate(float(x), float(y), float(r), "HOUGH", 0.8) for x, y, r in c[0][:15]]
    except cv2.error:
        pass
    return out


def _auto_canny(g: np.ndarray) -> np.ndarray:
    v = float(np.median(g))
    lo, hi = int(max(0, 0.5 * v)), int(min(255, 1.2 * v))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    # Düşük kontrastlı sahnede eşikleri gradyan dağılımına göre ayarla
    p90 = float(np.percentile(mag, 90))
    hi = int(min(hi, max(20, p90)))
    lo = int(max(5, 0.4 * hi))
    return cv2.Canny(g, lo, hi)


def _contours(g: np.ndarray, rmin: float, rmax: float) -> list[Candidate]:
    edges = _auto_canny(g)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        if len(c) < 20:
            continue
        (cx, cy), (a, b), _ = cv2.fitEllipse(c)
        r = max(a, b) / 2
        if not (rmin <= r <= rmax) or min(a, b) < 0.55 * max(a, b):
            continue
        # kontur noktalarının elipse yakınlığı
        pts = c.reshape(-1, 2).astype(np.float32)
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        frac = float(np.mean(np.abs(d - (a + b) / 4) < max(2.5, 0.08 * r)))
        if frac >= 0.6:
            out.append(Candidate(cx, cy, r, "KONTUR", frac))
    return out


def _otsu(g: np.ndarray, rmin: float, rmax: float) -> list[Candidate]:
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = []
    for img in (b, cv2.bitwise_not(b)):
        cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            area = cv2.contourArea(c)
            per = cv2.arcLength(c, True)
            if per <= 0 or len(c) < 5:
                continue
            circ = 4 * math.pi * area / per**2
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if circ > 0.7 and rmin <= r <= rmax:
                out.append(Candidate(cx, cy, r, "ESIK", circ))
    return out


def generate_candidates(gray: np.ndarray, extra: list[Candidate] | None = None,
                        max_candidates: int = 14) -> list[Candidate]:
    """Küçültülmüş görüntüde aday çemberler (tam çözünürlük koordinatlarında döner)."""
    h, w = gray.shape
    s = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
    g = _prep(small)
    rmin = max(4.0, MIN_RADIUS_PX * s)
    rmax = 0.5 * min(small.shape)
    cands = _hough(g, rmin, rmax) + _contours(g, rmin, rmax) + _otsu(g, rmin, rmax)
    cands = [Candidate(c.cx / s, c.cy / s, c.r / s, c.source, c.score) for c in cands]
    cands += extra or []
    # Yakın adayları birleştir (aynı merkez ve benzer yarıçap)
    merged: list[tuple[Candidate, set[str], int]] = []
    for c in sorted(cands, key=lambda c: -c.score):
        for i, (m, srcs, n) in enumerate(merged):
            if math.hypot(c.cx - m.cx, c.cy - m.cy) < 0.2 * max(c.r, m.r) and \
                    abs(c.r - m.r) < 0.2 * max(c.r, m.r):
                merged[i] = (m, srcs | {c.source}, n + 1)
                break
        else:
            merged.append((c, {c.source}, 1))
    # Birden fazla yöntemin bulduğu adaylar önce
    merged.sort(key=lambda t: (-len(t[1]), -t[2], -t[0].score))
    return [Candidate(m.cx, m.cy, m.r, "+".join(sorted(srcs)), m.score) for m, srcs, _ in merged[:max_candidates]]


# --------------------------------------------------------------------------
# 2. Işınsal gradyan ile doğrulama ve alt-piksel ölçüm
# --------------------------------------------------------------------------


def _ray_peaks(grad_mag: np.ndarray, cand: Candidate, r_lo: float, r_hi: float, min_peak: float = 4.0,
               noise_q: float = 50.0):
    """Her ışın için anlamlı gradyan tepeleri: (açı indeksi, yarıçap, büyüklük) listesi."""
    radii = np.arange(r_lo, r_hi, RAY_STEP, dtype=np.float32)
    th = np.linspace(0, 2 * math.pi, N_RAYS, endpoint=False).astype(np.float32)
    mx = (cand.cx + np.outer(np.cos(th), radii)).astype(np.float32)
    my = (cand.cy + np.outer(np.sin(th), radii)).astype(np.float32)
    prof = cv2.remap(grad_mag, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Gürültü düzeyi: profil dağılımının ``noise_q`` yüzdeliği. Bulanık görüntüde kenar profilin büyük kısmını
    # kapladığında medyan kenarın kendisine çıkar; damar analizi bu yüzden 25. yüzdeliği kullanır.
    noise = float(np.percentile(prof, noise_q)) + 1e-3
    thr = max(min_peak, 3.0 * noise)
    # v0.7: vektörel tepe bulma (eskiden ışın başına Python döngüsü; GIL'i uzun süre tutuyordu)
    if prof.shape[1] < 3:
        return [], th
    a, b, c = prof[:, :-2], prof[:, 1:-1], prof[:, 2:]
    kk, ii = np.nonzero((b > a) & (b >= c) & (b > thr))
    if len(kk) == 0:
        return [], th
    pa, pb, pc = a[kk, ii].astype(np.float64), b[kk, ii].astype(np.float64), c[kk, ii].astype(np.float64)
    den = pa - 2 * pb + pc
    off = np.clip(np.where(den != 0, 0.5 * (pa - pc) / np.where(den != 0, den, 1.0), 0.0), -0.5, 0.5)
    rr = radii[ii + 1].astype(np.float64) + off * RAY_STEP
    peaks = list(zip(kk.tolist(), rr.tolist(), pb.tolist()))
    return peaks, th


def _peaks_xy(peaks, th, cand: Candidate):
    k = np.array([p[0] for p in peaks], dtype=np.int32)
    r = np.array([p[1] for p in peaks], dtype=np.float64)
    m = np.array([p[2] for p in peaks], dtype=np.float64)
    x = cand.cx + r * np.cos(th[k])
    y = cand.cy + r * np.sin(th[k])
    return np.column_stack([x, y]), k, m


def _circle_from_3(p: np.ndarray):
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return ux, uy, math.hypot(x1 - ux, y1 - uy)


def _kasa(p: np.ndarray):
    a = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    b = -(p[:, 0] ** 2 + p[:, 1] ** 2)
    (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = -d / 2, -e / 2
    return cx, cy, math.sqrt(max(cx * cx + cy * cy - f, 0.0))


def _ellipse_residual(xy: np.ndarray, ell) -> np.ndarray:
    """Noktaların elipse yaklaşık radyal uzaklığı (px, işaretli)."""
    (ex, ey), (a, b), ang = ell
    t = math.radians(ang)
    dx, dy = xy[:, 0] - ex, xy[:, 1] - ey
    xr = dx * math.cos(t) + dy * math.sin(t)
    yr = -dx * math.sin(t) + dy * math.cos(t)
    rho = np.sqrt((xr / (a / 2)) ** 2 + (yr / (b / 2)) ** 2)
    return (rho - 1) * (a + b) / 4


def _grow_ellipse(xy, active, m, rel_tol: float = 0.025, iters: int = 4):
    """Çember iç noktalarından başlayıp elips modeline göre iç noktaları büyütür
    (dik olmayan bakışta kenar çemberden sapar)."""
    ell = None
    for _ in range(iters):
        if m.sum() < 6:
            return None, m
        ell = cv2.fitEllipse(xy[m].astype(np.float32))
        (_, _), (a, b), _ = ell
        if a <= 0 or b <= 0 or min(a, b) < 0.5 * max(a, b):
            return None, m
        tol = max(1.0, rel_tol * (a + b) / 4)
        new_m = active & (np.abs(_ellipse_residual(xy, ell)) < tol)
        if np.array_equal(new_m, m):
            break
        m = new_m
    return ell, m


def _ray_score(inl: np.ndarray, rays: np.ndarray, mag: np.ndarray) -> tuple[float, int]:
    """Her ışından en güçlü tek tepe sayılır: (toplam güç, ışın sayısı)."""
    if not inl.any():
        return 0.0, 0
    best = np.zeros(N_RAYS)
    np.maximum.at(best, rays[inl], mag[inl])
    return float(best.sum()), int((best > 0).sum())


def _ransac_circles(xy, rays, mag, cand: Candidate, rng: np.random.Generator,
                    max_circles: int = 4, iters: int = 300):
    """Ağırlıklı RANSAC ile tepe noktalarındaki çemberler (dış kenar, iç kenar, gölge...).

    Tolerans yarıçapın %4,5'i: dik olmayan bakışta (elips oranı ≥ 0,9) kenar
    çemberden bu kadar sapabilir; kesin şekil sonra elips uydurmayla bulunur.
    """
    circles = []
    active = np.ones(len(xy), bool)
    rel_tol = 0.045
    for _ in range(max_circles):
        idx = np.flatnonzero(active)
        if len(idx) < 12:
            break
        picks = idx[rng.integers(0, len(idx), size=(iters, 3))]   # v0.7: vektörel örnekleme
        p = xy[picks]                                   # (iters, 3, 2)
        x1, y1 = p[:, 0, 0], p[:, 0, 1]
        x2, y2 = p[:, 1, 0], p[:, 1, 1]
        x3, y3 = p[:, 2, 0], p[:, 2, 1]
        d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        ok = np.abs(d) > 1e-6
        d = np.where(ok, d, 1.0)
        s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
        ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
        uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
        r = np.hypot(x1 - ux, y1 - uy)
        ok &= (r >= 0.15 * cand.r) & (r <= 1.6 * cand.r) & (np.hypot(ux - cand.cx, uy - cand.cy) <= 0.5 * cand.r)
        ok &= (picks[:, 0] != picks[:, 1]) & (picks[:, 1] != picks[:, 2]) & (picks[:, 0] != picks[:, 2])
        ok &= (rays[picks[:, 0]] != rays[picks[:, 1]]) & (rays[picks[:, 1]] != rays[picks[:, 2]]) \
            & (rays[picks[:, 0]] != rays[picks[:, 2]])
        if not ok.any():
            break
        ux, uy, r = ux[ok], uy[ok], r[ok]
        dist = np.hypot(xy[None, :, 0] - ux[:, None], xy[None, :, 1] - uy[:, None])
        inl = (np.abs(dist - r[:, None]) < np.maximum(1.0, rel_tol * r)[:, None]) & active[None, :]
        # skor: her ışından en güçlü tek tepe
        score = np.zeros(len(r))
        top = np.argsort(-inl.sum(axis=1))[:40]        # en çok iç noktalı 40 hipotez
        jj, pp = np.nonzero(inl[top])
        if len(jj):
            best = np.zeros((len(top), N_RAYS))
            np.maximum.at(best, (jj, rays[pp]), mag[pp])
            score[top] = best.sum(axis=1)
        j = int(np.argmax(score))
        cx, cy, rr = float(ux[j]), float(uy[j]), float(r[j])
        for _ in range(2):  # en küçük kareler ile iyileştir
            m = active & (np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - rr) < max(1.0, rel_tol * rr))
            if m.sum() < 8:
                break
            cx, cy, rr = _kasa(xy[m])
        m = active & (np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - rr) < max(1.0, rel_tol * rr))
        ell, m2 = _grow_ellipse(xy, active, m)
        if ell is not None:
            m = m2
            (cx, cy), (a, b), _ = ell
            rr = (a + b) / 4
        sc, nr = _ray_score(m, rays, mag)
        if nr < 0.35 * N_RAYS:
            active &= ~m
            if not active.any():
                break
            continue
        circles.append({"cx": cx, "cy": cy, "r": rr, "support": nr / N_RAYS, "strength": sc / max(nr, 1),
                        "ellipse": ell})
        active &= ~m
    return circles


def _fit_edge_near(xy, rays, mag, circle) -> EdgeFit | None:
    """Çembere yakın tepe noktalarından (ışın başına en yakın olan) elips uydurur."""
    ux, uy, r = circle["cx"], circle["cy"], circle["r"]
    if circle.get("ellipse") is not None:
        tol = max(1.5, 0.04 * r)
        dev = np.abs(_ellipse_residual(xy, circle["ellipse"]))
    else:
        tol = max(1.5, 0.07 * r)
        dev = np.abs(np.hypot(xy[:, 0] - ux, xy[:, 1] - uy) - r)
    best: dict[int, int] = {}
    for i in np.flatnonzero(dev < tol):
        k = int(rays[i])
        if k not in best or dev[i] < dev[best[k]]:
            best[k] = i
    if len(best) < 0.3 * N_RAYS:
        return None
    sel = np.array(list(best.values()))
    pts = xy[sel].astype(np.float32)
    strength = mag[sel]
    keep = np.ones(len(pts), bool)
    ell = None
    res = np.zeros(len(pts))
    for _ in range(4):
        if keep.sum() < 8:
            return None
        ell = cv2.fitEllipse(pts[keep])
        (ex, ey), (a, b), ang = ell
        if a <= 0 or b <= 0:
            return None
        t = np.deg2rad(ang)
        dx, dy = pts[:, 0] - ex, pts[:, 1] - ey
        xr = dx * math.cos(t) + dy * math.sin(t)
        yr = -dx * math.sin(t) + dy * math.cos(t)
        rho = np.sqrt((xr / (a / 2)) ** 2 + (yr / (b / 2)) ** 2)
        res = (rho - 1) * (a + b) / 4
        med = np.median(res[keep])
        mad = 1.4826 * np.median(np.abs(res[keep] - med)) + 1e-6
        new_keep = np.abs(res - med) <= max(3 * mad, 0.75)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    (ex, ey), (a, b), ang = ell
    return EdgeFit(
        center=(float(ex), float(ey)), major=float(max(a, b)), minor=float(min(a, b)),
        angle_deg=float(ang), points=tuple(map(tuple, pts[keep].tolist())),
        support=float(keep.sum() / N_RAYS), residual_std=float(np.std(res[keep])),
        mean_strength=float(np.mean(strength[keep])), axes=(float(a), float(b)),
    )


def measure_candidate(grad_mag: np.ndarray, cand: Candidate, object_id: int = 0,
                      search: tuple[float, float] = (0.25, 1.45), seed: int = 0,
                      min_peak: float = 4.0, noise_q: float = 50.0, weak_outer: bool = False) -> RoundObject | None:
    """``min_peak``: anlamlı gradyan tepesinin alt sınırı. Odağı tam olmayan webcam görüntüsünde
    (kenar genişliği 8–13 px) kenar gradyanı 3–6 düzeyine iner; uç kesit damar analizi 2,0 kullanır."""
    h, w = grad_mag.shape
    r_hi = min(cand.r * search[1] + 4, 1.5 * max(h, w))
    peaks, th = _ray_peaks(grad_mag, cand, max(2.0, cand.r * search[0]), r_hi, min_peak, noise_q)
    if len(peaks) < 12:
        return None
    xy, rays, mag = _peaks_xy(peaks, th, cand)
    circles = _ransac_circles(xy, rays, mag, cand, np.random.default_rng(seed))
    circles = [c for c in circles if c["support"] >= 0.45]
    if not circles:
        return None
    # Birincil çember: destek × kenar gücü en yüksek olan
    primary = max(circles, key=lambda c: c["support"] * c["strength"])
    # Eş merkezli çemberler. v0.10: güçlü bir iç kenarın (boru/hortum deliği: koyu delik, açık kılıf)
    # DIŞINDA kalan, zayıf ama TAM çevrili bir çember de dış kenar sayılır. Simülasyon, düşük kontrastlı
    # kılıf + koyu delikte iç çapın dış çap sanıldığını gösterdi (zayıf dış kenar 0,5 eşiğinde atılıyordu).
    def _concentric(c):
        if math.hypot(c["cx"] - primary["cx"], c["cy"] - primary["cy"]) >= 0.08 * max(c["r"], primary["r"]):
            return False
        if c["strength"] >= 0.5 * primary["strength"]:
            return True
        if not weak_outer:          # damar ölçümünde kapalı: komşu damar/kılıf dış çember sanılmasın
            return False
        if not (c["r"] > 1.1 * primary["r"] and c["strength"] >= 0.12 * primary["strength"]):
            return False
        # tam çevrili kenar ya da adayı üreten yöntemin (kontur/Hough) de gördüğü kapalı sınır
        return c["support"] >= 0.85 or (c["support"] >= 0.5 and abs(c["r"] - cand.r) < 0.1 * cand.r)
    conc = [c for c in circles if _concentric(c)]
    outer_c = max((c for c in conc if c["support"] >= MIN_SUPPORT), key=lambda c: c["r"], default=None)
    if outer_c is None:
        return None
    outer = _fit_edge_near(xy, rays, mag, outer_c)
    if outer is None or outer.support < MIN_SUPPORT or outer.major / 2 < MIN_RADIUS_PX:
        return None
    inner = None
    inner_cs = [c for c in conc if 0.2 * outer_c["r"] < c["r"] < 0.95 * outer_c["r"]]
    if inner_cs:
        ic = max(inner_cs, key=lambda c: c["r"] * c["support"])
        inner = _fit_edge_near(xy, rays, mag, ic)
        if inner is not None and inner.support < 0.45:
            inner = None
    return _make_object(object_id, outer, inner, (cand.source,))


def _make_object(object_id: int, outer: EdgeFit, inner: EdgeFit | None, sources) -> RoundObject:
    warnings = []
    status = MeasurementStatus.OK
    ratio = outer.minor / outer.major if outer.major else 1.0
    if outer.support < OK_SUPPORT:
        status = MeasurementStatus.LOW_CONFIDENCE
        warnings.append(f"Kenarın yalnızca %{outer.support * 100:.0f}'i bulundu (parlama/gölge olabilir)")
    if outer.major < MIN_RELIABLE_D_PX and outer.support < 0.9:
        status = MeasurementStatus.LOW_CONFIDENCE
        warnings.append(f"Nesne görüntüde küçük ({outer.major:.0f} px < {MIN_RELIABLE_D_PX:.0f} px): "
                        "kamerayı yaklaştırın; bu boyutta gölge/ince halka kenarı birkaç px hata verebilir")
    if ratio < 0.93:
        status = MeasurementStatus.LOW_CONFIDENCE
        warnings.append(f"Nesne eliptik görünüyor (oran {ratio:.2f}, eğiklik ≈ "
                        f"{math.degrees(math.acos(min(1, ratio))):.0f}°): kamerayı nesneye dik tutun; "
                        "çap olarak büyük eksen raporlandı")
    n = len(outer.points)
    u = outer.residual_std * 2 / math.sqrt(n) if n > 1 else None
    note = "Belirsizlik yalnızca kenar uydurma istatistiğidir; kenar yanlılığı ve ölçek dahil değildir."
    outer_d = MeasuredValue(outer.major, UNIT_PX, status, "isinsal_gradyan_elips_buyuk_eksen",
                            std_uncertainty=u, expanded_uncertainty=(COVERAGE_K * u if u is not None else None),
                            coverage_factor=(COVERAGE_K if u is not None else None), n_samples=n, notes=(note,))
    if inner is not None:
        ni = len(inner.points)
        ui = inner.residual_std * 2 / math.sqrt(ni) if ni > 1 else None
        ist = MeasurementStatus.OK if inner.support >= OK_SUPPORT and status is MeasurementStatus.OK \
            else MeasurementStatus.LOW_CONFIDENCE
        inner_d = MeasuredValue(inner.major, UNIT_PX, ist, "isinsal_gradyan_elips_buyuk_eksen",
                                std_uncertainty=ui, expanded_uncertainty=(COVERAGE_K * ui if ui is not None else None),
                                coverage_factor=(COVERAGE_K if ui is not None else None), n_samples=ni,
                                notes=(note,))
    else:
        inner_d = MeasuredValue.not_measured(MeasurementStatus.NOT_VISIBLE, "isinsal_gradyan", unit=UNIT_PX,
                                             note="İç sınır görüntüde bulunamadı (dolu kesit olabilir)")
    return RoundObject(object_id, outer, inner, outer_d, inner_d, status, tuple(sources), tuple(warnings))


def gradient_magnitude(gray: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return cv2.magnitude(gx, gy)


def object_score(o: RoundObject) -> float:
    """Nesne güven skoru (sıralama için; olasılık değildir).

    Halkada eş merkezli iç kenarın bulunması güçlü bir kanıttır: dış kenarın
    bir yarısıyla iç kenarın diğer yarısından geçen kaydırılmış "karışık"
    çemberlerin eş merkezli bir eşi olamaz.
    """
    s = o.outer.support * o.outer.mean_strength / (1.0 + o.outer.residual_std)
    if o.inner is not None:
        s *= 1.0 + o.inner.support
    if o.ai_score is not None:
        s *= 0.25 + o.ai_score
    return s


def _suppress(objects: list[RoundObject]) -> list[RoundObject]:
    """Aynı nesnenin tekrarlarını ve halkanın iç kenarını ayrı nesne sayan sonuçları ele."""
    # Büyük nesneler daha çok kenar kanıtı taşır; kâğıt dokusundaki küçük lekeler
    # birincil nesne olmasın diye skor √r ile ağırlıklandırılır.
    objects = sorted(objects, key=lambda o: -object_score(o) * math.sqrt(o.radius))
    kept: list[RoundObject] = []
    for o in objects:
        dup = False
        for k in kept:
            d = math.hypot(o.center[0] - k.center[0], o.center[1] - k.center[1])
            # Benzer boyutlu iki katı nesnenin merkezleri en az ~2r uzakta olur; daha
            # yakınsa biri diğerinin gölgesi/yansımasıdır: kenarı güçlü olan kalır.
            if d < 1.2 * max(o.radius, k.radius) and 0.75 < o.radius / k.radius < 1.33:
                dup = True
                break
            if d + o.radius < k.radius * 1.02 and o.radius < 0.9 * k.radius and d < 0.4 * k.radius:
                dup = True
                break
        if not dup:
            kept.append(o)
    # büyük nesneyi birincil yap: dış kenar her zaman en büyük olan
    return kept


def detect_round_objects(
    gray: np.ndarray,
    extra_candidates: list[Candidate] | None = None,
    max_objects: int = 5,
    grad: np.ndarray | None = None,
    verifier=None,
    verifier_threshold: float = 0.5,
    weak_outer: bool = False,
) -> list[RoundObject]:
    """Görüntüdeki yuvarlak nesneleri bulur ve ölçer (koordinatlar ``gray`` içinde).

    ``verifier`` (``ai.verifier.VerifierModel``) verilirse her ölçülen aday için
    "gerçek nesne" skoru hesaplanır; eşiğin altındakiler (yazı, gölge, parlama,
    doku) atılır. Çap ölçümü değişmez: AI yalnızca kabul/ret kararı verir.
    """
    grad = gradient_magnitude(gray) if grad is None else grad
    cands = generate_candidates(gray, extra_candidates)
    objs = []
    for i, c in enumerate(cands):
        o = measure_candidate(grad, c, i, weak_outer=weak_outer)
        if o is None:
            continue
        if verifier is not None:
            sc = verifier.score(gray, grad, o)
            if sc < verifier_threshold:
                continue
            o = replace(o, ai_score=sc)
        objs.append(o)
    result = _suppress(objs)[:max_objects]
    return [replace(o, object_id=i + 1) for i, o in enumerate(result)]


# --------------------------------------------------------------------------
# 3. Takip: tam tarama belirli aralıklarla, arada hızlı yeniden ölçüm
# --------------------------------------------------------------------------


@dataclass
class RoundTracker:
    """``rescan_interval_s`` saniyede bir tam tarama (yeni nesneler), aradaki
    karelerde yalnızca bilinen nesnelerin hızlı yeniden ölçümü."""

    rescan_interval_s: float = 2.0
    max_objects: int = 5
    extra_candidate_source: Callable[[np.ndarray], list[Candidate]] | None = None
    verifier: object | None = None          # ai.verifier.VerifierModel
    verifier_threshold: float = 0.5
    clock: Callable[[], float] = time.monotonic
    objects: list[RoundObject] = field(default_factory=list)
    last_scan: float = -1e9
    next_id: int = 1
    last_was_full_scan: bool = False

    def reset(self) -> None:
        self.objects = []
        self.last_scan = -1e9

    def seconds_to_next_scan(self) -> float:
        return max(0.0, self.rescan_interval_s - (self.clock() - self.last_scan))

    def update(self, gray: np.ndarray) -> list[RoundObject]:
        now = self.clock()
        grad = gradient_magnitude(gray)
        if now - self.last_scan >= self.rescan_interval_s:
            extra = self.extra_candidate_source(gray) if self.extra_candidate_source else None
            found = detect_round_objects(gray, extra, self.max_objects, grad=grad,
                                         verifier=self.verifier, verifier_threshold=self.verifier_threshold,
                                         weak_outer=True)
            self.objects = self._assign_ids(found)
            self.last_scan = now
            self.last_was_full_scan = True
            return self.objects
        self.last_was_full_scan = False
        if not self.objects:
            return []               # bilinen nesne yok: bir sonraki tam taramayı bekle
        updated = []
        for o in self.objects:
            c = Candidate(o.center[0], o.center[1], o.radius, "TAKIP")
            m = measure_candidate(grad, c, o.object_id, search=(0.25, 1.25), weak_outer=True)
            if m is not None and math.hypot(m.center[0] - o.center[0], m.center[1] - o.center[1]) < 0.5 * o.radius:
                updated.append(RoundObject(o.object_id, m.outer, m.inner, m.outer_d, m.inner_d, m.status,
                                           tuple(sorted(set(o.sources) | {"TAKIP"})), m.warnings, o.ai_score))
        self.objects = updated
        if not updated:
            self.last_scan = -1e9   # nesne kayboldu: bir sonraki karede tam tara
        return self.objects

    def _assign_ids(self, found: list[RoundObject]) -> list[RoundObject]:
        out = []
        used: set[int] = set()
        for o in found:
            oid = None
            for prev in self.objects:
                if prev.object_id not in used and \
                        math.hypot(o.center[0] - prev.center[0], o.center[1] - prev.center[1]) < 0.5 * prev.radius:
                    oid = prev.object_id
                    break
            if oid is None:
                oid = self.next_id
                self.next_id += 1
            used.add(oid)
            out.append(replace(o, object_id=oid))
        return out
