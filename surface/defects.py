"""Dış yüzey kusur ADAYLARI — yan görünüş, klasik yöntem (CVA 1.0 Faz 4).

Kusur TÜRÜ söylenmez (çizik / ezik / kabarcık ayrımı gerçek kusurlu numunelerle eğitilmiş bir model ister;
Faz 3 kararı gereği o model "EĞİTİLMEDİ"). Bu modül yalnızca "yüzeyin geri kalanından belirgin biçimde farklı
bölgeleri" işaretler; operatör bakıp karar verir.

Yöntem:
1. Kablo, eksen yatay olacak biçimde düzleştirilir (çapın ``1 − 2·margin`` kadarlık orta bandı; kenarların
   parlaması ve silüet geçişi dışarıda kalır).
2. Arka plan modeli: her satırın (eksene dik konum) medyanı = silindir gölgelendirmesi. Sargı / örgü gibi
   periyodik bir desen varsa (satır otokorelasyonu) her satır kendi ±p, ±2p kaydırılmış kopyalarının
   medyanıyla modellenir — böylece düzenli desen kusur sayılmaz, desendeki bozulma sayılır.
3. Artık / sağlam σ (MAD) > ``k_sigma`` olan, en az ``min_area_px`` büyüklüğündeki bağlı bölgeler aday olur.
4. İsteğe bağlı anomali haritası (``ai.anomaly.PatchCoreLite``, kullanıcının normal numunelerle eğittiği)
   verilirse, eşiği aşan bölgeler de aday olarak eklenir (kaynak "ANOMALI").

Konumlar kare koordinatındadır; ölçek varsa uzunluk / genişlik mm olarak da verilir. Qt içe aktarmaz.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

K_SIGMA = 5.0
MIN_AREA_PX = 12
MARGIN = 0.08
MIN_PERIOD, PERIOD_CORR = 4, 0.3


@dataclass(frozen=True)
class DefectCandidate:
    x: float                       # kare koordinatı (ağırlık merkezi)
    y: float
    axial_pos_px: float            # eksen boyunca, düzleştirilmiş şeridin başından
    length_px: float               # eksen boyunca uzunluk
    width_px: float                # eksene dik genişlik
    area_px: float
    score: float                   # en büyük |artık| / σ
    sign: str                      # KOYU / ACIK
    source: str                    # KLASIK / ANOMALI
    polygon: tuple[tuple[float, float], ...] = ()
    mm: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"x": self.x, "y": self.y, "axial_pos_px": self.axial_pos_px, "length_px": self.length_px,
                "width_px": self.width_px, "area_px": self.area_px, "score": self.score, "sign": self.sign,
                "source": self.source, "mm": dict(self.mm), "polygon_n": len(self.polygon)}


@dataclass(frozen=True)
class SurfaceDefectResult:
    candidates: tuple[DefectCandidate, ...]
    period_px: float | None              # bulunan periyodik desen (sargı / örgü)
    noise_sigma: float                   # artığın sağlam std'si (gri düzey)
    strip_shape: tuple[int, int]
    k_sigma: float
    notes: tuple[str, ...] = ()

    def summary_tr(self) -> str:
        n = len(self.candidates)
        head = (f"Yüzey kusur adayı: {n}" + (f" (periyodik desen {self.period_px:.1f} px hesaba katıldı)"
                                             if self.period_px else ""))
        lines = [head]
        for i, c in enumerate(self.candidates[:10], 1):
            size = (f"{c.mm['length_mm']:.2f}×{c.mm['width_mm']:.2f} mm" if c.mm else
                    f"{c.length_px:.0f}×{c.width_px:.0f} px")
            lines.append(f"  {i}. ({c.x:.0f}, {c.y:.0f}) {size}, {c.sign.lower()}, skor {c.score:.1f}σ [{c.source}]")
        lines.append("Bunlar ADAYDIR: kusur türü söylenmez, operatör kontrol etmelidir.")
        return "\n".join(lines + list(self.notes))

    def as_dict(self) -> dict[str, Any]:
        return {"candidates": [c.as_dict() for c in self.candidates], "period_px": self.period_px,
                "noise_sigma": self.noise_sigma, "strip_shape": list(self.strip_shape), "k_sigma": self.k_sigma,
                "notes": list(self.notes)}


def _strip(frame_gray: np.ndarray, center, angle_deg: float, d_px: float, margin: float):
    h, w = frame_gray.shape
    L = int(math.hypot(w, h)) + 4
    H = max(8, int(round(d_px * (1 - 2 * margin))))
    M = cv2.getRotationMatrix2D(tuple(map(float, center)), angle_deg, 1.0)
    M[0, 2] += L / 2 - center[0]
    M[1, 2] += H / 2 - center[1]
    strip = cv2.warpAffine(frame_gray.astype(np.float32), M, (L, H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpAffine(np.ones_like(frame_gray, np.uint8), M, (L, H), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    cols = np.flatnonzero(valid.all(axis=0))
    if len(cols) < 4 * H:
        raise ValueError("Kablo karede yeterince uzun görünmüyor (en az 4 × çap uzunluk gerekir)")
    c0, c1 = int(cols[0]) + 2, int(cols[-1]) - 1          # sınır pikselinin ara değer etkisi dışarıda
    M[0, 2] -= c0
    return strip[:, c0:c1], M


def _period(res: np.ndarray) -> float | None:
    """Satırların ortalama otokorelasyonundan periyot (px); belirgin değilse None."""
    H, L = res.shape
    x = res - res.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * L, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :L].mean(axis=0)
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = MIN_PERIOD, max(MIN_PERIOD + 2, L // 4)
    seg = ac[lo:hi]
    if len(seg) < 3:
        return None
    # ilk yerel tepe (ilk sıfır geçişinden sonra en yüksek)
    neg = np.flatnonzero(seg < 0)
    if not len(neg):
        return None
    start = int(neg[0])
    k = int(np.argmax(seg[start:])) + start
    if seg[k] < PERIOD_CORR:
        return None
    # parabol alt piksel
    p = k + lo
    if 1 <= k < len(seg) - 1:
        y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            p += 0.5 * (y0 - y2) / den
    return float(p)


def _shift(a: np.ndarray, s: float) -> np.ndarray:
    """Satırları eksen boyunca s px kaydırır (doğrusal ara değer; kenarda NaN)."""
    H, L = a.shape
    xs = np.arange(L, dtype=np.float32) - s
    mx = np.broadcast_to(xs, (H, L)).astype(np.float32)
    my = np.broadcast_to(np.arange(H, dtype=np.float32)[:, None], (H, L)).astype(np.float32)
    return cv2.remap(a.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=np.nan)


def find_surface_defects(frame: np.ndarray, geometry, scale=None, k_sigma: float = K_SIGMA,
                         min_area_px: int = MIN_AREA_PX, margin: float = MARGIN, anomaly_map: np.ndarray | None = None,
                         anomaly_threshold: float | None = None) -> SurfaceDefectResult:
    """``geometry`` = ((cx, cy), eksen açısı °, çap px) — silüetten veya YOLO ``kablo_yan`` maskesinden.

    ``anomaly_map``: kare boyutunda skor haritası (isteğe bağlı) ve eşiği."""
    (cx, cy), ang, d = geometry
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    strip, M = _strip(gray, (cx, cy), ang, d, margin)
    notes: list[str] = []
    shade = np.median(strip, axis=1, keepdims=True)
    res = strip - shade
    period = _period(res)
    if period is not None and period * 5 < strip.shape[1]:
        # tek sayıda kopya (5): kopyalardan birindeki kusur medyanı kaydırmaz (komşu periyotta "hayalet" olmaz)
        shifts = [period, -period, 2 * period, -2 * period, 3 * period]
        stack = np.stack([_shift(strip, s) for s in shifts])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # şerit uçlarında tümü NaN sütun
            model = np.nanmedian(stack, axis=0)
        model = np.where(np.isfinite(model), model, np.broadcast_to(shade, strip.shape))   # şerit uçlarında
        res = strip - model
        notes.append(f"Yüzeyde periyodik desen var ({period:.1f} px): desenin kendisi kusur sayılmadı")
    else:
        period = None
    mad = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    sigma = max(mad, 0.5)
    z = res / sigma
    mask = (np.abs(z) > k_sigma).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    Minv = cv2.invertAffineTransform(M)
    k_mm = None
    if scale is not None:
        k_mm, _n = scale.local_scale((cx, cy)) if scale.regression is None else (scale.mm_per_px, [])

    def to_frame(pts):
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        return p @ Minv[:, :2].T + Minv[:, 2]

    cands: list[DefectCandidate] = []
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        x0, y0, bw, bh, area = stats[i]
        if area < min_area_px:
            continue
        sel = lab == i
        zz = z[sel]
        score = float(np.max(np.abs(zz)))
        sign = "KOYU" if float(np.mean(zz)) < 0 else "ACIK"
        (fx, fy), = to_frame([cent[i]])
        cs, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = tuple((float(a), float(b)) for a, b in to_frame(max(cs, key=cv2.contourArea).reshape(-1, 2))) \
            if cs else ()
        mm = {}
        if k_mm is not None:
            mm = {"length_mm": float(bw * k_mm), "width_mm": float(bh * k_mm), "area_mm2": float(area * k_mm ** 2),
                  "axial_pos_mm": float(cent[i][0] * k_mm)}
        cands.append(DefectCandidate(float(fx), float(fy), float(cent[i][0]), float(bw), float(bh), float(area),
                                     score, sign, "KLASIK", poly, mm))
    if anomaly_map is not None and anomaly_threshold is not None:
        amask = (np.asarray(anomaly_map, np.float32) > anomaly_threshold).astype(np.uint8)
        n2, lab2, st2, ce2 = cv2.connectedComponentsWithStats(amask, connectivity=8)
        for i in range(1, n2):
            x0, y0, bw, bh, area = st2[i]
            if area < min_area_px:
                continue
            (sx, sy), = (np.array([ce2[i]]) @ M[:, :2].T + M[:, 2])
            mm = {} if k_mm is None else {"length_mm": float(bw * k_mm), "width_mm": float(bh * k_mm),
                                          "area_mm2": float(area * k_mm ** 2), "axial_pos_mm": float(sx * k_mm)}
            cands.append(DefectCandidate(float(ce2[i][0]), float(ce2[i][1]), float(sx), float(bw), float(bh),
                                         float(area), float(np.max(anomaly_map[lab2 == i]) / anomaly_threshold),
                                         "ACIK", "ANOMALI", (), mm))
        notes.append("Anomali haritası (normal numunelerle eğitilmiş model) da adaylara eklendi")
    cands.sort(key=lambda c: -c.score)
    if scale is not None and not getattr(scale, "is_validated", False):
        notes.append("Boyutlar TAHMİNİ: doğrulanmış kalibrasyon yok")
    return SurfaceDefectResult(tuple(cands), period, sigma, strip.shape, k_sigma, tuple(notes))


def draw_defects(frame: np.ndarray, res: SurfaceDefectResult) -> np.ndarray:
    out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    th = max(1, int(round(max(out.shape[:2]) / 700)))
    for i, c in enumerate(res.candidates, 1):
        col = (0, 0, 255) if c.source == "KLASIK" else (255, 0, 255)
        if c.polygon:
            cv2.polylines(out, [np.round(np.array(c.polygon)).astype(np.int32)], True, col, th, cv2.LINE_AA)
        r = int(max(c.length_px, c.width_px) / 2 + 6)
        cv2.circle(out, (int(round(c.x)), int(round(c.y))), r, col, th, cv2.LINE_AA)
        cv2.putText(out, f"A{i}", (int(c.x) + r, int(c.y) - r), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, col, th)
    return out
