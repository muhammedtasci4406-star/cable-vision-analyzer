"""Görüntü kalitesi: odak (kenar keskinliği), pozlama/ışık uyarıları ve kare ortalama.

Keskinlik içerikten bağımsız olsun diye **kenar genişliği** olarak verilir: en güçlü %1 gradyan
pikselindeki eğim, görüntü kontrastına bölünür. Gauss ile yumuşamış ideal bir basamak kenarda
Sobel eğimi / kontrast = 8 / (σ·√(2π)) olduğundan eşdeğer bulanıklık σ ≈ 3,19 / oran (px) ve
%10–90 kenar genişliği ≈ 2,56·σ olur. Sentetik bulanıklıkla doğrulandı (σ = 1…8 px); gerçek
optikte (gürültü, keskinleştirme, sıkıştırma) mutlak değer farklı olabilir: değer **göstergedir**,
ölçüm belirsizliğine katılmaz.

Kare ortalama: sabit sahnede N karenin ortalaması sensör gürültüsünü ≈ √N azaltır. Kareler
arasında hareket varsa (ortalama mutlak fark eşiği aşılırsa) yalnızca son kareye benzeyen kareler
kullanılır; böylece hareket bulanıklığı üretilmez.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

ANALYSIS_WIDTH = 960            # keskinlik hesabı bu genişliğe küçültülmüş görüntüde (hız)
SOFT_EDGE_SIGMA = 2.5           # px (tam çözünürlük); üstü: kenarlar yumuşak
BLUR_EDGE_SIGMA = 4.0           # px; üstü: bulanık, ölçüm yapılmamalı
DARK_MEAN, BRIGHT_MEAN = 40, 225
CLIP_HIGH_WARN = 0.25           # piksel oranı ≥ 250
CLIP_LOW_WARN = 0.40            # piksel oranı ≤ 5
MIN_CONTRAST = 30               # p99 − p1 gri düzey
MOTION_MAD = 4.0                # kare ortalamada en büyük ortalama mutlak fark (gri düzey)


@dataclass(frozen=True)
class QualityReport:
    edge_sigma_px: float | None         # eşdeğer kenar bulanıklığı (tam çözünürlük, px)
    edge_width_px: float | None         # %10–90 kenar genişliği ≈ 2,56·σ
    mean_level: float
    contrast: float                     # p99 − p1
    clip_high: float                    # ≥250 oranı
    clip_low: float                     # ≤5 oranı
    level: str                          # "İYİ" | "UYARI" | "KÖTÜ"
    warnings: tuple[str, ...] = ()

    @property
    def sharpness(self) -> float | None:
        """Tabloda tek sayı: 1/σ (büyük = keskin). Olasılık veya ölçüm değildir."""
        return None if not self.edge_sigma_px else round(1.0 / self.edge_sigma_px, 4)

    def summary_tr(self) -> str:
        parts = [f"Kalite: {self.level}"]
        if self.edge_width_px is not None:
            parts.append(f"kenar genişliği ≈ {self.edge_width_px:.1f} px")
        parts.append(f"parlaklık {self.mean_level:.0f}, kontrast {self.contrast:.0f}")
        return ", ".join(parts)

    def as_dict(self) -> dict[str, Any]:
        return {"edge_sigma_px": self.edge_sigma_px, "edge_width_px": self.edge_width_px,
                "sharpness": self.sharpness, "mean_level": round(self.mean_level, 1),
                "contrast": round(self.contrast, 1), "clip_high": round(self.clip_high, 4),
                "clip_low": round(self.clip_low, 4), "level": self.level, "warnings": list(self.warnings)}


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def assess_quality(image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> QualityReport:
    g = _gray(image)
    if roi is not None:
        x, y, w, h = roi
        g = g[max(0, y):y + h, max(0, x):x + w]
    if g.size == 0:
        return QualityReport(None, None, 0.0, 0.0, 0.0, 0.0, "KÖTÜ", ("Boş görüntü",))
    mean = float(g.mean())
    p1, p99 = (float(v) for v in np.percentile(g, (1, 99)))
    contrast = p99 - p1
    clip_hi = float(np.count_nonzero(g >= 250)) / g.size
    clip_lo = float(np.count_nonzero(g <= 5)) / g.size

    f = min(1.0, ANALYSIS_WIDTH / g.shape[1])
    s = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else g
    s = s.astype(np.float32)
    m = np.hypot(cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3))
    sigma = None
    if contrast >= MIN_CONTRAST and m.size >= 100:
        top = m[m >= np.percentile(m, 99)]
        ratio = float(top.mean()) / max(1.0, contrast)
        if ratio > 0:
            sigma = 8.0 / (math.sqrt(2 * math.pi) * ratio) / f      # tam çözünürlük pikseli
    warnings: list[str] = []
    bad = False
    if contrast < MIN_CONTRAST:
        warnings.append(f"Kontrast çok düşük ({contrast:.0f}); ışığı ve zemini kontrol edin")
        bad = True
    if sigma is not None and sigma > BLUR_EDGE_SIGMA:
        warnings.append(f"Görüntü bulanık (kenar genişliği ≈ {2.56 * sigma:.0f} px); odağı ayarlayın, "
                        "kamerayı sabitleyin")
        bad = True
    elif sigma is not None and sigma > SOFT_EDGE_SIGMA:
        warnings.append(f"Kenarlar yumuşak (≈ {2.56 * sigma:.0f} px); odak veya hareket kontrol edilmeli")
    if mean < DARK_MEAN:
        warnings.append(f"Görüntü karanlık (ortalama {mean:.0f}); ışığı artırın veya pozlamayı yükseltin")
    elif mean > BRIGHT_MEAN:
        warnings.append(f"Görüntü çok parlak (ortalama {mean:.0f}); pozlamayı azaltın")
    if clip_hi >= CLIP_HIGH_WARN:
        warnings.append(f"Görüntünün %{clip_hi * 100:.0f}'i doygun (beyaz); arka ışıkta kenar taşması olabilir, "
                        "pozlamayı azaltın")
    if clip_lo >= CLIP_LOW_WARN:
        warnings.append(f"Görüntünün %{clip_lo * 100:.0f}'i tamamen siyah; ışık yetersiz")
    level = "KÖTÜ" if bad else ("UYARI" if warnings else "İYİ")
    return QualityReport(None if sigma is None else round(sigma, 2),
                         None if sigma is None else round(2.56 * sigma, 1),
                         mean, contrast, clip_hi, clip_lo, level, tuple(warnings))


@dataclass(frozen=True)
class AveragedFrame:
    image: np.ndarray = field(repr=False)
    n_requested: int
    n_used: int
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"n_requested": self.n_requested, "n_used": self.n_used, "notes": list(self.notes)}


def average_frames(frames: Sequence[np.ndarray], motion_mad: float = MOTION_MAD) -> AveragedFrame:
    """Son kareyi referans alıp ona benzeyen kareleri ortalar (en yeni kare listenin sonunda)."""
    if not frames:
        raise ValueError("Ortalanacak kare yok")
    ref = frames[-1]
    if len(frames) == 1:
        return AveragedFrame(ref.copy(), 1, 1)
    small = lambda im: cv2.resize(_gray(im), (160, max(1, int(160 * im.shape[0] / im.shape[1]))),
                                  interpolation=cv2.INTER_AREA).astype(np.float32)
    r = small(ref)
    used = [ref]
    rejected = 0
    for fr in frames[:-1]:
        if fr.shape != ref.shape:
            rejected += 1
            continue
        if float(np.mean(np.abs(small(fr) - r))) <= motion_mad:
            used.append(fr)
        else:
            rejected += 1
    acc = np.zeros(ref.shape, np.float64)
    for fr in used:
        acc += fr
    img = np.clip(np.rint(acc / len(used)), 0, 255).astype(ref.dtype)
    notes = []
    if rejected:
        notes.append(f"{rejected} kare hareket/değişim nedeniyle ortalamaya alınmadı")
    return AveragedFrame(img, len(frames), len(used), tuple(notes))
