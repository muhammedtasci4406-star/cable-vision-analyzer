"""İletken yapısı: dolu mu, telli mi? Tel sayısı, tel çapı ve metal kesit alanı (CVA 1.0 Faz 4).

Neden gerekli: iletken alanı π·d²/4 ile hesaplanırsa telli iletkende teller arası boşluk da alana sayılır
(%20–30 fazla). Telli iletkende metal kesit = n · π·d_tel²/4.

Yöntem (klasik, öğrenmesiz):
1. İletken dairesinin içinde, merkeze eş halkalar boyunca açısal parlaklık profili alınır (720 örnek).
2. Her halkanın Fourier spektrumunda 5–90 arası en güçlü periyot aranır: dış tel katmanı, teller arası koyu
   boşluklar nedeniyle düzenli bir dalga üretir. Tepe, spektrum medyanının ``PEAK_RATIO`` katından güçlü
   ve görüntü gürültüsünden büyükse iletken TELLİ sayılır; periyot = dış katmandaki tel sayısı (n_dış).
3. Eş merkezli (konsantrik) dizilimde n_dış = 6·L (L katman sayısı) → toplam 3L(L+1)+1 tel;
   tel çapı d = 2r / (2L+1). n_dış 6'nın katı değilse dizilim düzensiz (demet) sayılır, toplam tel sayısı
   verilmez, yalnız dış katman sayısı ve tel çapı (d ≈ 2πr / (n_dış + π)) raporlanır.
4. Düzenli dalga yoksa ve iç doku gürültüden belirgin büyükse ``INCE_TELLI_OLASI`` (teller bu çözünürlükte
   çözülemiyor); doku da yoksa ``DOLU``.

Bu bir öneridir: durum her zaman LOW_CONFIDENCE'tır ve gerçek kesitle doğrulanmamıştır. Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

PEAK_RATIO = 8.0
MIN_STRANDS_OUTER, MAX_STRANDS_OUTER = 5, 90
N_ANG = 720
TEXTURE_K = 2.5
AMP_NOISE_K = 3.0

KIND_TR = {"DOLU": "dolu (tel deseni görülmedi)", "TELLI": "telli (konsantrik)", "TELLI_DUZENSIZ": "telli (demet / düzensiz)",
           "INCE_TELLI_OLASI": "ince telli olabilir (teller çözülemedi)", "BELIRSIZ": "belirsiz"}


@dataclass(frozen=True)
class ConductorStructure:
    kind: str
    n_outer: int | None              # dış katmandaki tel sayısı
    layers: int | None               # konsantrik katman sayısı (merkez tel hariç)
    n_strands: int | None            # toplam tel (yalnız konsantrikte)
    strand_d_px: float | None
    peak_ratio: float                # en güçlü periyodun spektrum medyanına oranı
    texture_ratio: float             # iç doku std / görüntü gürültüsü
    metal_area_px2: float | None     # telli: n·π·d²/4, dolu: π·r²
    envelope_area_px2: float
    notes: tuple[str, ...] = ()
    mm: dict[str, Any] = field(default_factory=dict)

    @property
    def kind_tr(self) -> str:
        return KIND_TR.get(self.kind, self.kind)

    @property
    def fill_factor(self) -> float | None:
        return None if self.metal_area_px2 is None else self.metal_area_px2 / self.envelope_area_px2

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "kind_tr": self.kind_tr, "n_outer": self.n_outer, "layers": self.layers,
                "n_strands": self.n_strands, "strand_d_px": self.strand_d_px, "peak_ratio": self.peak_ratio,
                "texture_ratio": self.texture_ratio, "metal_area_px2": self.metal_area_px2,
                "envelope_area_px2": self.envelope_area_px2, "fill_factor": self.fill_factor,
                "notes": list(self.notes), "mm": dict(self.mm)}


def _angular_profile(gray_f: np.ndarray, cx: float, cy: float, rho: float) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, N_ANG, endpoint=False)
    mx = (cx + rho * np.cos(a)).astype(np.float32)[None, :]
    my = (cy + rho * np.sin(a)).astype(np.float32)[None, :]
    return cv2.remap(gray_f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0].astype(np.float64)


def analyze_conductor(image: np.ndarray, cx: float, cy: float, r: float,
                      noise_sigma: float | None = None) -> ConductorStructure:
    """``image`` BGR veya gri; (cx, cy, r) iletken zarfı (px)."""
    from measurement.edge_subpixel import estimate_noise_sigma

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    env = math.pi * r * r
    notes: list[str] = []
    if r < 6:
        return ConductorStructure("BELIRSIZ", None, None, None, None, 0.0, 0.0, None, env,
                                  ("İletken çok küçük (r < 6 px): yapı çözülemez",))
    h, w = gray.shape
    m = int(r * 1.2) + 4
    crop = gray_f[max(0, int(cy) - m):min(h, int(cy) + m), max(0, int(cx) - m):min(w, int(cx) + m)]
    noise = noise_sigma if noise_sigma is not None else max(estimate_noise_sigma(crop), 0.5)
    best = (0.0, None, None)                         # (oran, k, rho) — eşiği geçenler içinde EN ÇOK telli halka
    top_ratio = 0.0
    for frac in np.linspace(0.55, 0.95, 14):
        prof = _angular_profile(gray_f, cx, cy, frac * r)
        prof = prof - prof.mean()
        if prof.std() < 1.5 * noise:                 # bu halkada tel boşluğu dalgası yok
            continue
        spec = np.abs(np.fft.rfft(prof)) ** 2
        # 2'den başlayarak en güçlü periyot: kesim izi / parlama şeridi gibi az tekrarlı desenlerin (k = 2–4)
        # harmonikleri tel sayısı sanılmasın — en güçlü bileşen 5'ten küçükse tel deseni yok sayılır
        band = spec[2:MAX_STRANDS_OUTER + 1]
        k = int(np.argmax(band)) + 2
        if k < MIN_STRANDS_OUTER:
            continue
        med = float(np.median(spec[2:MAX_STRANDS_OUTER * 2]))
        ratio = float(spec[k] / med) if med > 0 else 0.0
        amp = 2.0 * math.sqrt(spec[k]) / N_ANG           # dalganın genliği (gri düzey)
        if amp < AMP_NOISE_K * noise:                    # gürültüden ayırt edilemeyen dalga tel deseni değildir
            ratio = min(ratio, PEAK_RATIO * 0.99)
        top_ratio = max(top_ratio, ratio)
        # dış katman en çok teli taşır: eşiği geçen halkalardan periyodu en büyük olan seçilir
        if ratio >= PEAK_RATIO and (best[1] is None or k > best[1]):
            best = (ratio, k, frac * r)
    if best[1] is None:
        best = (top_ratio, None, None)
    yy, xx = np.ogrid[:h, :w]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.85 * r) ** 2
    # doku: yüksek geçiren (σ=3 px bulanığı çıkarılmış) görüntünün std'si — geniş parlama şeridi / ışık eğimi
    # doku sayılmasın, yalnız tel ölçeğindeki ince desen sayılsın
    hp = gray_f - cv2.GaussianBlur(gray_f, (0, 0), 3.0)
    texture = float(np.std(hp[inside])) / noise if inside.any() else 0.0
    ratio, k, rho = best
    if k is not None and ratio >= PEAK_RATIO:
        n_outer = int(k)
        if n_outer % 6 == 0:
            L = n_outer // 6
            n_tot = 3 * L * (L + 1) + 1
            d = 2 * r / (2 * L + 1)
            area = n_tot * math.pi * d * d / 4
            return ConductorStructure("TELLI", n_outer, L, n_tot, d, ratio, texture, area, env, tuple(notes))
        d = 2 * math.pi * r / (n_outer + math.pi)
        notes.append(f"Dış katmanda {n_outer} tel: 6'nın katı değil (demet / düzensiz dizilim); toplam tel sayısı "
                     "ve metal alanı hesaplanmadı")
        return ConductorStructure("TELLI_DUZENSIZ", n_outer, None, None, d, ratio, texture, None, env, tuple(notes))
    if texture > TEXTURE_K * 3:
        notes.append("İletken içinde düzenli tel deseni yok ama doku belirgin: ince telli iletken olabilir "
                     "(teller bu çözünürlükte ayrılamıyor); metal alanı hesaplanmadı")
        return ConductorStructure("INCE_TELLI_OLASI", None, None, None, None, ratio, texture, None, env,
                                  tuple(notes))
    notes.append("Tel deseni görülmedi: iletken dolu olabilir; bulanık görüntüde ince telli iletken de böyle "
                 "görünür. Alan için dolu varsayımı yapılmaz.")
    return ConductorStructure("DOLU", None, 0, 1, 2 * r, ratio, texture, env, env, tuple(notes))


def structure_in_mm(cs: ConductorStructure, k_mm: float | None, nominal_sections=(), fill_range=(0.92, 1.08)
                    ) -> ConductorStructure:
    """``k_mm``: yerel ölçek (mm/px). Metal alanı ve tel çapı mm cinsinden; metal alanına ±%8 uyan anma kesitleri."""
    from dataclasses import replace

    if k_mm is None:
        return cs
    mm: dict[str, Any] = {"strand_d_mm": None if cs.strand_d_px is None else cs.strand_d_px * k_mm,
                          "metal_area_mm2": None if cs.metal_area_px2 is None else cs.metal_area_px2 * k_mm ** 2,
                          "envelope_area_mm2": cs.envelope_area_px2 * k_mm ** 2}
    a = mm["metal_area_mm2"]
    mm["compatible_sections"] = [] if a is None else [s for s in nominal_sections
                                                       if fill_range[0] * a <= s <= fill_range[1] * a]
    return replace(cs, mm=mm)
