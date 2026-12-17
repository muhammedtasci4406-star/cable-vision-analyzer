"""Altı noktalı kalınlık okuması (v0.31): IEC 60811-201/202 ölçüm yöntemi düzeni.

IEC 60811-201 (yalıtım) ve -202 (kılıf) kalınlığı kesit üzerinde en ince görünen noktadan başlayıp çevre boyunca
eşit aralıklı altı noktada okur; ortalama ve en küçük tekil değer kayda geçer. Bu modül 360 ışınlık radyal
profilden (measurement/radial_thickness) bu altı değeri çıkarır. Sınır değerleri (ör. nominalin %90'ı − 0,1 mm)
kablo standardına göre değişir ve programa gömülü DEĞİLDİR: Kalite kuralları penceresinden kaynağıyla girilir.
Eş merkezlilik t_min / t_max olarak raporlanır; bunun için standartta genel bir eşik bulunamadı (17.12.2026
aramasında yalnızca üretici hedefleri, ör. %85, görüldü), eşik kullanıcı kuralıdır. Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SixPoint:
    angles_deg: tuple[float, ...]
    values: tuple[float | None, ...]     # profil birimiyle (px veya mm)
    mean: float | None
    minimum: float | None
    unit: str
    concentricity: float | None          # en küçük / en büyük (altı nokta)
    note: str = ""

    def as_dict(self) -> dict:
        return {"angles_deg": list(self.angles_deg), "values": list(self.values), "mean": self.mean,
                "min": self.minimum, "unit": self.unit, "concentricity": self.concentricity, "note": self.note}


def six_point(angles_deg, thickness, start_deg: float | None = None, unit: str = "px",
              window_deg: float = 3.0) -> SixPoint:
    """``angles_deg``/``thickness``: radyal profil (geçersiz noktalar NaN). ``start_deg`` verilmezse en ince nokta.

    Her okuma, o açının ±``window_deg`` çevresindeki geçerli ışınların ortancasıdır (tek ışının gürültüsünü
    azaltır). Bir okumada geçerli ışın yoksa değer None olur ve ortalamaya girmez."""
    a = np.asarray(angles_deg, float) % 360.0
    t = np.asarray(thickness, float)
    if a.shape != t.shape or a.size == 0:
        raise ValueError("Açı ve kalınlık dizileri aynı uzunlukta ve boş olmamalı")
    ok = np.isfinite(t)
    if not ok.any():
        return SixPoint((), (None,) * 6, None, None, unit, None, "geçerli kalınlık ışını yok")
    if start_deg is None:
        start_deg = float(a[ok][int(np.argmin(t[ok]))])
    angs = tuple((start_deg + 60.0 * k) % 360.0 for k in range(6))
    vals: list[float | None] = []
    for ang in angs:
        d = np.abs((a - ang + 180.0) % 360.0 - 180.0)
        m = ok & (d <= window_deg)
        vals.append(float(np.median(t[m])) if m.any() else None)
    good = [v for v in vals if v is not None]
    mean = float(np.mean(good)) if good else None
    mn = min(good) if good else None
    conc = (mn / max(good)) if good and max(good) > 0 else None
    note = "" if len(good) == 6 else f"{6 - len(good)} okuma noktasında geçerli ışın yok"
    return SixPoint(angs, tuple(vals), mean, mn, unit, conc, note)


def from_ring_dict(ring: dict | None) -> SixPoint | None:
    """``RingThickness.as_dict()`` çıktısından (profil varsa) altı nokta. Halkada mm sonucu varsa okumalar
    aynı oranla (t_min_mm / t_min_px; yerel ölçek) mm'ye çevrilir."""
    if not ring or ring.get("angles_deg") is None or ring.get("thickness_px") is None:
        return None
    th = [math.nan if v is None else float(v) for v in ring["thickness_px"]]
    mmd = ring.get("mm") or {}
    k = None
    if mmd.get("t_mean_mm") is not None and ring.get("t_mean_px"):
        k = float(mmd["t_mean_mm"]) / float(ring["t_mean_px"])
    if k:
        th = [v * k for v in th]
    return six_point(ring["angles_deg"], th, ring.get("t_min_angle_deg"), "mm" if k else "px")
