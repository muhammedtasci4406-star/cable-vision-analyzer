"""Halka kalınlığı (yalıtım, kılıf) — 360 radyal ışın + alt piksel ESF kenarları (CVA 1.0 Faz 4).

Bir iç sınır (ör. iletken) ile bir dış sınır (ör. damar yalıtımının dışı) arasındaki kalınlık, iç sınırın
merkezinden çıkan ``n_rays`` ışın boyunca ölçülür (IEC 60811-201'deki gibi iletken merkezinden radyal):

    t(θ) = R_dış(θ) − R_iç(θ)

Her iki kenar :func:`measurement.edge_subpixel.refine_radial_edges` ile (Gauss ESF, gerektiğinde iki basamaklı
model) bulunur ve bulanıklığın eğrilik etkisi (R ≈ r₅₀ + σ²/2r₅₀) her ışına ayrı uygulanır.

Çıktı: en ince / en kalın / ortalama kalınlık, en ince noktanın açısı, kalınlık profili, eş merkezlilik
(t_min / t_max) ve dışmerkezlik ((t_max − t_min) / t_max), iki sınırın uydurulmuş merkezleri arasındaki kayma.
En ince değer tek ışın gürültüsüne duyarlıdır: 3 ışınlık (≈3°) kayan ortalamanın en küçüğü raporlanır,
ham en küçük ayrıca verilir.

mm dönüşümü :func:`uncertainty.engine.length_uncertainty` ile (fark büyüklüğü: pim regresyonunun eğimi, sabit
terim yok). Bu modül Qt içe aktarmaz.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from measurement.edge_subpixel import RMS_FLOOR, RMS_NOISE_FACTOR, estimate_noise_sigma, refine_radial_edges

MIN_OK_FRACTION = 0.5
SMOOTH_RAYS = 3
OUTLIER_K = 4.0


class ThicknessError(ValueError):
    pass


@dataclass(frozen=True)
class RingThickness:
    center_px: tuple[float, float]            # ışınların çıktığı merkez (iç sınırın merkezi)
    angles_deg: tuple[float, ...]
    thickness_px: tuple[float, ...]            # başarısız / aykırı ışında NaN
    u_ray_px: tuple[float, ...]
    n_rays: int
    n_ok: int
    t_min_px: float                            # 3 ışınlık kayan ortalamanın en küçüğü
    t_min_raw_px: float
    t_min_angle_deg: float
    t_max_px: float                            # 3 ışınlık kayan ortalamanın en büyüğü
    t_mean_px: float
    u_t_min_px: float | None                   # en ince noktanın kenar belirsizliği (k=1)
    u_t_mean_px: float | None
    inner_fit: tuple[float, float, float]      # (cx, cy, r) uydurulmuş iç sınır
    outer_fit: tuple[float, float, float]
    center_offset_px: float                    # iki sınırın merkezleri arası
    sigma_px: float                            # kenar bulanıklığı medyanı
    mm: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    inner_envelope: bool = False               # iç sınır telli iletken zarfı olarak mı alındı

    @property
    def concentricity(self) -> float:
        """t_min / t_max (1 = tam eş merkezli)."""
        return self.t_min_px / self.t_max_px if self.t_max_px > 0 else float("nan")

    @property
    def eccentricity(self) -> float:
        """(t_max − t_min) / t_max."""
        return (self.t_max_px - self.t_min_px) / self.t_max_px if self.t_max_px > 0 else float("nan")

    @property
    def coverage(self) -> float:
        return self.n_ok / self.n_rays if self.n_rays else 0.0

    def as_dict(self, with_profile: bool = True) -> dict[str, Any]:
        d = {"center_px": list(self.center_px), "n_rays": self.n_rays, "n_ok": self.n_ok,
             "t_min_px": self.t_min_px, "t_min_raw_px": self.t_min_raw_px, "t_min_angle_deg": self.t_min_angle_deg,
             "t_max_px": self.t_max_px, "t_mean_px": self.t_mean_px, "u_t_min_px": self.u_t_min_px,
             "u_t_mean_px": self.u_t_mean_px, "concentricity": self.concentricity,
             "eccentricity": self.eccentricity, "center_offset_px": self.center_offset_px,
             "inner_fit": list(self.inner_fit), "outer_fit": list(self.outer_fit), "sigma_px": self.sigma_px,
             "mm": dict(self.mm), "notes": list(self.notes), "inner_envelope": self.inner_envelope}
        if with_profile:
            d["angles_deg"] = list(self.angles_deg)
            d["thickness_px"] = [None if not math.isfinite(t) else t for t in self.thickness_px]
        return d


def _ray_circle_distance(c0: np.ndarray, ang: np.ndarray, c1: tuple[float, float], r1: float) -> np.ndarray:
    """c0'dan θ yönündeki ışının (c1, r1) çemberini kestiği uzaklık (dışarı doğru kök)."""
    ux, uy = np.cos(ang), np.sin(ang)
    dx, dy = c0[0] - c1[0], c0[1] - c1[1]
    b = ux * dx + uy * dy
    c = dx * dx + dy * dy - r1 * r1
    disc = b * b - c
    return np.where(disc >= 0, -b + np.sqrt(np.maximum(disc, 0.0)), np.nan)


def _moving_mean_circular(x: np.ndarray, k: int) -> np.ndarray:
    """NaN'ları atlayan dairesel kayan ortalama; pencerede geçerli değer yoksa NaN."""
    n = len(x)
    if k <= 1:
        return x.copy()
    h = k // 2
    out = np.full(n, np.nan)
    idx = (np.arange(n)[:, None] + np.arange(-h, h + 1)[None, :]) % n
    w = x[idx]
    good = np.isfinite(w)
    cnt = good.sum(axis=1)
    s = np.where(good, w, 0.0).sum(axis=1)
    ok = cnt == k                               # yalnız tam pencere (ince noktada boşluk ortalamayı kaydırmasın)
    out[ok] = s[ok] / cnt[ok]
    return out


def _envelope_circle(pts: np.ndarray, center: np.ndarray, passes: int = 3):
    """Telli iletkenin dış zarfı: dış tel tepelerinden geçen çember (merkezden en uzak yarı noktalarla)."""
    from measurement.circle_fit import fit_circle

    fit = fit_circle(pts)
    for _ in range(passes):
        d = np.hypot(pts[:, 0] - fit.cx, pts[:, 1] - fit.cy) - fit.r
        keep = d >= np.quantile(d, 0.6)
        if keep.sum() < 8:
            break
        fit = fit_circle(pts[keep])
    return fit


def ring_thickness(gray_f: np.ndarray, inner: tuple[float, float, float], outer: tuple[float, float, float],
                   n_rays: int = 360, min_contrast: float = 5.0, inner_envelope: bool | None = None
                   ) -> RingThickness:
    """``inner``/``outer``: kaba (cx, cy, r) çemberler (px). Başarısızsa ``ThicknessError`` (nedeniyle).

    ``inner_envelope``: iç sınır telli iletken mi? True → iç sınır, dış tellerin tepelerinden geçen zarf
    çemberi alınır (yalıtımın iç yüzeyi; teller arası boşluk kalınlığa sayılmaz). None → iç kenarların
    çemberden saçılımına bakılarak otomatik karar verilir ve notta yazılır."""
    from measurement.circle_fit import CircleFitError, fit_circle

    gray_f = np.asarray(gray_f, dtype=np.float32)
    if gray_f.ndim != 2:
        raise ThicknessError("Gri (tek kanallı) görüntü gerekir")
    (icx, icy, ir), (ocx, ocy, orr) = inner, outer
    if ir <= 2 or orr <= ir:
        raise ThicknessError(f"İç sınır dış sınırın içinde değil (r_iç {ir:.1f}, r_dış {orr:.1f} px)")
    c0 = np.array([icx, icy], dtype=np.float64)
    ang = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    r_out0 = _ray_circle_distance(c0, ang, (ocx, ocy), orr)
    if not np.isfinite(r_out0).all() or np.nanmin(r_out0) <= ir:
        raise ThicknessError("İç sınır dış sınırın dışına taşıyor (merkezler çok kaymış)")
    t_guess = float(np.nanmin(r_out0) - ir)
    win = float(min(6.0, max(2.5, 0.8 * t_guess)))
    h, w = gray_f.shape
    m = int(orr * 1.3) + 8
    crop = gray_f[max(0, int(ocy) - m):min(h, int(ocy) + m), max(0, int(ocx) - m):min(w, int(ocx) + m)]
    max_rms = max(RMS_NOISE_FACTOR * estimate_noise_sigma(crop), RMS_FLOOR)
    ri, si, ui, oki = refine_radial_edges(gray_f, icx, icy, np.full(n_rays, ir), ang, half_window=win,
                                          min_contrast=min_contrast, max_rms=max_rms, neighbour_side=+1)
    ro, so, uo, oko = refine_radial_edges(gray_f, icx, icy, r_out0, ang, half_window=win,
                                          min_contrast=min_contrast, max_rms=max_rms, neighbour_side=-1)
    ok = oki & oko & np.isfinite(ri) & np.isfinite(ro) & (ro > ri)
    n_ok = int(ok.sum())
    if n_ok < MIN_OK_FRACTION * n_rays:
        raise ThicknessError(f"Işınların yalnız {n_ok}/{n_rays}'inde iki kenar da bulundu "
                             f"(en az %{MIN_OK_FRACTION * 100:.0f} gerekir): odak, ışık veya kontrast yetersiz")
    sig = float(np.nanmedian(np.concatenate([si[oki], so[oko]])))
    notes: list[str] = []
    # Eğrilik düzeltmesi (ışın başına): iç ve dış kenarın kendi eğrilik yarıçapı ile
    try:
        fi = fit_circle(np.column_stack([icx + ri[oki] * np.cos(ang[oki]), icy + ri[oki] * np.sin(ang[oki])]))
        fo = fit_circle(np.column_stack([icx + ro[oko] * np.cos(ang[oko]), icy + ro[oko] * np.sin(ang[oko])]))
    except CircleFitError as exc:
        raise ThicknessError(f"Sınır çemberi uydurulamadı: {exc}") from exc
    if 0 < sig < 0.5 * fi.r:
        ri = ri + sig * sig / (2.0 * fi.r)
    else:
        notes.append("İç sınırda bulanıklık eğrilik düzeltmesi uygulanamadı (σ çok büyük)")
    pts_i = np.column_stack([icx + ri[oki] * np.cos(ang[oki]), icy + ri[oki] * np.sin(ang[oki])])
    spread = float(np.std(np.hypot(pts_i[:, 0] - fi.cx, pts_i[:, 1] - fi.cy) - fi.r))
    if inner_envelope is None:
        inner_envelope = spread > max(1.0, 0.02 * fi.r, 2.0 * float(np.nanmedian(ui[oki])))
        if inner_envelope:
            notes.append(f"İç sınır pürüzlü (saçılım {spread:.1f} px): telli iletken varsayıldı, kalınlık dış "
                         "tellerin zarfından ölçüldü")
    if inner_envelope:
        try:
            fe = _envelope_circle(pts_i, c0)
        except CircleFitError as exc:
            raise ThicknessError(f"Telli iletken zarfı uydurulamadı: {exc}") from exc
        ri = _ray_circle_distance(c0, ang, (fe.cx, fe.cy), fe.r)
        ui = np.full(n_rays, float(fe.u_r) if fe.u_r is not None else np.nan)
        oki = np.isfinite(ri)
        ok = oki & oko & np.isfinite(ro) & (ro > ri)
        fi = fe
    if 0 < sig < 0.5 * fo.r:
        ro = ro + sig * sig / (2.0 * fo.r)
    t = np.where(ok, ro - ri, np.nan)
    u = np.where(ok, np.sqrt(np.nan_to_num(ui) ** 2 + np.nan_to_num(uo) ** 2), np.nan)
    # Aykırı ışınlar: düzgün profilden (dairesel 15 ışın medyanı) sağlam ölçütle 4σ'dan fazla sapan
    k = max(5, n_rays // 24) | 1
    idx = (np.arange(n_rays)[:, None] + np.arange(-(k // 2), k // 2 + 1)[None, :]) % n_rays
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # tümü NaN pencere → NaN (beklenen)
        smooth = np.nanmedian(t[idx], axis=1)
    res = t - smooth
    mad = 1.4826 * float(np.nanmedian(np.abs(res[ok])))
    floor = max(mad, 0.25)
    bad = ok & (np.abs(res) > OUTLIER_K * floor)
    if bad.any():
        notes.append(f"{int(bad.sum())} ışın kalınlık profilinden aykırı sapıyor (leke, çapak, iletken teli); "
                     "hesaptan çıkarıldı")
        t[bad] = np.nan
        u[bad] = np.nan
        ok &= ~bad
        n_ok = int(ok.sum())
    tm = _moving_mean_circular(t, SMOOTH_RAYS)
    if not np.isfinite(tm).any():
        tm = t
    i_min = int(np.nanargmin(tm))
    t_max = float(np.nanmax(tm))
    um = _moving_mean_circular(u, SMOOTH_RAYS)
    u_min = float(um[i_min] / math.sqrt(SMOOTH_RAYS)) if np.isfinite(um[i_min]) else None
    uu = u[ok]
    u_mean = float(math.sqrt(np.mean(uu ** 2) / len(uu))) if len(uu) else None
    if n_ok < 0.8 * n_rays:
        notes.append(f"Kenarlar ışınların %{100 * n_ok / n_rays:.0f}'inde bulundu: kalınlık profili eksik; "
                     "en ince nokta kaçırılmış olabilir")
    if sig > 0.4 * float(np.nanmedian(t)):
        notes.append("Kenar bulanıklığı katman kalınlığına göre büyük: iki kenar birbirine karışıyor olabilir "
                     "(odağı iyileştirin veya büyütmeyi artırın)")
    offset = math.hypot(fi.cx - fo.cx, fi.cy - fo.cy)
    return RingThickness((float(icx), float(icy)), tuple(float(a) for a in np.degrees(ang)),
                         tuple(float(x) for x in t), tuple(float(x) for x in u), n_rays, n_ok,
                         float(tm[i_min]), float(np.nanmin(t)), float(np.degrees(ang[i_min])),
                         t_max, float(np.nanmean(t)), u_min, u_mean,
                         (float(fi.cx), float(fi.cy), float(fi.r)), (float(fo.cx), float(fo.cy), float(fo.r)),
                         float(offset), sig, {}, tuple(notes), bool(inner_envelope))


def thickness_in_mm(rt: RingThickness, scale, at: tuple[float, float] | None = None) -> RingThickness:
    """Kalınlık değerlerini mm'ye çevirir (``scale``: ``ScaleCalibration``; doğrulanmamışsa TAHMİNİ notu)."""
    from dataclasses import replace

    from uncertainty.engine import length_uncertainty

    if scale is None:
        return rt
    at = at or rt.center_px
    out: dict[str, Any] = {"calibration_id": scale.calibration_id, "validated": bool(scale.is_validated)}
    notes = list(rt.notes)
    for key, val, u in (("t_min", rt.t_min_px, rt.u_t_min_px), ("t_mean", rt.t_mean_px, rt.u_t_mean_px),
                        ("t_max", rt.t_max_px, None), ("center_offset", rt.center_offset_px, None)):
        lu = length_uncertainty(val, u, scale, at=at)
        out[f"{key}_mm"] = lu.value_mm
        out[f"{key}_U_mm"] = lu.U_mm if u is not None else None
        if key == "t_min":
            notes += [n for n in lu.notes if n not in notes]
            out["budget_t_min"] = lu.as_dict()
    out["profile_mm"] = [None if not math.isfinite(t) else t * lu.k_mm for t in rt.thickness_px]
    if not scale.is_validated:
        notes.append("TAHMİNİ: doğrulanmış kalibrasyon yok (hızlı ölçek)")
    return replace(rt, mm=out, notes=tuple(notes))
