"""Uç kesit analizi: damar sayısı, damar ve iletken çapları, damar renkleri, katalog eşleştirme.

Yöntem (Qt'siz):

1. **Dış kılıf:** yuvarlak nesne dedektörünün en büyük nesnesi (alt-piksel kenar uydurma).
2. **Damar adayları:** kılıfın içinde (a) Hough çemberleri, (b) metal iletken lekeleri (bakır:
   turuncu ton; alüminyum: düşük doygunluklu parlak). Her aday ``measure_candidate`` ile
   alt-piksel kenar uydurmasıyla ölçülür; eşmerkezli iç kenar iletkenin sınırıdır.
3. **Seçim:** kılıf içinde kalan, birbirine binmeyen (merkez uzaklığı ≥ 0,8·(r1+r2)) en iyi
   destekli çemberler. Damar sayısı = seçilen çember sayısı.
4. **Renk:** yalıtım halkasının ortalama rengi TS HD 308 adlarına (kahverengi, siyah, gri, mavi,
   yeşil-sarı …) en yakın renk olarak eşlenir; ışık rengine bağlıdır, yalnızca bilgi amaçlıdır.
5. **Katalog:** damar sayısı tutan kayıtlar; ölçek varsa dış çap tutarlılık skoru; iletken çapından
   geometrik alan A = π·d²/4 ve uyumlu anma kesitleri (çok telli iletkende dolgu oranı bilinmez:
   0,70·A … 1,0·A aralığı varsayımdır).

6. **Faz 4 (v0.21):** iletken yapısı (dolu / telli, tel sayısı, metal alanı — ``cross_section.conductor``)
   ve her damarda yalıtım kalınlığı: iletken merkezinden 360 ışın, alt piksel ESF kenarları, en ince /
   ortalama / en kalın, eş merkezlilik (``measurement.radial_thickness``). Telli iletkende kalınlık dış
   tellerin zarfından ölçülür; alan, tel sayısı biliniyorsa n·π·d²/4 olarak verilir.

Sınırlar: sektör (dilim) biçimli iletkenler ve ekranlı/zırhlı OG kesitleri bu sürümde
desteklenmez; yalnızca yuvarlak damarlar. Sonuçlar en fazla LOW_CONFIDENCE'tır.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from core.status import MeasurementStatus
from measurement.edge_subpixel import refine_circle
from core.types import UNIT_MM, UNIT_PX, MeasuredValue
from image_processing.round_detector import (
    Candidate,
    RoundObject,
    detect_round_objects,
    gradient_magnitude,
    measure_candidate,
)

COVERAGE_K = 2.0
ESTIMATED_CORE_METHOD = "kesit_damar_komsu_mesafe_v1"
CORE_R_RANGE = (0.07, 0.58)       # damar yarıçapı / dış yarıçap
MIN_CORE_SUPPORT = 0.5

# Damar renk adları (TS HD 308) — BGR referansları; aydınlatmaya bağlı, yalnızca bilgi amaçlı
COLOR_REFS_BGR = {
    "kahverengi": (30, 60, 110), "siyah": (35, 35, 35), "gri": (140, 140, 140), "mavi": (170, 90, 30),
    "yeşil-sarı": (40, 190, 170), "kırmızı": (40, 40, 180), "beyaz": (225, 225, 225),
}

# IEC 60228 anma kesit serisi (mm²) — yalnızca seri adları; boyut verisi değildir
NOMINAL_SECTIONS = (0.5, 0.75, 1.0, 1.5, 2.5, 4, 6, 10, 16, 25, 35, 50, 70, 95, 120, 150, 185, 240, 300, 400,
                    500, 630, 800, 1000)
FILL_RANGE = (0.70, 1.0)


@dataclass(frozen=True)
class CoreMeasurement:
    index: int
    center_px: tuple[float, float]
    core_diameter: MeasuredValue          # yalıtım dahil damar çapı
    conductor_diameter: MeasuredValue     # iletken çapı (görünürse)
    color: str | None
    support: float
    conductor_area_mm2: float | None = None       # geometrik, π·d²/4 (yalnızca mm ölçekte)
    compatible_sections: tuple[float, ...] = ()   # dolgu varsayımıyla uyumlu anma kesitleri
    # Faz 4 (v0.21)
    insulation: dict | None = None                # measurement.radial_thickness.RingThickness.as_dict()
    conductor_structure: dict | None = None       # cross_section.conductor.ConductorStructure.as_dict()
    metal_area_mm2: float | None = None           # telli: n·π·d_tel²/4, dolu: π·d²/4
    area_basis: str = "ZARF_DOLGU_VARSAYIMI"      # METAL_TEL_SAYISI | DOLU | ZARF_DOLGU_VARSAYIMI

    def as_dict(self) -> dict[str, Any]:
        def mv(m):
            return {"value": m.value, "unit": m.unit, "status": m.status.value, "U": m.expanded_uncertainty,
                    "calibration_id": m.calibration_id}
        return {"index": self.index, "center_px": list(self.center_px), "core_diameter": mv(self.core_diameter),
                "conductor_diameter": mv(self.conductor_diameter), "color": self.color, "support": self.support,
                "conductor_area_mm2": self.conductor_area_mm2,
                "compatible_sections": list(self.compatible_sections), "insulation": self.insulation,
                "conductor_structure": self.conductor_structure, "metal_area_mm2": self.metal_area_mm2,
                "area_basis": self.area_basis}


@dataclass(frozen=True)
class CatalogSectionMatch:
    id: str
    designation: str
    construction: str
    core_count: int | None
    cross_section_mm2: float | None
    od_score: float | None            # dış çap tutarlılığı (ölçek varsa), olasılık değildir
    core_count_ok: bool | None
    section_ok: bool | None           # iletken alanı uyumlu mu (ölçek varsa)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class CrossSectionResult:
    status: MeasurementStatus
    outer_center_px: tuple[float, float] | None
    outer_diameter: MeasuredValue | None
    outer_diameter_px: float | None
    n_cores: int | None
    cores: tuple[CoreMeasurement, ...]
    catalog_matches: tuple[CatalogSectionMatch, ...] = ()
    warnings: tuple[str, ...] = ()
    processing_ms: float = 0.0
    scale_id: str | None = None
    core_count_status: MeasurementStatus = MeasurementStatus.NOT_ATTEMPTED
    sheath: dict | None = None                    # Faz 5: dış kılıf kalınlığı (RingThickness.as_dict())

    # ---- v0.31: HD 308 renk kodu, altı noktalı kalınlık, iletken sınıfı (türetilmiş; ek ölçüm yapmaz)
    @property
    def core_code(self):
        from cross_section.core_code import core_code
        return core_code([c.color for c in self.cores]) if self.cores else None

    def six_points(self) -> dict:
        from cross_section.six_point import from_ring_dict
        out = {"cores": [], "sheath": None}
        for c in self.cores:
            sp = from_ring_dict(c.insulation)
            out["cores"].append(sp.as_dict() if sp is not None else None)
        sp = from_ring_dict(self.sheath)
        out["sheath"] = sp.as_dict() if sp is not None else None
        return out

    def conductor_class(self, designation: str | None = None):
        from catalog.conductor_class import conductor_class
        kinds = [c.conductor_structure.get("kind") for c in self.cores if c.conductor_structure]
        kind = kinds[0] if kinds and all(k == kinds[0] for k in kinds) else None
        return conductor_class(designation, kind)

    def summary_tr(self) -> str:
        if self.n_cores is None:
            return "Kesit: " + (self.warnings[-1] if self.warnings else self.status.message_tr)
        od = self.outer_diameter
        unit = od.unit if od is not None and od.value is not None else "px"
        odv = od.value if od is not None and od.value is not None else self.outer_diameter_px
        lines = [f"Damar sayısı: {self.n_cores} (düşük güvenli, doğrulanmamış)",
                 f"Dış çap: {odv:.2f} {unit}"]
        for c in self.cores:
            cd, kd = c.core_diameter, c.conductor_diameter
            t = f"Damar {c.index}: {c.color or 'renk ?'}, damar Ø {cd.value:.2f} {cd.unit}"
            if cd.method == ESTIMATED_CORE_METHOD:
                t += " (TAHMİNİ: komşu damar uzaklığından)"
            t += f", iletken Ø {kd.value:.2f} {kd.unit}" if kd.value is not None else ", iletken Ø görünmüyor"
            cs = c.conductor_structure
            if cs is not None:
                t += f", iletken {cs['kind_tr']}"
                if cs.get("n_strands") and cs["kind"] == "TELLI":
                    t += f" ({cs['n_strands']} tel)"
            if c.metal_area_mm2 is not None and c.area_basis != "ZARF_DOLGU_VARSAYIMI":
                t += f", metal kesit {c.metal_area_mm2:.2f} mm²"
                if c.compatible_sections:
                    t += " (uyumlu anma kesitleri: " + ", ".join(f"{s:g}" for s in c.compatible_sections) + ")"
            elif c.conductor_area_mm2 is not None:
                t += f", geometrik alan {c.conductor_area_mm2:.1f} mm²"
                if c.compatible_sections:
                    t += " (uyumlu anma kesitleri: " + ", ".join(f"{s:g}" for s in c.compatible_sections) + ")"
            lines.append(t)
            ins = c.insulation
            if ins is not None:
                mmd = ins.get("mm") or {}
                if mmd.get("t_min_mm") is not None:
                    u = mmd.get("t_min_U_mm")
                    lines.append(f"   Yalıtım kalınlığı: en ince {mmd['t_min_mm']:.3f} mm"
                                 + (f" (± {u:.3f}, k=2)" if u is not None else "")
                                 + f", ortalama {mmd['t_mean_mm']:.3f}, en kalın {mmd['t_max_mm']:.3f} mm; "
                                 f"eş merkezlilik %{ins['concentricity'] * 100:.0f}")
                else:
                    lines.append(f"   Yalıtım kalınlığı: en ince {ins['t_min_px']:.2f} px, ortalama "
                                 f"{ins['t_mean_px']:.2f}, en kalın {ins['t_max_px']:.2f} px; eş merkezlilik "
                                 f"%{ins['concentricity'] * 100:.0f} (ölçek yok)")
        sh = self.sheath
        if sh is not None:
            mmd = sh.get("mm") or {}
            if mmd.get("t_min_mm") is not None:
                u = mmd.get("t_min_U_mm")
                lines.append(f"Dış kılıf kalınlığı: en ince {mmd['t_min_mm']:.3f} mm"
                             + (f" (± {u:.3f}, k=2)" if u is not None else "")
                             + f", ortalama {mmd['t_mean_mm']:.3f}, en kalın {mmd['t_max_mm']:.3f} mm")
            else:
                lines.append(f"Dış kılıf kalınlığı: en ince {sh['t_min_px']:.2f} px, ortalama {sh['t_mean_px']:.2f}, "
                             f"en kalın {sh['t_max_px']:.2f} px (ölçek yok)")
        cc = self.core_code
        if cc is not None:
            lines.append(cc.text_tr())
        sp = self.six_points()
        for i, d in enumerate(sp["cores"], start=1):
            if d and d["mean"] is not None:
                vals = ", ".join("—" if v is None else f"{v:.2f}" for v in d["values"])
                lines.append(f"   Damar {i} yalıtımı, 6 nokta (IEC 60811-201 düzeni, {d['unit']}): {vals}; ortalama "
                             f"{d['mean']:.3f}, en küçük {d['min']:.3f}")
        if sp["sheath"] and sp["sheath"]["mean"] is not None:
            d = sp["sheath"]
            vals = ", ".join("—" if v is None else f"{v:.2f}" for v in d["values"])
            lines.append(f"Dış kılıf, 6 nokta (IEC 60811-202 düzeni, {d['unit']}): {vals}; ortalama {d['mean']:.3f}, "
                         f"en küçük {d['min']:.3f}")
        ccl = self.conductor_class()
        if ccl.classes:
            lines.append(ccl.text_tr())
        if self.catalog_matches:
            top = [m for m in self.catalog_matches if m.core_count_ok][:5]
            if top:
                lines.append("Katalogda damar sayısı tutan kayıtlar: " + "; ".join(
                    m.designation + (f" (çap skoru %{m.od_score * 100:.0f})" if m.od_score is not None else "")
                    for m in top))
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        od = self.outer_diameter
        return {"status": self.status.value, "n_cores": self.n_cores, "core_count_status": self.core_count_status.value,
                "outer_center_px": list(self.outer_center_px) if self.outer_center_px else None,
                "outer_diameter_px": self.outer_diameter_px,
                "outer_diameter": None if od is None else {"value": od.value, "unit": od.unit, "status": od.status.value,
                                                           "U": od.expanded_uncertainty,
                                                           "calibration_id": od.calibration_id},
                "cores": [c.as_dict() for c in self.cores],
                "catalog_matches": [m.as_dict() for m in self.catalog_matches[:20]],
                "warnings": list(self.warnings), "processing_ms": self.processing_ms, "scale_id": self.scale_id,
                "sheath": self.sheath,
                "core_code": self.core_code.as_dict() if self.core_code is not None else None,
                "six_point": self.six_points(),
                "conductor_class": {"classes": list(self.conductor_class().classes),
                                    "basis": self.conductor_class().basis, "note": self.conductor_class().note}}


# ---------------------------------------------------------------------------

def _to_unit(px_value: float | None, u_px: float | None, k: float | None, scale_id: str | None, method: str,
             status: MeasurementStatus = MeasurementStatus.LOW_CONFIDENCE, scale=None) -> MeasuredValue:
    """px → mm. ``scale`` (``ScaleCalibration``) verilirse mutlak çap ``scale.convert`` ile çevrilir: pim
    regresyonunun sabit terimi b ve parametre belirsizliği dahil (v0.15)."""
    if px_value is None:
        return MeasuredValue.not_measured(MeasurementStatus.NOT_VISIBLE, method, unit=UNIT_PX)
    if scale is not None:
        v, u, extra = scale.convert(px_value, u_px)
        note = (f"Pim regresyonu ({scale.calibration_id}); kesit/damar yöntemi gerçek numuneyle doğrulanmadı"
                if scale.is_validated else "TAHMİNİ: tek referanslı hızlı ölçek; doğrulanmış kalibrasyon değildir.")
        return MeasuredValue(v, UNIT_MM, MeasurementStatus.LOW_CONFIDENCE, method, std_uncertainty=u,
                             expanded_uncertainty=None if u is None else COVERAGE_K * u,
                             coverage_factor=None if u is None else COVERAGE_K, calibration_id=scale.calibration_id,
                             notes=(note, *extra))
    if k is None:
        return MeasuredValue(px_value, UNIT_PX, status, method, std_uncertainty=u_px,
                             expanded_uncertainty=None if u_px is None else COVERAGE_K * u_px,
                             coverage_factor=None if u_px is None else COVERAGE_K)
    u = None if u_px is None else u_px * k
    return MeasuredValue(px_value * k, UNIT_MM, MeasurementStatus.LOW_CONFIDENCE, method, std_uncertainty=u,
                         expanded_uncertainty=None if u is None else COVERAGE_K * u,
                         coverage_factor=None if u is None else COVERAGE_K, calibration_id=scale_id,
                         notes=("TAHMİNİ: tek referanslı hızlı ölçek; doğrulanmış kalibrasyon değildir.",))


METHOD_V2 = "kesit_esf_lm_egrilik_v2"
# Dış kılıf kesitte ince bir halkadır: dış kenarın hemen içinde ikinci bir basamak (kılıf → dolgu/damar) var.
# v0.18'de tek basamaklı ESF bunu ayıramadığı için kapalıydı (σ=4 px: +0.7 → +2.1 px). v0.19 (Faz 2): içeride
# komşu kenar bilgisiyle iki basamaklı ESF denenir; sentetikte σ=4 px'te +0.69 → +0.08 px (benchmark aracı).
REFINE_OUTER_JACKET = True


def _refine_circle(gray_f: np.ndarray, cx: float, cy: float, r: float, neighbour_side: int = 0):
    """Ölçüm çekirdeğiyle iyileştirme; tutarsızsa (yarıçap %5 / 2 px'ten fazla kayarsa) None → eski sonuç kalır."""
    ref = refine_circle(gray_f, cx, cy, r, n_rays=90, neighbour_side=neighbour_side)
    if ref is None or abs(ref.r50 - r) > max(2.0, 0.05 * r) or math.hypot(ref.cx - cx, ref.cy - cy) > 0.1 * r:
        return None
    return ref


def _fit_u(fit) -> float | None:
    n = len(fit.points)
    return fit.residual_std / math.sqrt(n) if n > 3 else None


def _color_name(bgr: np.ndarray) -> str:
    best, bd = None, 1e9
    lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    for name, ref in COLOR_REFS_BGR.items():
        rl = cv2.cvtColor(np.uint8([[ref]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        d = float(np.linalg.norm(lab - rl))
        if d < bd:
            best, bd = name, d
    return best


def _ring_color(img_bgr: np.ndarray, cx, cy, r_out, r_in) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(xx - cx, yy - cy)
    m = (d < r_out * 0.95) & (d > max(r_in * 1.08, r_out * 0.6) if r_in else d > r_out * 0.75)
    if not m.any():
        return np.zeros(3)
    return np.median(img_bgr[m], axis=0)


def _hough_candidates(gray: np.ndarray, cx, cy, R) -> list[Candidate]:
    g = cv2.GaussianBlur(gray, (0, 0), 1.5)
    rmin, rmax = int(CORE_R_RANGE[0] * R), int(CORE_R_RANGE[1] * R)
    out = []
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(4, rmin), param1=120, param2=22,
                               minRadius=max(4, rmin), maxRadius=rmax)
    if circles is not None:
        for x, y, r in circles[0][:40]:
            if math.hypot(x - cx, y - cy) + 0.5 * r < 0.98 * R:
                out.append(Candidate(float(x), float(y), float(r), "HOUGH"))
    return out


def _expand(grad, o: RoundObject, lo: float, hi: float, limit_r: float | None = None,
            limit_c: tuple[float, float] | None = None, min_peak: float = 4.0) -> RoundObject | None:
    """Aynı merkezli, daha büyük bir kenar var mı? (ör. iletken sanılan çemberin dışındaki yalıtım)"""
    (ox, oy), r = o.outer.center, o.outer.major / 2
    if limit_r is not None:   # arama, kılıfın içinde kalsın (kılıf kenarı "damar" seçilmesin)
        hi = min(hi, 0.97 * (limit_r - math.hypot(ox - limit_c[0], oy - limit_c[1])) / r)
        if hi <= lo:
            return None
    mid = r * (lo + hi) / 2
    big = measure_candidate(grad, Candidate(ox, oy, mid, "GENISLET"), 0, search=(lo * r / mid, hi * r / mid),
                            min_peak=min_peak, noise_q=25.0 if min_peak < 4.0 else 50.0)
    if big is None:
        return None
    (bx, by), br = big.outer.center, big.outer.major / 2
    if br < lo * r * 0.98 or math.hypot(bx - ox, by - oy) > 0.1 * r or big.outer.minor / big.outer.major < 0.8:
        return None
    if limit_r is not None and math.hypot(bx - limit_c[0], by - limit_c[1]) + br > 1.02 * limit_r:
        return None
    return big


def analyze_cross_section(image: np.ndarray, mm_per_px: float | None = None, scale_id: str | None = None,
                          catalog=None, expected_cores: int | None = None, scale=None,
                          insulation: bool = True) -> CrossSectionResult:
    """``image`` BGR (renk için) veya gri. ``catalog``: ``catalog.cable_catalog.Catalog`` (isteğe bağlı).

    ``scale``: ``ScaleCalibration`` (v0.15). Verilirse ``mm_per_px``/``scale_id`` ondan alınır ve çaplar
    regresyonla (D = a·px + b) çevrilir. Verilmezse eski davranış (yalnızca a).

    ``insulation``: damar yalıtım kalınlığı + iletken yapısı (Faz 4) ve dış kılıf kalınlığı (Faz 5)."""
    if scale is not None:
        mm_per_px, scale_id = scale.mm_per_px, scale.calibration_id
    t0 = time.perf_counter()
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    method = "kesit_damar_altpiksel_v1"
    warnings: list[str] = []

    def done(status, **kw):
        return CrossSectionResult(status=status, warnings=tuple(warnings), scale_id=scale_id,
                                  processing_ms=(time.perf_counter() - t0) * 1000, **kw)

    # Renk kenarları: mavi yalıtım / gri dolgu, gri yalıtım / bakır gibi sınırlar griye çevrilince
    # neredeyse kaybolur. Kanal başına gradyanın en büyüğü kullanılır.
    grad = np.maximum.reduce([gradient_magnitude(bgr[..., i]) for i in range(3)]) if image.ndim == 3 \
        else gradient_magnitude(gray)
    objs = detect_round_objects(gray, max_objects=8, grad=grad)
    objs = [o for o in objs if o.outer_d.value is not None]
    if not objs:
        warnings.append("Kablo kesiti (yuvarlak dış kılıf) bulunamadı")
        return done(MeasurementStatus.CABLE_NOT_FOUND, outer_center_px=None, outer_diameter=None,
                    outer_diameter_px=None, n_cores=None, cores=())
    outer = max(objs, key=lambda o: o.outer.major)
    # Koyu kılıf + koyu zemin: dedektör iç yatak sınırını dış çap sanabilir; dışta eşmerkezli kenar ara
    for _ in range(2):
        big = _expand(grad, outer, 1.08, 1.45)
        if big is None or big.outer.support < 0.6:
            break
        warnings.append("Dış kılıf zemine göre düşük kontrastlı; dış kenar eşmerkezli aramayla bulundu")
        outer = big
    (cx, cy), D = outer.outer.center, outer.outer.major
    R = D / 2
    # Bulunan dış sınırın hemen dışı zeminle aynı değilse dışta başka bir katman (kılıf) vardır
    hh, ww = gray.shape
    yy, xx = np.ogrid[:hh, :ww]
    dist = np.hypot(xx - cx, yy - cy)
    ring_out = gray[(dist > 1.04 * R) & (dist < 1.15 * R)]
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if ring_out.size and abs(float(np.median(ring_out)) - float(np.median(border))) > 8:
        warnings.append("Dış sınırın dışında zeminden farklı bir katman var: dış kılıf zeminle düşük kontrastlı "
                        "olabilir, bulunan dış çap küçük çıkabilir. Kesiti açık renkli düz bir zemine koyun.")
    # CVA 1.0 ölçüm çekirdeği: ESF kenarları + geometrik çember + bulanıklık eğrilik düzeltmesi
    gray_f = gray.astype(np.float32)
    od_u = _fit_u(outer.outer)
    od_method = method
    ref = _refine_circle(gray_f, cx, cy, R, neighbour_side=-1) if REFINE_OUTER_JACKET else None
    if ref is not None:
        cx, cy, R = ref.cx, ref.cy, ref.r
        D = 2 * R
        od_u = ref.u_diameter if ref.u_diameter is not None else od_u
        od_method = METHOD_V2
    od = _to_unit(D, od_u, mm_per_px, scale_id, od_method, scale=scale)
    sheath = _sheath(gray_f, (cx, cy, R), scale, mm_per_px, scale_id, warnings) if insulation else None

    # --- damar analizi (v0.7): küçültülmüş görüntüde, sonra tam çözünürlüğe çevrilir
    found, core_notes = _find_cores(bgr, objs, outer, cx, cy, R)
    warnings.extend(core_notes)

    cores = []
    for i, fc in enumerate(found, 1):
        ox, oy, r = fc.cx, fc.cy, fc.r
        core_u, core_method = fc.u_d, method
        cond_r, cond_u, cond_method = fc.cond_r, fc.cond_u_d, method
        if not fc.estimated:
            ref = _refine_circle(gray_f, ox, oy, r)
            if ref is not None:
                ox, oy, r = ref.cx, ref.cy, ref.r
                core_u = ref.u_diameter if ref.u_diameter is not None else core_u
                core_method = METHOD_V2
        ccx, ccy = ox, oy
        if cond_r is not None and 0.3 < cond_r / r < 0.95:
            ref = _refine_circle(gray_f, ox, oy, cond_r)
            if ref is not None and math.hypot(ref.cx - ox, ref.cy - oy) < 0.5 * r:
                cond_r = ref.r
                ccx, ccy = ref.cx, ref.cy
                cond_u = ref.u_diameter if ref.u_diameter is not None else cond_u
                cond_method = METHOD_V2
        kd_px = 2 * cond_r if cond_r is not None and 0.3 < cond_r / r < 0.95 else None
        col = fc.color
        core_mv = _to_unit(2 * r, core_u, mm_per_px, scale_id, core_method, scale=scale)
        if fc.estimated:
            core_mv = replace(core_mv, method=ESTIMATED_CORE_METHOD, notes=core_mv.notes + (
                "TAHMİNİ: damar yalıtım sınırı görülmedi; çap, damarların birbirine değdiği varsayımıyla "
                "komşu damar merkez uzaklığından çıkarıldı.",))
        kd = _to_unit(kd_px, cond_u if kd_px is not None else None, mm_per_px, scale_id, cond_method, scale=scale)
        area = secs = None
        if kd.unit == UNIT_MM and kd.value is not None:
            area = math.pi * kd.value ** 2 / 4
            secs = tuple(s for s in NOMINAL_SECTIONS if FILL_RANGE[0] * area <= s <= FILL_RANGE[1] * area)
        ins_d = cs_d = metal = None
        basis = "ZARF_DOLGU_VARSAYIMI"
        if insulation and kd_px is not None:
            ins_d, cs_d, metal, secs2, basis, notes4 = _faz4_core(bgr, gray_f, (ccx, ccy, kd_px / 2),
                                                                   None if fc.estimated else (ox, oy, r),
                                                                   scale, mm_per_px, scale_id, i)
            warnings.extend(notes4)
            if basis != "ZARF_DOLGU_VARSAYIMI":
                secs = secs2
        cores.append(CoreMeasurement(i, (float(ox), float(oy)), core_mv, kd, col, float(fc.support), area,
                                     secs or (), ins_d, cs_d, metal, basis))
    n = len(cores) if cores else None
    if n is None:
        warnings.append("Kılıfın içinde damar bulunamadı (tek damarlı/dolu kesit, odak veya ışık sorunu olabilir)")
    if mm_per_px is None:
        warnings.append("Ölçek yok: çaplar piksel olarak verildi; iletken alanı ve kesit karşılaştırması yapılamaz.")
    if any(c.conductor_diameter.value is None for c in cores):
        warnings.append("Bazı damarlarda iletken sınırı bulunamadı")
    if expected_cores is not None and n is not None and n != expected_cores:
        warnings.append(f"Beklenen damar sayısı {expected_cores}, bulunan {n}")
    sizes = [c.core_diameter.value for c in cores]
    if len(sizes) >= 2 and min(sizes) < 0.85 * max(sizes):
        warnings.append("Damarlar farklı boyutta (ör. küçültülmüş nötr: 3x…+…)")

    matches = _catalog_matches(catalog, n, od, cores) if catalog is not None else ()
    return done(MeasurementStatus.LOW_CONFIDENCE if n else MeasurementStatus.LOW_CONFIDENCE,
                outer_center_px=(float(cx), float(cy)), outer_diameter=od, outer_diameter_px=float(D), n_cores=n,
                cores=tuple(cores), catalog_matches=matches,
                core_count_status=MeasurementStatus.LOW_CONFIDENCE if n else MeasurementStatus.NOT_VISIBLE,
                sheath=sheath)


def _scale_for(scale, mm_per_px, scale_id):
    if scale is not None:
        return scale
    if mm_per_px is None:
        return None
    from calibration.scale_model import ScaleCalibration, ShapeKind

    return ScaleCalibration(mm_per_px, scale_id or "HIZLI", ShapeKind.ROUND)


def _sheath(gray_f, outer, scale, mm_per_px, scale_id, warnings: list[str]) -> dict | None:
    """Faz 5: dış kılıf kalınlığı (360 ışın). Bulunamazsa uyarı yazılır, None döner (0 yazılmaz)."""
    from measurement.radial_thickness import ThicknessError, sheath_thickness, thickness_in_mm

    try:
        rt = sheath_thickness(gray_f, outer)
    except ThicknessError as exc:
        warnings.append(f"Dış kılıf kalınlığı ölçülemedi: {exc}")
        return None
    rt = thickness_in_mm(rt, _scale_for(scale, mm_per_px, scale_id))
    return rt.as_dict()


def _faz4_core(bgr, gray_f, conductor, core, scale, mm_per_px, scale_id, index):
    """İletken yapısı + yalıtım kalınlığı (Faz 4). Dönüş: (yalıtım, yapı, metal alan mm², kesitler, temel, notlar)."""
    from cross_section.conductor import analyze_conductor, structure_in_mm
    from measurement.radial_thickness import ThicknessError, ring_thickness, thickness_in_mm

    notes: list[str] = []
    sc = _scale_for(scale, mm_per_px, scale_id)
    cx, cy, rc = conductor
    k_mm = None
    if sc is not None:
        k_mm, _n = sc.local_scale((cx, cy)) if sc.regression is None else (sc.mm_per_px, [])
    cs = analyze_conductor(bgr, cx, cy, rc)
    cs = structure_in_mm(cs, k_mm, NOMINAL_SECTIONS)
    metal = secs = None
    basis = "ZARF_DOLGU_VARSAYIMI"
    # Yalnız tel sayısı çözülmüş konsantrik iletkende metal alanı kesine yakındır. "DOLU" kararı bulanık bir
    # ince telli iletkende de çıkabilir (tel deseni görülmez): orada eski zarf + dolgu varsayımı (0,70–1,0) kalır.
    if cs.kind == "TELLI" and cs.metal_area_px2 is not None and k_mm is not None:
        metal = cs.mm["metal_area_mm2"]
        secs = tuple(cs.mm["compatible_sections"])
        basis = "METAL_TEL_SAYISI"
    ins = None
    if core is None:
        notes.append(f"Damar {index}: yalıtım dış sınırı görülmedi (TAHMİNİ damar); yalıtım kalınlığı ölçülmedi")
    else:
        try:
            rt = ring_thickness(gray_f, (cx, cy, rc), core,
                                inner_envelope=True if cs.kind in ("TELLI", "TELLI_DUZENSIZ") else None)
            rt = thickness_in_mm(rt, sc)
            ins = rt.as_dict()
        except ThicknessError as exc:
            notes.append(f"Damar {index}: yalıtım kalınlığı ölçülemedi ({exc})")
    return ins, cs.as_dict(), metal, secs, basis, notes


def _catalog_matches(catalog, n, od: MeasuredValue, cores) -> tuple[CatalogSectionMatch, ...]:
    from measurement.catalog_check import diameter_consistency_score

    out = []
    areas = [c.conductor_area_mm2 for c in cores if c.conductor_area_mm2 is not None]
    big = max(areas) if areas else None
    for e in catalog.entries:
        cc = getattr(e, "core_count", None)
        cs = getattr(e, "cross_section_mm2", None)
        cc_ok = None if (cc is None or n is None) else (cc == n)
        sec_ok = None
        if big is not None and cs is not None:
            sec_ok = FILL_RANGE[0] * big <= cs <= FILL_RANGE[1] * big
        s = None
        if od.unit == UNIT_MM and od.value is not None:
            s = diameter_consistency_score(od.value, od.expanded_uncertainty or 0.0, e)
        out.append(CatalogSectionMatch(e.id, e.designation, e.construction, cc, cs, s, cc_ok, sec_ok))

    def key(m):
        return (-(m.core_count_ok is True), -(m.section_ok is True), -(m.od_score or 0.0), m.designation)
    return tuple(sorted(out, key=key))


def draw_cross_section_overlay(image: np.ndarray, res: CrossSectionResult) -> np.ndarray:
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    t = max(1, out.shape[1] // 500)
    if res.outer_center_px and res.outer_diameter_px:
        cx, cy = res.outer_center_px
        cv2.circle(out, (int(cx), int(cy)), int(res.outer_diameter_px / 2), (0, 220, 255), 2 * t, cv2.LINE_AA)
    for c in res.cores:
        x, y = c.center_px
        rp = _px(c.core_diameter, res) / 2
        est = c.core_diameter.method == ESTIMATED_CORE_METHOD
        if est:   # tahmini damar sınırı: kesikli turuncu
            for a0 in range(0, 360, 20):
                cv2.ellipse(out, (int(x), int(y)), (int(rp), int(rp)), 0, a0, a0 + 10, (0, 140, 255), 2 * t, cv2.LINE_AA)
        else:
            cv2.circle(out, (int(x), int(y)), int(rp), (60, 230, 60), 2 * t, cv2.LINE_AA)
        if c.conductor_diameter.value is not None:
            kp = rp * c.conductor_diameter.value / c.core_diameter.value
            cv2.circle(out, (int(x), int(y)), int(kp), (255, 140, 40), t, cv2.LINE_AA)
        ins = c.insulation
        if ins is not None:          # Faz 4: en ince yalıtım noktası (iletken merkezinden ışın)
            (ix, iy), a = ins["center_px"], math.radians(ins["t_min_angle_deg"])
            r_in = ins["inner_fit"][2]
            p0 = (ix + r_in * math.cos(a), iy + r_in * math.sin(a))
            p1 = (ix + (r_in + ins["t_min_px"]) * math.cos(a), iy + (r_in + ins["t_min_px"]) * math.sin(a))
            cv2.line(out, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))),
                     (0, 0, 255), 2 * t, cv2.LINE_AA)
        cv2.putText(out, str(c.index), (int(x) - 6 * t, int(y) + 6 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * t,
                    (255, 255, 255), 2 * t, cv2.LINE_AA)
    if res.n_cores:
        cv2.putText(out, f"{res.n_cores} damar", (10, 30 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * t, (0, 255, 255),
                    2 * t, cv2.LINE_AA)
    return out


def _px(mv: MeasuredValue, res: CrossSectionResult) -> float:
    """Çizim için değeri px'e geri çevir."""
    if mv.unit == UNIT_PX or res.outer_diameter is None or res.outer_diameter.unit != UNIT_MM:
        return mv.value
    k = res.outer_diameter.value / res.outer_diameter_px
    return mv.value / k


# ---------------------------------------------------------------------------
# v0.7 damar bulucu
# ---------------------------------------------------------------------------
#
# v0.6'nın gerçek 3x2,5 kabloda yalnızca 1 damar bulmasının nedeni (kullanıcı ekran görüntüsü:
# dış 1053 px, "damar" 593 px): damar demetini çevreleyen dolgu/yatak sınırı, tek tek damarlardan
# daha güçlü ve daha tam bir çember kenarı veriyordu. Seçim açgözlüydü (en güçlü çember önce) ve
# "başka bir damarın içinde kalan çember iletkendir" kuralı, zarfın içindeki üç gerçek damarı sildi.
#
# Yeni yaklaşım:
# 1. Damar analizi kablo çapı ≈ CORE_ANALYSIS_D px olacak şekilde küçültülmüş kırpıntıda yapılır
#    (1053 px'lik kesitte ~4–6 kat hızlı; sonuçlar tam çözünürlüğe geri çevrilir).
# 2. Aday kaynakları: Hough, iletken (bakır/alüminyum) lekeleri (beyaz dengesi düzeltilmiş Lab),
#    renk kümeleri (yalıtım renkleri), yoğun dizilim hipotezleri (n = 2…5 birbirine değen damar),
#    dedektörün iç nesneleri.
# 3. **Zarf reddi:** içinde birbirine binmeyen en az iki aday çember bulunan çember damar değildir.
# 4. Yalıtım sınırı görünmeyen damarda (iletken bulundu, yalıtım kenarı zayıf) damar çapı, komşu
#    damar merkez uzaklığından çıkarılır ve TAHMİNİ olarak işaretlenir.

CORE_ANALYSIS_D = 520.0
CORE_MIN_PEAK = 2.0


@dataclass
class FoundCore:
    cx: float
    cy: float
    r: float
    u_d: float | None
    cond_r: float | None
    cond_u_d: float | None
    support: float
    estimated: bool = False
    color: str | None = None


def _white_balance(bgr: np.ndarray, cx, cy, R) -> np.ndarray:
    """Kılıf halkası (çoğunlukla gri/beyaz/siyah PVC) nötr kabul edilerek gri-dünya düzeltmesi."""
    h, w = bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(xx - cx, yy - cy)
    ring = bgr[(d > 0.86 * R) & (d < 0.97 * R)].astype(np.float32)
    if len(ring) < 50:
        return bgr
    med = np.median(ring, axis=0)
    if med.mean() < 50 or med.max() / max(med.min(), 1.0) > 1.6:   # koyu veya belirgin renkli kılıf
        return bgr
    gain = med.mean() / np.maximum(med, 1.0)
    return np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def _lab(bgr: np.ndarray) -> np.ndarray:
    """L 0..100, a/b işaretli (float32)."""
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def _color_name_hue(bgr_med: np.ndarray) -> str:
    """Renk adı ton açısına göre (ışık şiddetinden daha az etkilenir). Yalnızca bilgi amaçlı."""
    L, a, b = _lab(np.uint8([[np.clip(bgr_med, 0, 255)]]))[0, 0]
    chroma = math.hypot(a, b)
    hue = math.degrees(math.atan2(b, a)) % 360
    if chroma < 13:
        return "siyah" if L < 30 else ("gri" if L < 78 else "beyaz")
    if 200 <= hue <= 310:
        return "mavi"
    if 85 <= hue < 200:
        return "yeşil-sarı"
    if (hue < 45 or hue > 330) and chroma > 45 and L > 30:
        return "kırmızı"
    if hue < 85 or hue > 330:
        return "kahverengi" if L < 62 else "turuncu/bakır"
    return _color_name(np.asarray(bgr_med, float))


def _metal_mask(bgr_wb: np.ndarray) -> np.ndarray:
    lab = _lab(bgr_wb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360
    copper = (hue > 30) & (hue < 80) & (chroma > 22) & (L > 45)
    alu = (chroma < 8) & (L > 78)
    return copper, alu


def _metal_candidates_v2(bgr_wb: np.ndarray, cx, cy, R) -> list[Candidate]:
    h, w = bgr_wb.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    inside = np.hypot(xx - cx, yy - cy) < 0.85 * R
    out = []
    copper, alu = _metal_mask(bgr_wb)
    k = max(3, int(R * 0.02) | 1)
    for m in (copper & inside, alu & inside):
        m8 = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m8)
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            rc = math.sqrt(area / math.pi)
            bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            if rc < 0.05 * R or rc > 0.45 * R or area < 0.5 * bw * bh:
                continue
            out.append(Candidate(float(cen[i][0]), float(cen[i][1]), rc, "ILETKEN", 1.0))
    return out


def _color_blob_candidates(bgr_wb: np.ndarray, cx, cy, R) -> list[Candidate]:
    """Yalıtım renklerinin kümeleri: her küme bileşeninin delikleri doldurulmuş hali bir damar adayıdır."""
    h, w = bgr_wb.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    inside = np.hypot(xx - cx, yy - cy) < 0.88 * R
    lab = _lab(cv2.GaussianBlur(bgr_wb, (0, 0), max(1.0, R * 0.01)))
    feat = np.dstack([lab[..., 0] * 0.6, lab[..., 1], lab[..., 2]])[inside].astype(np.float32)
    if len(feat) < 200:
        return []
    rng = np.random.default_rng(0)
    sample = feat[rng.choice(len(feat), min(6000, len(feat)), replace=False)]
    out = []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    for k in (4, 6):
        cv2.setRNGSeed(k)
        _, _, centers = cv2.kmeans(sample, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        d = ((feat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        lbl = np.full((h, w), -1, np.int32)
        lbl[inside] = np.argmin(d, axis=1)
        for j in range(k):
            m = (lbl == j).astype(np.uint8) * 255
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)          # dış kontur: delikler (iletken) dahil
                if area < math.pi * (0.1 * R) ** 2 or area > math.pi * (0.6 * R) ** 2:
                    continue
                (ex, ey), er = cv2.minEnclosingCircle(c)
                per = cv2.arcLength(c, True)
                circ = 4 * math.pi * area / per ** 2 if per > 0 else 0
                if circ < 0.6 or area < 0.55 * math.pi * er * er:
                    continue
                out.append(Candidate(float(ex), float(ey), float(math.sqrt(area / math.pi)), "RENK", circ))
    return out


def _packing_hypotheses(grad: np.ndarray, cx, cy, R) -> list[tuple[int, float, list[Candidate]]]:
    """n = 2…5 birbirine değen eşit damar dizilimi; her n için en iyi (zarf yarıçapı, açı).

    Skor: öngörülen damar çemberleri boyunca ortalama gradyan / iç bölge medyan gradyanı.
    Damarların birbirine ve zarfa değdiği noktalardaki örnekler (kenar orada görünmez) dışlanır.
    """
    h, w = grad.shape
    yy, xx = np.ogrid[:h, :w]
    inner = grad[np.hypot(xx - cx, yy - cy) < 0.9 * R]
    base = float(np.median(inner)) + 1e-3
    phi = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    out = []
    for n in (2, 3, 4, 5):
        sn = math.sin(math.pi / n)
        rhos = np.linspace(0.45 * R, 0.93 * R, 14)
        thetas = np.linspace(0, 2 * math.pi / n, 36, endpoint=False)
        RH, TH = np.meshgrid(rhos, thetas, indexing="ij")
        rc = RH * sn / (1 + sn)
        a = RH - rc
        xs, ys, ws = [], [], []
        for k in range(n):
            g = TH + 2 * math.pi * k / n
            ccx, ccy = cx + a * np.cos(g), cy + a * np.sin(g)
            # örnek açısı damar merkezine göre; komşu temas yönleri ve dış temas yönü dışlanır
            rel = (phi[None, None, :] - g[..., None]) % (2 * math.pi)
            contact = np.minimum.reduce([np.abs(((rel - c0 + math.pi) % (2 * math.pi)) - math.pi)
                                         for c0 in (0.0, math.pi / 2 + math.pi / n, 3 * math.pi / 2 - math.pi / n)])
            ws.append((contact > 0.35).astype(np.float32))
            xs.append(ccx[..., None] + rc[..., None] * np.cos(phi))
            ys.append(ccy[..., None] + rc[..., None] * np.sin(phi))
        X = np.concatenate(xs, axis=2).reshape(-1, n * len(phi)).astype(np.float32)
        Y = np.concatenate(ys, axis=2).reshape(-1, n * len(phi)).astype(np.float32)
        W = np.concatenate(ws, axis=2).reshape(-1, n * len(phi))
        vals = cv2.remap(grad, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # her damar için ayrı ortalama; en zayıf damar skoru belirler (bir damar boşta kalmasın)
        per_core = (vals * W).reshape(-1, n, len(phi)).sum(axis=2) / np.maximum(
            W.reshape(-1, n, len(phi)).sum(axis=2), 1)
        score = per_core.min(axis=1) / base
        j = int(np.argmax(score))
        i_r, i_t = np.unravel_index(j, RH.shape)
        rho, th = RH[i_r, i_t], TH[i_r, i_t]
        rcj, aj = rho * sn / (1 + sn), rho - rho * sn / (1 + sn)
        cands = [Candidate(cx + aj * math.cos(th + 2 * math.pi * k / n), cy + aj * math.sin(th + 2 * math.pi * k / n),
                           rcj, f"DIZILIM{n}", float(score[j])) for k in range(n)]
        out.append((n, float(score[j]), cands))
    return out


def _inside(q: RoundObject, o: RoundObject, tol: float = 1.05) -> bool:
    d = math.hypot(q.center[0] - o.center[0], q.center[1] - o.center[1])
    return d + q.radius <= tol * o.radius


def _overlap(p: RoundObject, q: RoundObject, k: float = 0.8) -> bool:
    return math.hypot(p.center[0] - q.center[0], p.center[1] - q.center[1]) < k * (p.radius + q.radius)


def _drop_envelopes(measured: list[RoundObject]) -> list[RoundObject]:
    keep = []
    for o in measured:
        inner = [q for q in measured if q is not o and 0.2 * o.radius < q.radius < 0.7 * o.radius
                 and _inside(q, o) and math.hypot(q.center[0] - o.center[0], q.center[1] - o.center[1]) > 0.2 * o.radius]
        disjoint: list[RoundObject] = []
        for q in sorted(inner, key=lambda q: -q.outer.support):
            if all(not _overlap(q, d) for d in disjoint):
                disjoint.append(q)
        if len(disjoint) < 2:
            keep.append(o)
    return keep


def _metal_fraction(copper_alu, cx, cy, r) -> float:
    h, w = copper_alu.shape
    x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
    y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    m = np.hypot(xx - cx, yy - cy) < 0.8 * r
    return float(copper_alu[y0:y1, x0:x1][m].mean()) if m.any() else 0.0


def _find_cores(bgr_full: np.ndarray, det_objs, outer_obj, cx_f, cy_f, R_f):
    notes: list[str] = []
    H, W = bgr_full.shape[:2]
    s = min(1.0, CORE_ANALYSIS_D / (2 * R_f))
    x0, y0 = max(0, int(cx_f - 1.08 * R_f)), max(0, int(cy_f - 1.08 * R_f))
    x1, y1 = min(W, int(cx_f + 1.08 * R_f) + 1), min(H, int(cy_f + 1.08 * R_f) + 1)
    crop = bgr_full[y0:y1, x0:x1]
    bgr = cv2.resize(crop, (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))),
                     interpolation=cv2.INTER_AREA) if s < 1 else crop.copy()
    sx = bgr.shape[1] / crop.shape[1]
    sy = bgr.shape[0] / crop.shape[0]
    cx, cy, R = (cx_f - x0) * sx, (cy_f - y0) * sy, R_f * sx

    def back(x, y):
        return x / sx + x0, y / sy + y0

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    wb = _white_balance(bgr, cx, cy, R)
    grad = np.maximum.reduce([gradient_magnitude(wb[..., i]) for i in range(3)])
    copper, alu = _metal_mask(wb)
    metal = (copper | alu).astype(np.float32)

    packing = _packing_hypotheses(grad, cx, cy, R)
    cands = _hough_candidates(gray, cx, cy, R) + _metal_candidates_v2(wb, cx, cy, R) \
        + _color_blob_candidates(wb, cx, cy, R)
    for _, _, pc in packing:
        cands += pc
    for o in det_objs:
        if o is not outer_obj and o.outer.major / 2 < CORE_R_RANGE[1] * R_f:
            cands.append(Candidate((o.outer.center[0] - x0) * sx, (o.outer.center[1] - y0) * sy,
                                   o.outer.major / 2 * sx, "DEDEKTOR"))
    measured: list[RoundObject] = []
    for i, c in enumerate(cands):
        o = measure_candidate(grad, c, i, search=(0.55, 1.35), min_peak=CORE_MIN_PEAK, noise_q=25.0)
        if o is None:
            continue
        r = o.radius
        if not (CORE_R_RANGE[0] * R <= r <= CORE_R_RANGE[1] * R):
            continue
        if math.hypot(o.center[0] - cx, o.center[1] - cy) + r > 1.02 * R or o.outer.support < MIN_CORE_SUPPORT:
            continue
        if o.outer.minor / o.outer.major < 0.8:
            continue
        measured.append(o)
    measured = _drop_envelopes(measured)

    def score(o):
        return o.outer.support * (1.0 + (0.3 if o.inner is not None else 0.0))

    chosen: list[RoundObject] = []
    for o in sorted(measured, key=score, reverse=True):
        if all(not _overlap(o, c) for c in chosen):
            chosen.append(o)
    chosen = [o for o in chosen if not any(c is not o and _inside(o, c) for c in chosen)]

    # iletken çemberi → dışında eşmerkezli yalıtım kenarı ara
    single = len(chosen) == 1 and math.hypot(chosen[0].center[0] - cx, chosen[0].center[1] - cy) < 0.1 * R
    r_max = 0.92 * R if single else CORE_R_RANGE[1] * R
    pairs = []   # (dış çember EdgeFit, iletken EdgeFit|None, yalıtım bulundu mu, metal mi)
    for o in chosen:
        is_metal = _metal_fraction(metal, o.center[0], o.center[1], o.radius) > 0.5
        big = _expand(grad, o, 1.2, 2.1, limit_r=R, limit_c=(cx, cy), min_peak=CORE_MIN_PEAK)
        thr = 0.4 if is_metal else MIN_CORE_SUPPORT
        if big is not None and big.outer.support >= thr and big.radius <= r_max and abs(big.outer.major - 2 * R) > 0.08 * R:
            pairs.append((big.outer, o.outer, True, False))
        elif is_metal:
            pairs.append((o.outer, o.outer, False, True))     # yalıtım görülmedi: sonra komşu mesafesi
        else:
            pairs.append((o.outer, o.inner, True, False))
    # iletken sınırı eksikse aynı damar için ölçülmüş diğer adaylardan (eşmerkezli küçük çember) al
    for i, (edge, cond, ins, mo) in enumerate(pairs):
        if cond is not None and cond is not edge:
            continue
        (ex, ey), r = edge.center, edge.major / 2
        best = None
        for q in measured:
            for e in (q.outer, q.inner):
                if e is None or math.hypot(e.center[0] - ex, e.center[1] - ey) > 0.1 * r:
                    continue
                if 0.3 * r < e.major / 2 < 0.93 * r and e.support >= 0.45 and (best is None or e.support > best.support):
                    best = e
        if best is not None:
            pairs[i] = (edge, best, ins, mo)
    final = []
    for p in sorted(pairs, key=lambda p: -p[0].support):
        (bx, by), br = p[0].center, p[0].major / 2
        if all(math.hypot(bx - f[0].center[0], by - f[0].center[1]) >= 0.8 * (br + f[0].major / 2) for f in final):
            final.append(p)

    # Dizilim hipotezi damar sayısını destekliyorsa ve bulunan damar sayısı daha azsa uyar
    best_pack = max(packing, key=lambda t: t[1]) if packing else None
    if best_pack is not None and best_pack[1] > 2.2 and len(final) < best_pack[0]:
        notes.append(f"Dizilim analizi {best_pack[0]} damarlı yapıya işaret ediyor, {len(final)} damar "
                     "ölçülebildi (odak/ışık sorunu olabilir)")

    # yalıtımı görülmeyen iletkenler: damar yarıçapı ≈ en yakın komşu merkez uzaklığının yarısı
    out: list[FoundCore] = []
    centers = [f[0].center for f in final]
    for k, (edge, cond, ins_found, metal_only) in enumerate(final):
        (ex, ey), r = edge.center, edge.major / 2
        estimated = False
        u_d = _fit_u(edge)
        if metal_only:
            others = [math.hypot(ex - c[0], ey - c[1]) for j, c in enumerate(centers) if j != k]
            if others and min(others) / 2 > 1.15 * r:
                r = min(others) / 2
                estimated = True
                u_d = None
        cond_r = cond.major / 2 if cond is not None else None
        ring_in = (cond_r or 0) * 1.12
        col = _color_name_hue(_ring_color(wb, ex, ey, r * (0.97 if not estimated else 0.9), ring_in))
        fx, fy = back(ex, ey)
        out.append(FoundCore(fx, fy, r / sx, None if u_d is None else u_d / sx,
                             None if cond_r is None else cond_r / sx,
                             None if cond is None else (_fit_u(cond) or 0.0) / sx or None,
                             float(edge.support), estimated, col))
    if any(c.estimated for c in out):
        notes.append("Bazı damarlarda yalıtım sınırı görülmedi; damar çapı komşu damar uzaklığından TAHMİN edildi")
    out.sort(key=lambda c: (math.atan2(c.cy - cy_f, c.cx - cx_f) + math.pi / 2) % (2 * math.pi))
    return out, notes
