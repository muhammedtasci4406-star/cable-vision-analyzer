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

Sınırlar: sektör (dilim) biçimli iletkenler ve ekranlı/zırhlı OG kesitleri bu sürümde
desteklenmez; yalnızca yuvarlak damarlar. Sonuçlar en fazla LOW_CONFIDENCE'tır.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from core.status import MeasurementStatus
from core.types import UNIT_MM, UNIT_PX, MeasuredValue
from image_processing.round_detector import (
    Candidate,
    RoundObject,
    detect_round_objects,
    gradient_magnitude,
    measure_candidate,
)

COVERAGE_K = 2.0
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

    def as_dict(self) -> dict[str, Any]:
        def mv(m):
            return {"value": m.value, "unit": m.unit, "status": m.status.value, "U": m.expanded_uncertainty,
                    "calibration_id": m.calibration_id}
        return {"index": self.index, "center_px": list(self.center_px), "core_diameter": mv(self.core_diameter),
                "conductor_diameter": mv(self.conductor_diameter), "color": self.color, "support": self.support,
                "conductor_area_mm2": self.conductor_area_mm2,
                "compatible_sections": list(self.compatible_sections)}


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
            t += f", iletken Ø {kd.value:.2f} {kd.unit}" if kd.value is not None else ", iletken Ø görünmüyor"
            if c.conductor_area_mm2 is not None:
                t += f", geometrik alan {c.conductor_area_mm2:.1f} mm²"
                if c.compatible_sections:
                    t += " (uyumlu anma kesitleri: " + ", ".join(f"{s:g}" for s in c.compatible_sections) + ")"
            lines.append(t)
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
                "warnings": list(self.warnings), "processing_ms": self.processing_ms, "scale_id": self.scale_id}


# ---------------------------------------------------------------------------

def _to_unit(px_value: float | None, u_px: float | None, k: float | None, scale_id: str | None, method: str,
             status: MeasurementStatus = MeasurementStatus.LOW_CONFIDENCE) -> MeasuredValue:
    if px_value is None:
        return MeasuredValue.not_measured(MeasurementStatus.NOT_VISIBLE, method, unit=UNIT_PX)
    if k is None:
        return MeasuredValue(px_value, UNIT_PX, status, method, std_uncertainty=u_px,
                             expanded_uncertainty=None if u_px is None else COVERAGE_K * u_px,
                             coverage_factor=None if u_px is None else COVERAGE_K)
    u = None if u_px is None else u_px * k
    return MeasuredValue(px_value * k, UNIT_MM, MeasurementStatus.LOW_CONFIDENCE, method, std_uncertainty=u,
                         expanded_uncertainty=None if u is None else COVERAGE_K * u,
                         coverage_factor=None if u is None else COVERAGE_K, calibration_id=scale_id,
                         notes=("TAHMİNİ: tek referanslı hızlı ölçek; doğrulanmış kalibrasyon değildir.",))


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


def _metal_candidates(img_bgr: np.ndarray, cx, cy, R) -> list[Candidate]:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    copper = (hch >= 3) & (hch <= 22) & (s > 90) & (v > 110)
    alu = (s < 35) & (v > 170)
    h, w = hch.shape
    yy, xx = np.ogrid[:h, :w]
    inside = np.hypot(xx - cx, yy - cy) < 0.92 * R
    out = []
    for m in (copper & inside, alu & inside):
        m8 = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m8)
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            rc = math.sqrt(area / math.pi)
            if rc < 0.04 * R:
                continue
            out.append(Candidate(float(cen[i][0]), float(cen[i][1]), rc / 0.62, "ILETKEN"))
    return out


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
            limit_c: tuple[float, float] | None = None) -> RoundObject | None:
    """Aynı merkezli, daha büyük bir kenar var mı? (ör. iletken sanılan çemberin dışındaki yalıtım)"""
    (ox, oy), r = o.outer.center, o.outer.major / 2
    if limit_r is not None:   # arama, kılıfın içinde kalsın (kılıf kenarı "damar" seçilmesin)
        hi = min(hi, 0.97 * (limit_r - math.hypot(ox - limit_c[0], oy - limit_c[1])) / r)
        if hi <= lo:
            return None
    mid = r * (lo + hi) / 2
    big = measure_candidate(grad, Candidate(ox, oy, mid, "GENISLET"), 0, search=(lo * r / mid, hi * r / mid))
    if big is None:
        return None
    (bx, by), br = big.outer.center, big.outer.major / 2
    if br < lo * r * 0.98 or math.hypot(bx - ox, by - oy) > 0.1 * r or big.outer.minor / big.outer.major < 0.8:
        return None
    if limit_r is not None and math.hypot(bx - limit_c[0], by - limit_c[1]) + br > 1.02 * limit_r:
        return None
    return big


def analyze_cross_section(image: np.ndarray, mm_per_px: float | None = None, scale_id: str | None = None,
                          catalog=None, expected_cores: int | None = None) -> CrossSectionResult:
    """``image`` BGR (renk için) veya gri. ``catalog``: ``catalog.cable_catalog.Catalog`` (isteğe bağlı)."""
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
    od = _to_unit(D, _fit_u(outer.outer), mm_per_px, scale_id, method)

    # --- damar adayları
    cands = _hough_candidates(gray, cx, cy, R) + _metal_candidates(bgr, cx, cy, R)
    for o in objs:   # dedektörün iç nesneleri de aday
        if o is not outer and o.outer.major / 2 < CORE_R_RANGE[1] * R:
            cands.append(Candidate(o.outer.center[0], o.outer.center[1], o.outer.major / 2, "DEDEKTOR"))
    measured: list[RoundObject] = []
    for i, c in enumerate(cands):
        o = measure_candidate(grad, c, i, search=(0.55, 1.35))
        if o is None:
            continue
        (ox, oy), r = o.outer.center, o.outer.major / 2
        if not (CORE_R_RANGE[0] * R <= r <= CORE_R_RANGE[1] * R):
            continue
        if math.hypot(ox - cx, oy - cy) + r > 1.02 * R or o.outer.support < MIN_CORE_SUPPORT:
            continue
        if o.outer.minor / o.outer.major < 0.8:
            continue
        measured.append(o)

    def score(o):
        return o.outer.support * (1.0 + (0.3 if o.inner is not None else 0.0))

    chosen: list[RoundObject] = []
    for o in sorted(measured, key=score, reverse=True):
        (ox, oy), r = o.outer.center, o.outer.major / 2
        ok = True
        for c in chosen:
            (qx, qy), q = c.outer.center, c.outer.major / 2
            if math.hypot(ox - qx, oy - qy) < 0.8 * (r + q):
                ok = False
                break
        if ok:
            chosen.append(o)
    # iletken çemberinin kendisi (yalıtımsız) damar sanılmasın: başka bir damarın içinde kalan çember atılır
    chosen = [o for o in chosen if not any(
        c is not o and math.hypot(o.outer.center[0] - c.outer.center[0], o.outer.center[1] - c.outer.center[1])
        + o.outer.major / 2 <= c.outer.major / 2 * 1.05 for c in chosen)]
    # sıralama: saat yönünde, en üstten
    chosen.sort(key=lambda o: (math.atan2(o.outer.center[1] - cy, o.outer.center[0] - cx) + math.pi / 2) % (2 * math.pi))

    # İletken sınırı çoğu zaman yalıtım sınırından daha güçlü kenardır: seçilen çemberin dışında
    # eşmerkezli bir kenar (yalıtım) varsa damar odur, seçilen çember iletkendir.
    pairs = []
    single = len(chosen) == 1 and math.hypot(chosen[0].outer.center[0] - cx, chosen[0].outer.center[1] - cy) < 0.1 * R
    r_max = 0.92 * R if single else CORE_R_RANGE[1] * R      # tek damarlı kablo: yalıtım kılıfa eşmerkezli
    for o in chosen:
        big = _expand(grad, o, 1.2, 2.1, limit_r=R, limit_c=(cx, cy))
        if big is not None and big.outer.support >= MIN_CORE_SUPPORT and big.outer.major / 2 <= r_max \
                and abs(big.outer.major - D) > 0.04 * D:
            pairs.append((big, o.outer))
        else:
            pairs.append((o, o.inner))
    # genişletilen damarlar birbirine binmemeli
    final = []
    for big, cond in sorted(pairs, key=lambda p: -p[0].outer.support):
        (bx, by), br = big.outer.center, big.outer.major / 2
        if all(math.hypot(bx - f.outer.center[0], by - f.outer.center[1]) >= 0.8 * (br + f.outer.major / 2)
               for f, _ in final):
            final.append((big, cond))
    final.sort(key=lambda p: (math.atan2(p[0].outer.center[1] - cy, p[0].outer.center[0] - cx) + math.pi / 2)
               % (2 * math.pi))

    cores = []
    for i, (o, inner) in enumerate(final, 1):
        (ox, oy), r = o.outer.center, o.outer.major / 2
        kd_px = inner.major if inner is not None and 0.3 < inner.major / o.outer.major < 0.95 else None
        col = _color_name(_ring_color(bgr, ox, oy, r, (kd_px or 0) / 2))
        kd = _to_unit(kd_px, _fit_u(inner) if kd_px else None, mm_per_px, scale_id, method)
        area = secs = None
        if kd.unit == UNIT_MM and kd.value is not None:
            area = math.pi * kd.value ** 2 / 4
            secs = tuple(s for s in NOMINAL_SECTIONS if FILL_RANGE[0] * area <= s <= FILL_RANGE[1] * area)
        cores.append(CoreMeasurement(i, (float(ox), float(oy)),
                                     _to_unit(o.outer.major, _fit_u(o.outer), mm_per_px, scale_id, method),
                                     kd, col, float(o.outer.support), area, secs or ()))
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
                core_count_status=MeasurementStatus.LOW_CONFIDENCE if n else MeasurementStatus.NOT_VISIBLE)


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
        cv2.circle(out, (int(x), int(y)), int(rp), (60, 230, 60), 2 * t, cv2.LINE_AA)
        if c.conductor_diameter.value is not None:
            kp = rp * c.conductor_diameter.value / c.core_diameter.value
            cv2.circle(out, (int(x), int(y)), int(kp), (255, 140, 40), t, cv2.LINE_AA)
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
