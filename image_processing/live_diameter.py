"""Canlı kamera görüntüsünde çerçeve (ROI) içindeki kablonun çapı.

Qt bağımsızdır; numpy görüntü + parametre alır, değişmez bir sonuç döndürür.

İki görünüş otomatik ayırt edilir:

* **Uç kesit (ROUND):** çerçevenin içinde, kenarlara değmeyen, dairesel bir
  nesne. Merkezden 90 yönde ışınsal gri seviye profili alınır, her profilde
  kenar alt-piksel doğrulukla (%50 eşik geçişi, doğrusal ara değerleme)
  bulunur ve noktalara en küçük kareler çemberi uydurulur.
* **Yan görünüş (SIDE):** çerçeveyi boydan boya geçen uzun nesne. PCA ile
  eksen bulunur, eksene dik 21 kesitte gri seviye profilinden iki kenar
  alt-piksel doğrulukla bulunur; aykırı kesitler ayıklanır.

Maske (Otsu + morfoloji) yalnızca nesnenin yerini ve eksenini bulmak için
kullanılır; çap maske sınırından değil gri seviye profillerinden hesaplanır
(şartname Bölüm 5).

mm dönüşümü yalnızca bir ölçek (``ScaleCalibration``) verilirse yapılır.
Bu modüldeki "hızlı ölçek" tek bir bilinen çaplı referanstan alınır,
doğrulanmış bir kalibrasyon değildir; bu yüzden mm sonucu en fazla
``LOW_CONFIDENCE`` olur ve "tahmini" olarak işaretlenir.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from core.status import MeasurementStatus
from core.types import UNIT_MM, UNIT_PX, MeasuredValue
from measurement.edge_subpixel import fit_esf, refine_circle
from calibration.scale_model import ScaleCalibration, ShapeKind  # noqa: F401  (geriye uyumlu yeniden dışa aktarım)
from image_processing.round_detector import RoundObject, RoundTracker, detect_round_objects

log = logging.getLogger(__name__)

COVERAGE_K = 2.0
MIN_CONTRAST = 20.0           # gri seviye; altında kenar güvenilmez
MIN_AREA_FRACTION = 0.0015    # ROI alanına göre en küçük nesne
ROUND_MIN_CIRCULARITY = 0.75
SIDE_SECTIONS = 21
ROUND_RAYS = 90
PROFILE_STEP_PX = 0.25
# CVA 1.0 ölçüm çekirdeği (measurement.edge_subpixel / circle_fit). False → v0.17 yöntemi (karşılaştırma için).
USE_ESF_EDGES = True
ESF_HALF_WINDOW_PX = 6.0


@dataclass(frozen=True)
class Roi:
    x: int
    y: int
    w: int
    h: int

    @classmethod
    def centered(cls, frame_w: int, frame_h: int, fraction: float) -> "Roi":
        fraction = min(max(fraction, 0.1), 1.0)
        w, h = int(frame_w * fraction), int(frame_h * fraction)
        return cls((frame_w - w) // 2, (frame_h - h) // 2, w, h)

    def clipped(self, frame_w: int, frame_h: int) -> "Roi":
        x0, y0 = max(0, self.x), max(0, self.y)
        x1, y1 = min(frame_w, self.x + self.w), min(frame_h, self.y + self.h)
        return Roi(x0, y0, max(0, x1 - x0), max(0, y1 - y0))


@dataclass(frozen=True)
class LiveDiameterResult:
    status: MeasurementStatus
    roi: Roi
    kind: ShapeKind | None
    diameter_px: MeasuredValue
    diameter_mm: MeasuredValue
    # Çizim için geometri (tam görüntü koordinatları)
    circle: tuple[float, float, float] | None = None             # cx, cy, r
    edge_points: tuple[tuple[float, float], ...] = ()             # bulunan kenar noktaları
    edge_lines: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = ()
    axis_angle_deg: float | None = None
    stats_px: dict[str, float] = field(default_factory=dict)      # ortalama, medyan, min, maks, std, n
    circularity: float | None = None
    contrast: float | None = None
    warnings: tuple[str, ...] = ()
    processing_ms: float = 0.0
    # Yuvarlak nesne dedektörü çıktısı (koordinatlar ROI içinde; çizimde roi.x/y eklenir)
    objects: tuple[RoundObject, ...] = ()
    inner_diameter_px: MeasuredValue | None = None
    inner_diameter_mm: MeasuredValue | None = None
    ellipse: tuple[tuple[float, float], tuple[float, float], float] | None = None  # tam görüntü
    full_scan: bool = False
    next_scan_s: float | None = None
    ai_used: bool = False
    # v0.8: sağlam bulucu
    method: str | None = None                       # sonucu veren yöntem (KENAR, ESIK, ZEMIN, RENK)
    votes: tuple[str, ...] = ()                     # bu sonuçla uyuşan yöntemler
    candidates: tuple[tuple[str, str, float], ...] = ()   # (yöntem, görünüş, çap px) tüm adaylar
    seed: tuple[float, float] | None = None         # kullanıcının tıkladığı nokta (tam kare)
    track: dict[str, float] = field(default_factory=dict)   # kareler arası takip istatistikleri
    shape: Any = None                               # v0.12: diameter.shape.ShapeResult (ovalite / boyuna değişim)
    profile: Any = None                             # v0.19: measurement.diameter_profile.DiameterProfile (yan görünüş)

    def as_dict(self) -> dict[str, Any]:
        def mv(v: MeasuredValue) -> dict[str, Any]:
            return {"value": v.value, "unit": v.unit, "status": v.status.value, "method": v.method,
                    "std_uncertainty": v.std_uncertainty, "expanded_uncertainty": v.expanded_uncertainty,
                    "coverage_factor": v.coverage_factor, "n_samples": v.n_samples,
                    "calibration_id": v.calibration_id, "notes": list(v.notes)}
        return {
            "status": self.status.value,
            "roi": [self.roi.x, self.roi.y, self.roi.w, self.roi.h],
            "kind": self.kind.value if self.kind else None,
            "diameter_px": mv(self.diameter_px),
            "diameter_mm": mv(self.diameter_mm),
            "circle": list(self.circle) if self.circle else None,
            "axis_angle_deg": self.axis_angle_deg,
            "stats_px": self.stats_px,
            "circularity": self.circularity,
            "contrast": self.contrast,
            "warnings": list(self.warnings),
            "processing_ms": self.processing_ms,
            "inner_diameter_px": mv(self.inner_diameter_px) if self.inner_diameter_px else None,
            "inner_diameter_mm": mv(self.inner_diameter_mm) if self.inner_diameter_mm else None,
            "objects": [dict(o.as_dict(), bbox_xywh=_bbox(o, self.roi)) for o in self.objects],
            "ai_used": self.ai_used,
            "method": self.method, "votes": list(self.votes),
            "candidates": [list(c) for c in self.candidates],
            "seed": list(self.seed) if self.seed else None, "track": dict(self.track),
            "shape": self.shape.as_dict() if self.shape is not None else None,
            "profile": self.profile.as_dict() if self.profile is not None else None,
        }


# --------------------------------------------------------------------------


def _bbox(o: RoundObject, roi: Roi) -> list[float]:
    r = o.outer.major / 2
    return [o.center[0] + roi.x - r, o.center[1] + roi.y - r, 2 * r, 2 * r]


MIN_ROUND_FRACTION = 0.04   # birincil yuvarlak nesne: çapı ≥ ROI kısa kenarının %4'ü


def analyze_frame(
    frame: np.ndarray,
    roi: Roi,
    scale: ScaleCalibration | None = None,
    tracker: RoundTracker | None = None,
    detect_round: bool = True,
) -> LiveDiameterResult:
    """Çerçevedeki nesneyi bulup ölçer.

    Önce kenar tabanlı yuvarlak nesne dedektörü çalışır (yüzük, halka, uç kesit,
    pim; birden fazla nesne). ``tracker`` verilirse tam tarama yalnızca belirli
    aralıklarla yapılır, aradaki karelerde bilinen nesneler yeniden ölçülür.
    Yuvarlak nesne yoksa yan görünüş (çerçeveyi geçen kablo) ölçümü denenir.
    """
    t0 = time.perf_counter()
    h_img, w_img = frame.shape[:2]
    roi = roi.clipped(w_img, h_img)
    if roi.w < 20 or roi.h < 20:
        return _failed(roi, MeasurementStatus.INVALID, "Çerçeve çok küçük", t0)

    crop = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    if detect_round:
        if tracker is not None:
            objs = tracker.update(gray)
            full, next_s = tracker.last_was_full_scan, tracker.seconds_to_next_scan()
        else:
            objs, full, next_s = detect_round_objects(gray, weak_outer=True), True, None
        # Çok küçük yuvarlaklar (yazıdaki "O" harfi, toz, vida başı) birincil nesne olmaz
        min_d = MIN_ROUND_FRACTION * min(roi.w, roi.h)
        objs = [o for o in objs if o.outer_d.value is not None and o.outer_d.value >= min_d]
        objs = promote_container(objs)
        if objs:
            if objs[0].status is not MeasurementStatus.OK:
                # Düşük güvenli yuvarlak + çerçeveyi geçen net kablo silüeti → yan görünüş öncelikli
                side = _analyze_silhouette(roi, gray, scale, t0)
                if side.kind is ShapeKind.SIDE and side.status is MeasurementStatus.OK:
                    return side
            if USE_ESF_EDGES:
                objs = [_refine_round_object(gray, objs[0])] + objs[1:]
            res = _round_result(roi, objs, scale, t0, full, next_s)
            if full and (roi.w < w_img or roi.h < h_img) and _container_outside_roi(frame, roi, objs[0]):
                from dataclasses import replace as _replace
                res = _replace(res, status=MeasurementStatus.LOW_CONFIDENCE, warnings=(
                    "Çerçevenin kenarlarına taşan büyük bir nesne var: ölçülen yuvarlak, kablonun İÇİNDEKİ bir "
                    "damar olabilir. Çerçeveyi büyütün (Çerçeve %100) veya kamerayı uzaklaştırın.",) + res.warnings)
            return res
    return _analyze_silhouette(roi, gray, scale, t0)


ROUND_REFINE_MIN_AXIS_RATIO = 0.97   # eliptik (eğik kesim) nesnede çember iyileştirmesi yapılmaz


def _refine_round_object(gray: np.ndarray, o: RoundObject) -> RoundObject:
    """CVA 1.0 ölçüm çekirdeği: birincil yuvarlak nesnenin dış (ve varsa iç) çapını ESF kenarları + geometrik
    çember + eğrilik düzeltmesiyle yeniden ölçer. Eliptik nesnede veya iyileştirme tutarsızsa nesne aynen döner."""
    from dataclasses import replace as _replace

    if o.outer.major <= 0 or o.outer.minor / o.outer.major < ROUND_REFINE_MIN_AXIS_RATIO:
        return o
    gray_f = gray.astype(np.float32)
    (cx, cy), r = o.outer.center, o.outer.major / 2
    rc = refine_circle(gray_f, cx, cy, r, n_rays=ROUND_RAYS)
    if rc is None or abs(rc.r50 - r) > max(2.0, 0.05 * r) or math.hypot(rc.cx - cx, rc.cy - cy) > 0.1 * r:
        return o
    note = (f"CVA 1.0 çekirdeği: ESF kenar (σ ≈ {rc.sigma:.2f} px), {rc.fit_method} çember, "
            f"eğrilik düzeltmesi {2 * (rc.r - rc.r50):+.2f} px; önceki yöntem {o.outer.major:.2f} px")
    u = rc.u_diameter if rc.u_diameter is not None else o.outer_d.std_uncertainty
    outer_d = _replace(o.outer_d, value=rc.diameter, std_uncertainty=u,
                       expanded_uncertainty=None if u is None else COVERAGE_K * u,
                       coverage_factor=None if u is None else COVERAGE_K,
                       method="isinsal_esf_lm_egrilik", notes=tuple(o.outer_d.notes) + (note,))
    inner_d = o.inner_d
    if o.inner is not None and o.inner_d.value is not None and o.inner.major > 0 \
            and o.inner.minor / o.inner.major >= ROUND_REFINE_MIN_AXIS_RATIO:
        (ix, iy), ir = o.inner.center, o.inner.major / 2
        ri = refine_circle(gray_f, ix, iy, ir, n_rays=ROUND_RAYS)
        if ri is not None and abs(ri.r50 - ir) <= max(2.0, 0.05 * ir):
            ui = ri.u_diameter if ri.u_diameter is not None else o.inner_d.std_uncertainty
            inner_d = _replace(o.inner_d, value=ri.diameter, std_uncertainty=ui,
                               expanded_uncertainty=None if ui is None else COVERAGE_K * ui,
                               coverage_factor=None if ui is None else COVERAGE_K, method="isinsal_esf_lm_egrilik")
    outer = o.outer
    if len(rc.edge_points) >= 12:
        # biçim/dairesellik ESF kenar noktalarıyla hesaplanır (gradyan noktaları yerine)
        outer = _replace(o.outer, points=rc.edge_points, u_point_px=rc.u_edge_px)
    return _replace(o, outer=outer, outer_d=outer_d, inner_d=inner_d)


def _container_outside_roi(frame: np.ndarray, roi: Roi, primary: RoundObject) -> bool:
    """Tüm karede (küçültülmüş, hızlı) birincil yuvarlağı içine alan ve çerçeveden taşan daha büyük
    bir yuvarlak var mı? Varsa çerçeve kabloyu kesiyor ve ölçülen nesne bir damardır."""
    h, w = frame.shape[:2]
    s = min(1.0, 480.0 / max(h, w))
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    px, py = (primary.center[0] + roi.x) * s, (primary.center[1] + roi.y) * s
    pr = primary.radius * s
    for o in detect_round_objects(small, max_objects=5):
        d = math.hypot(o.center[0] - px, o.center[1] - py)
        if o.radius >= 1.4 * pr and d + pr <= 1.1 * o.radius and o.outer.support >= 0.6:
            ox, oy, r = o.center[0] / s, o.center[1] / s, o.radius / s
            if ox - r < roi.x - 2 or oy - r < roi.y - 2 or ox + r > roi.x + roi.w + 2 or oy + r > roi.y + roi.h + 2:
                return True
    return False


def promote_container(objs: list[RoundObject]) -> list[RoundObject]:
    """Kablo uç kesitinde damarlar kılıftan daha belirgin kenar verebilir; dedektör bu yüzden
    bir damarı birincil nesne seçiyordu (v0.6: "dış çap zar zor bulunuyor"). Başka nesneleri
    tamamen içine alan, kenar desteği yeterli büyük nesne birincil yapılır."""
    if len(objs) < 2:
        return objs
    objs = list(objs)
    changed = True
    while changed:
        changed = False
        p = objs[0]
        for i, o in enumerate(objs[1:], 1):
            d = math.hypot(o.center[0] - p.center[0], o.center[1] - p.center[1])
            # v0.10: birincil nesne, büyük nesnenin kendi iç kenarıysa (boru/hortum deliği) kenar desteği
            # 0,55 de yeterli: iç kenar ile delik aynı çember → büyük nesne gerçekten halka/borudur.
            own_hole = (o.inner is not None and abs(o.inner.major - p.outer.major) < 0.05 * p.outer.major)
            if o.radius >= 1.3 * p.radius and d + p.radius <= 1.05 * o.radius and (
                    o.outer.support >= 0.6 or (own_hole and o.outer.support >= 0.55)):
                objs.insert(0, objs.pop(i))
                changed = True
                break
    return objs


def _round_result(roi: Roi, objs, scale, t0, full_scan: bool, next_s) -> LiveDiameterResult:
    o = objs[0]
    ox, oy = roi.x, roi.y
    (ex, ey) = o.outer.center
    pts = [(x + ox, y + oy) for x, y in o.outer.points]
    if o.inner is not None:
        pts += [(x + ox, y + oy) for x, y in o.inner.points]
    warnings = list(o.warnings)
    if o.inner is None:
        warnings.append("İç çap: iç sınır bulunamadı veya dış kenarla eş merkezli değil "
                        "(dolu kesit ya da halka yüksekliği/perspektif)")
    if len(objs) > 1:
        warnings.append(f"Çerçevede {len(objs)} yuvarlak nesne var; en belirgin olan (1) ölçülüyor")
    stats = {"major": o.outer.major, "minor": o.outer.minor, "support": o.outer.support,
             "residual_std": o.outer.residual_std, "n": float(len(o.outer.points)),
             "tilt_deg": o.tilt_deg}
    return LiveDiameterResult(
        status=o.status, roi=roi, kind=ShapeKind.ROUND,
        diameter_px=o.outer_d, diameter_mm=to_mm(o.outer_d, scale, ShapeKind.ROUND, (ex + ox, ey + oy)),
        circle=(ex + ox, ey + oy, o.outer.major / 2),
        edge_points=tuple(pts), stats_px=stats,
        circularity=o.outer.minor / o.outer.major if o.outer.major else None,
        warnings=tuple(warnings), processing_ms=(time.perf_counter() - t0) * 1000.0,
        objects=tuple(objs), inner_diameter_px=o.inner_d,
        inner_diameter_mm=(to_mm(o.inner_d, scale, ShapeKind.ROUND, (ex + ox, ey + oy)) if o.inner_d.value is not None
                           else MeasuredValue.not_measured(o.inner_d.status, o.inner_d.method,
                                                           note=o.inner_d.notes[0] if o.inner_d.notes else None)),
        ellipse=((ex + ox, ey + oy), (o.outer.major, o.outer.minor), o.outer.angle_deg),
        full_scan=full_scan, next_scan_s=next_s,
        ai_used=any("AI" in src for src in o.sources),
        shape=_shape_round(o.outer.points, scale, o.outer.u_point_px),
    )


def _analyze_silhouette(roi: Roi, gray: np.ndarray, scale, t0, seg=None, profile: np.ndarray | None = None,
                        seed: tuple[float, float] | None = None) -> LiveDiameterResult:
    """``seg`` dışarıdan verilebilir (zemin farkı / renk maskesi). Gri düzeyde kontrast düşükse ve
    ``profile`` (ör. zemin farkı veya renk uzaklığı görüntüsü) verilmişse kenarlar onun üzerinde aranır."""
    gray_f = gray.astype(np.float32)

    seg = _segment(gray, seed) if seg is None else seg
    if seg is None:
        return _failed(roi, MeasurementStatus.CABLE_NOT_FOUND, "Çerçevede kablo bulunamadı", t0)
    mask, fg_level, bg_level, touches = seg
    contrast = abs(fg_level - bg_level)
    if contrast < MIN_CONTRAST and profile is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inner = cv2.erode(mask, k, iterations=2)
        outer = cv2.erode(cv2.bitwise_not(mask), k, iterations=2)
        if inner.any() and outer.any():
            gray_f = profile.astype(np.float32)
            fg_level, bg_level = float(np.median(gray_f[inner > 0])), float(np.median(gray_f[outer > 0]))
            contrast = abs(fg_level - bg_level)
    if contrast < MIN_CONTRAST:
        return _failed(roi, MeasurementStatus.QUALITY_FAILED,
                       f"Kablo ile arka plan arasındaki kontrast düşük ({contrast:.0f})", t0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * math.pi * area / (perimeter**2) if perimeter > 0 else 0.0

    if all(touches) and area > 0.6 * gray.size:
        return _failed(
            roi, MeasurementStatus.CABLE_NOT_FOUND,
            "Nesne çerçeveden büyük (dört kenara da taşıyor): çerçeveyi büyütün (Çerçeve %100) veya "
            "kamerayı uzaklaştırın; kablo görüntünün yaklaşık üçte birini kaplamalı", t0, circularity=circularity)
    if not any(touches) and circularity >= ROUND_MIN_CIRCULARITY:
        res = _measure_round(gray_f, mask, contour, fg_level, bg_level)
        kind = ShapeKind.ROUND
    elif sum(touches) >= 2:
        res = _measure_side(gray_f, mask, fg_level, bg_level)
        kind = ShapeKind.SIDE
    else:
        return _failed(
            roi, MeasurementStatus.CABLE_NOT_FOUND,
            "Nesne ne yuvarlak bir kesit ne de çerçeveyi geçen bir kablo; kabloyu çerçeveye "
            "tam yerleştirin", t0, circularity=circularity)

    if res is None:
        return _failed(roi, MeasurementStatus.INVALID, "Kenarlar güvenilir biçimde bulunamadı",
                       t0, kind=kind, circularity=circularity)

    warnings = list(res["warnings"])
    status = res["status"]
    d_px = MeasuredValue(
        value=res["diameter"], unit=UNIT_PX, status=status, method=res["method"],
        std_uncertainty=res["u"], expanded_uncertainty=COVERAGE_K * res["u"],
        coverage_factor=COVERAGE_K, n_samples=res["n"],
        notes=("Belirsizlik yalnızca görüntü içi istatistiktir; kenar yanlılığı ve ölçek dahil değildir.",),
    )
    off = np.array([roi.x, roi.y], dtype=np.float64)
    at = direction = None
    if res.get("center") is not None:
        at = (res["center"][0] + off[0], res["center"][1] + off[1])
        direction = res.get("normal")
    elif res.get("circle") is not None:
        at = (res["circle"][0] + off[0], res["circle"][1] + off[1])
    d_mm = to_mm(d_px, scale, kind, at, direction)

    pts = tuple((float(p[0] + off[0]), float(p[1] + off[1])) for p in res["points"])
    lines = tuple(
        ((float(a[0] + off[0]), float(a[1] + off[1])), (float(b[0] + off[0]), float(b[1] + off[1])))
        for a, b in res.get("lines", ())
    )
    circle = None
    if res.get("circle") is not None:
        cx, cy, r = res["circle"]
        circle = (cx + off[0], cy + off[1], r)

    return LiveDiameterResult(
        status=status, roi=roi, kind=kind, diameter_px=d_px, diameter_mm=d_mm,
        circle=circle, edge_points=pts, edge_lines=lines,
        axis_angle_deg=res.get("angle"), stats_px=res["stats"], circularity=circularity,
        contrast=contrast, warnings=tuple(warnings),
        processing_ms=(time.perf_counter() - t0) * 1000.0,
        shape=(_shape_round(res["points"], scale) if kind is ShapeKind.ROUND else _shape_side(res["stats"], scale)),
        profile=_profile(res.get("profile"), scale) if kind is ShapeKind.SIDE else None,
    )


def _shape_round(points, scale, u_px=None):
    """Biçim ölçüsü ek bilgidir: hata canlı ölçümü bozmamalı."""
    try:
        from diameter.shape import round_shape
        return round_shape(points, scale, u_px=u_px)
    except Exception:  # noqa: BLE001
        log.exception("Biçim (ovalite) hesabı başarısız")
        return None


def _profile(prof, scale):
    """Yan görünüş çap profili (ek bilgi; hata canlı ölçümü bozmamalı, günlüğe yazılır)."""
    if not prof:
        return None
    try:
        from measurement.diameter_profile import analyze_profile
        return analyze_profile(prof[0], prof[1], scale)
    except Exception:  # noqa: BLE001
        log.exception("Çap profili hesabı başarısız")
        return None


def _shape_side(stats, scale):
    try:
        from diameter.shape import side_shape
        return side_shape(stats, scale)
    except Exception:  # noqa: BLE001
        log.exception("Boyuna çap değişimi hesabı başarısız")
        return None


def to_mm(d_px: MeasuredValue, scale: ScaleCalibration | None, kind: ShapeKind,
          at: tuple[float, float] | None = None, direction: tuple[float, float] | None = None) -> MeasuredValue:
    """px → mm. Ölçek yoksa veya başka görünüşe aitse değer üretilmez.

    ``at`` / ``direction``: ölçümün tam kare piksel konumu ve ölçüldüğü yön (düzlem kalibrasyonunun yerel
    ölçeği için; pim regresyonunda kullanılmaz)."""
    if d_px.value is None:
        return MeasuredValue.not_measured(d_px.status, d_px.method)
    if scale is None:
        return MeasuredValue.not_measured(
            MeasurementStatus.NOT_CALIBRATED, d_px.method,
            note="Ölçek yok: çap yalnızca piksel olarak gösterilir.")
    if scale.kind is not kind:
        return MeasuredValue.not_measured(
            MeasurementStatus.CALIBRATION_MISMATCH, d_px.method,
            note=f"Ölçek {scale.kind.label_tr} için alınmış; {kind.label_tr} için geçerli değil.")
    status = d_px.status if scale.is_validated else MeasurementStatus.LOW_CONFIDENCE
    notes = list(d_px.notes)
    if not scale.is_validated:
        notes.append("TAHMİNİ: tek referanslı hızlı ölçek; doğrulanmış kalibrasyon değildir. "
                     "Ölçek belirsizliği ve mesafe değişimi dahil değildir.")
    if scale.is_validated:
        # CVA 1.0 Faz 2: belirsizlik motoru (ölçek + kenar + mercek + perspektif + konum; eksikler notta)
        from uncertainty.engine import diameter_uncertainty

        du = diameter_uncertainty(d_px.value, d_px.std_uncertainty, scale, kind.value, at, direction)
        value, u, extra = du.value_mm, du.u_mm, [n for n in du.notes if not n.startswith(("Belirsizlik", "Baskın"))]
        notes += [n for n in du.notes if n.startswith(("Belirsizlik", "Baskın"))]
    else:
        value, u, extra = scale.convert(d_px.value, d_px.std_uncertainty)
        vb = (scale.extras or {}).get("vblock")
        if vb and kind.value == "SIDE":          # v0.30: V-blok eksen kayması (hızlı ölçekte de)
            from calibration.vblock import VBlockGeometry, correct_diameter

            corr = correct_diameter(value, VBlockGeometry.from_dict(vb))
            value = corr.value_mm
            extra = list(extra) + [corr.note]
    if extra:
        notes += extra
        # kalibrasyon aralığı dışı (ekstrapolasyon) / düzlem tahtası bölgesi dışı → düşük güven
        if status is MeasurementStatus.OK and any(("Ekstrapolasyon" in n or "dışında" in n) for n in extra):
            status = MeasurementStatus.LOW_CONFIDENCE
    return MeasuredValue(
        value=value, unit=UNIT_MM, status=status, method=d_px.method,
        std_uncertainty=u, expanded_uncertainty=(COVERAGE_K * u if u is not None else None),
        coverage_factor=(COVERAGE_K if u is not None else None), n_samples=d_px.n_samples,
        calibration_id=scale.calibration_id, notes=tuple(notes),
    )


# --------------------------------------------------------------------------
# Segmentasyon (yalnızca konum ve eksen için)
# --------------------------------------------------------------------------


def _segment(gray: np.ndarray, seed: tuple[float, float] | None = None):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Arka plan: ROI kenar piksellerinin çoğunluğunun sınıfı
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if np.mean(border > 0) > 0.5:
        binary = cv2.bitwise_not(binary)
    if seed is not None:   # tıklanan nokta "arka plan" sınıfına düştüyse kutbu çevir
        sx, sy = int(round(seed[0])), int(round(seed[1]))
        if 0 <= sx < gray.shape[1] and 0 <= sy < gray.shape[0] and binary[sy, sx] == 0:
            binary = cv2.bitwise_not(binary)
    return finish_mask(gray, binary, seed)


def finish_mask(gray: np.ndarray, binary: np.ndarray, seed: tuple[float, float] | None = None):
    """İkili ön plan maskesinden ölçülecek tek bileşeni seçer (tohum noktası varsa onu içeren,
    yoksa en büyük) ve (maske, ön plan düzeyi, arka plan düzeyi, kenar temasları) döndürür."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if seed is not None:
        sx, sy = int(round(seed[0])), int(round(seed[1]))
        if 0 <= sx < gray.shape[1] and 0 <= sy < gray.shape[0]:
            win = labels[max(0, sy - 6):sy + 7, max(0, sx - 6):sx + 7]
            lab = np.bincount(win[win > 0].ravel()) if (win > 0).any() else None
            if lab is not None and lab.argmax() > 0:
                idx = int(lab.argmax())
    if stats[idx, cv2.CC_STAT_AREA] < MIN_AREA_FRACTION * gray.size:
        return None
    mask = np.where(labels == idx, 255, 0).astype(np.uint8)
    inner = cv2.erode(mask, k, iterations=2)
    outer = cv2.erode(cv2.bitwise_not(mask), k, iterations=2)
    if not inner.any() or not outer.any():
        return None
    fg = float(np.median(gray[inner > 0]))
    bg = float(np.median(gray[outer > 0]))
    touches = (bool(mask[0, :].any()), bool(mask[-1, :].any()),
               bool(mask[:, 0].any()), bool(mask[:, -1].any()))
    return mask, fg, bg, touches


# --------------------------------------------------------------------------
# Alt-piksel kenar
# --------------------------------------------------------------------------


def _sample(gray_f: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    mx = xs.astype(np.float32).reshape(1, -1)
    my = ys.astype(np.float32).reshape(1, -1)
    return cv2.remap(gray_f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=np.nan).ravel()


def _crossing_from_start(q: np.ndarray) -> float | None:
    """q: 0 = arka plan, 1 = kablo. Baştan içeri doğru ilk 0.5 geçişi (alt-piksel indeks)."""
    for i in range(len(q) - 1):
        a, b = q[i], q[i + 1]
        if np.isnan(a) or np.isnan(b):
            continue
        if a < 0.5 <= b:
            return i + (0.5 - a) / (b - a)
    return None


def _profile_edges(gray_f, p0, direction, half_len, fg, bg):
    s = np.arange(-half_len, half_len + PROFILE_STEP_PX, PROFILE_STEP_PX)
    xs = p0[0] + s * direction[0]
    ys = p0[1] + s * direction[1]
    prof = _sample(gray_f, xs, ys)
    q = (prof - bg) / (fg - bg)
    # Çerçeve dışına taşan uçları kırp; kalan profilin iki ucu arka planda olmalı
    valid = np.flatnonzero(~np.isnan(q))
    if len(valid) < 8:
        return None
    q = q[valid[0] : valid[-1] + 1]
    s = s[valid[0] : valid[-1] + 1]
    if np.isnan(q).any() or q[0] > 0.25 or q[-1] > 0.25:
        return None
    i_left = _crossing_from_start(q)
    i_right_rev = _crossing_from_start(q[::-1])
    if i_left is None or i_right_rev is None:
        return None
    s_left = s[0] + i_left * PROFILE_STEP_PX
    s_right = s[-1] - i_right_rev * PROFILE_STEP_PX
    if s_right <= s_left:
        return None
    if USE_ESF_EDGES:
        raw = prof[valid[0] : valid[-1] + 1]
        s_left = _esf_refine(s, raw, s_left, s_right - s_left)
        s_right = _esf_refine(s, raw, s_right, s_right - s_left)
        if s_right <= s_left:
            return None
    return s_left, s_right


def _esf_refine(s: np.ndarray, raw: np.ndarray, s_edge: float, width: float) -> float:
    """CVA 1.0 ölçüm çekirdeği: %50 eşik geçişini yerel ESF uydurmasıyla iyileştirir (düz kenar).

    Global ön plan/arka plan seviyesi hatası ve aydınlatma eğimi kenarı kaydırmaz. Uydurma başarısızsa veya
    sonuç 3 px'ten fazla kayıyorsa eşik sonucu korunur."""
    half = min(ESF_HALF_WINDOW_PX, 0.45 * width)
    sel = np.abs(s - s_edge) <= half
    if sel.sum() < 8:
        return s_edge
    fit = fit_esf(s[sel], raw[sel], s_edge, 1.5)
    if not fit.ok or fit.s0 is None or abs(fit.s0 - s_edge) > 3.0:
        return s_edge
    return fit.s0


def _robust(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - med))
    return values[np.abs(values - med) <= max(3 * mad, 0.5)]


def _stats(v: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(v)), "median": float(np.median(v)), "min": float(np.min(v)),
            "max": float(np.max(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "n": float(len(v))}


# --------------------------------------------------------------------------
# Yan görünüş
# --------------------------------------------------------------------------


def _measure_side(gray_f, mask, fg, bg):
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(axis=0)
    cov = np.cov((pts - c).T)
    evals, evecs = np.linalg.eigh(cov)
    u = evecs[:, 1]                  # eksen yönü
    if u[0] < 0:
        u = -u
    n = np.array([-u[1], u[0]])      # eksene dik
    t = (pts - c) @ u
    tmin, tmax = float(t.min()), float(t.max())
    length = tmax - tmin
    coarse_w = len(pts) / max(length, 1.0)
    half_len = 0.5 * coarse_w + max(10.0, 0.5 * coarse_w)

    # 1. geçiş: PCA ekseni. Çerçeve köşeleri maskeyi kırptığında PCA yönü
    # birkaç derece sapabilir; bu da çapı 1/cos(sapma) kadar büyütür. Bu yüzden
    # bulunan kenar noktalarına doğru uydurulup eksen yönü düzeltilir (2. geçiş).
    for _pass in range(2):
        widths, left_pts, right_pts, positions = [], [], [], []
        for tt in np.linspace(tmin + 0.1 * length, tmax - 0.1 * length, SIDE_SECTIONS):
            p0 = c + tt * u
            e = _profile_edges(gray_f, p0, n, half_len, fg, bg)
            if e is None:
                continue
            widths.append(e[1] - e[0])
            positions.append(float(tt))
            left_pts.append(p0 + e[0] * n)
            right_pts.append(p0 + e[1] * n)
        if _pass == 0 and len(widths) >= 3:
            lp, rp = np.array(left_pts), np.array(right_pts)
            centered = np.vstack([lp - lp.mean(axis=0), rp - rp.mean(axis=0)])
            _, vecs = np.linalg.eigh(np.cov(centered.T))
            u_new = vecs[:, 1]
            if u_new @ u < 0:
                u_new = -u_new
            u = u_new
            n = np.array([-u[1], u[0]])
            c = 0.5 * (lp.mean(axis=0) + rp.mean(axis=0))
            t = (pts - c) @ u
            tmin, tmax = float(t.min()), float(t.max())
            length = tmax - tmin
    if len(widths) < 3:
        return None
    w = np.array(widths)
    keep_vals = _robust(w)
    keep = np.isin(w, keep_vals)
    w_ok = w[keep]
    points = [p for p, k in zip(left_pts, keep) if k] + [p for p, k in zip(right_pts, keep) if k]
    lines = []
    for group in (np.array(left_pts)[keep], np.array(right_pts)[keep]):
        if len(group) >= 2:
            proj = (group - c) @ u
            lines.append((group[np.argmin(proj)], group[np.argmax(proj)]))

    st = _stats(w_ok)
    warnings = []
    status = MeasurementStatus.OK
    if len(w_ok) < 7:
        status = MeasurementStatus.LOW_CONFIDENCE
        warnings.append(f"Yalnızca {len(w_ok)} geçerli kesit bulundu")
    if st["median"] > 0 and st["std"] / st["median"] > 0.05:
        status = MeasurementStatus.LOW_CONFIDENCE
        warnings.append("Kesitler arası çap değişimi yüksek (> %5): kablo eğik, bükük veya yüzey düzensiz")
    if len(w) - len(w_ok) > 0:
        warnings.append(f"{len(w) - len(w_ok)} aykırı kesit ayıklandı")
    u_med = 1.2533 * st["std"] / math.sqrt(len(w_ok)) if len(w_ok) > 1 else 0.0
    angle = math.degrees(math.atan2(u[1], u[0]))
    return {"diameter": st["median"], "u": u_med, "n": len(w_ok), "stats": st,
            "points": points, "lines": lines, "angle": angle, "status": status,
            "profile": (tuple(positions), tuple(float(x) for x in w)), "center": (float(c[0]), float(c[1])),
            "normal": (float(n[0]), float(n[1])),
            "warnings": warnings, "method": "yan_gorunus_dik_kesit_altpiksel"}


# --------------------------------------------------------------------------
# Uç kesit
# --------------------------------------------------------------------------


def _fit_circle(points: np.ndarray) -> tuple[float, float, float]:
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    b = -(x**2 + y**2)
    (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = -d / 2, -e / 2
    r = math.sqrt(max(cx**2 + cy**2 - f, 0.0))
    return cx, cy, r


def _measure_round(gray_f, mask, contour, fg, bg):
    (cx, cy), r0 = cv2.minEnclosingCircle(contour)
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    r_out = 1.4 * r0 + 5
    points = []
    for th in np.linspace(0, 2 * math.pi, ROUND_RAYS, endpoint=False):
        d = np.array([math.cos(th), math.sin(th)])
        s = np.arange(r_out, 0, -PROFILE_STEP_PX)   # dışarıdan içeri
        prof = _sample(gray_f, cx + s * d[0], cy + s * d[1])
        q = (prof - bg) / (fg - bg)
        valid = np.flatnonzero(~np.isnan(q))   # çerçeve dışındaki baş kısmı atla
        if len(valid) < 8:
            continue
        q = q[valid[0]:]
        if q[0] > 0.25:
            continue
        i = _crossing_from_start(q)
        if i is None:
            continue
        rr = r_out - (valid[0] + i) * PROFILE_STEP_PX
        points.append((cx + rr * d[0], cy + rr * d[1]))
    if len(points) < 12:
        return None
    pts = np.array(points)
    fcx, fcy, fr = _fit_circle(pts)
    radii = np.hypot(pts[:, 0] - fcx, pts[:, 1] - fcy)
    keep = np.isin(radii, _robust(radii))
    pts = pts[keep]
    fcx, fcy, fr = _fit_circle(pts)
    radii = np.hypot(pts[:, 0] - fcx, pts[:, 1] - fcy)
    diam = 2 * radii
    st = _stats(diam)
    st["ellipse_ratio"] = 1.0
    warnings = []
    status = MeasurementStatus.OK
    method = "uc_kesit_isinsal_altpiksel_cember"
    u = float(np.std(radii, ddof=1)) * 2 / math.sqrt(len(radii))
    diameter = 2 * fr
    # CVA 1.0 ölçüm çekirdeği: ESF kenarları + geometrik (LM) çember + bulanıklık eğrilik düzeltmesi
    if USE_ESF_EDGES:
        rc = refine_circle(gray_f, fcx, fcy, fr, n_rays=ROUND_RAYS)
        if rc is not None and abs(rc.r50 - fr) <= max(2.0, 0.05 * fr):
            delta = 2 * rc.r - diameter
            for k in ("mean", "median", "min", "max"):
                st[k] += delta
            st["edge_sigma_px"] = rc.sigma
            st["curvature_correction_px"] = 2 * (rc.r - rc.r50)
            fcx, fcy, fr = rc.cx, rc.cy, rc.r
            diameter = rc.diameter
            if rc.u_diameter is not None:
                u = rc.u_diameter
            method = "uc_kesit_esf_lm_egrilik"
            if rc.sigma >= 0.25 * rc.r50:
                status = MeasurementStatus.LOW_CONFIDENCE
                warnings.append(f"Kenar çok bulanık (σ ≈ {rc.sigma:.1f} px): eğrilik düzeltmesi büyük, odaklayın")
        else:
            warnings.append("ESF alt-piksel iyileştirmesi yapılamadı; %50 eşik yöntemi kullanıldı")
    if len(contour) >= 5:
        (_, _), (ma, mb), _ = cv2.fitEllipse(contour)
        ratio = min(ma, mb) / max(ma, mb) if max(ma, mb) > 0 else 1.0
        st["ellipse_ratio"] = float(ratio)
        if ratio < 0.93:
            status = MeasurementStatus.LOW_CONFIDENCE
            warnings.append(f"Kesit eliptik (oran {ratio:.2f}): kesim eğik veya kamera kesite dik değil")
    if len(pts) < 0.7 * ROUND_RAYS:
        status = MeasurementStatus.LOW_CONFIDENCE
        warnings.append(f"Işınların yalnızca {len(pts)}/{ROUND_RAYS} tanesinde kenar bulundu")
    return {"diameter": diameter, "u": u, "n": len(pts), "stats": st, "points": [tuple(p) for p in pts],
            "circle": (fcx, fcy, fr), "status": status, "warnings": warnings,
            "method": method}


def _failed(roi, status, message, t0, kind=None, circularity=None) -> LiveDiameterResult:
    nv = MeasuredValue.not_measured(status, "canli_analiz", unit=UNIT_PX, note=message)
    nv_mm = MeasuredValue.not_measured(status, "canli_analiz", unit=UNIT_MM, note=message)
    return LiveDiameterResult(
        status=status, roi=roi, kind=kind, diameter_px=nv, diameter_mm=nv_mm,
        circularity=circularity, warnings=(message,),
        processing_ms=(time.perf_counter() - t0) * 1000.0,
    )
