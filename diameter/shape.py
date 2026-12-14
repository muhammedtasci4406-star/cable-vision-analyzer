"""Kesit biçimi: en küçük / en büyük çap, ovalite, dairesellikten sapma.

Tanımlar (bu programın tanımları; bir standarda uygunluk iddia edilmez — ürün standardındaki tanım
farklıysa raporda o kullanılmalıdır):

* ``D_max``, ``D_min``: uç kesit kenar noktalarına uydurulan elipsin büyük / küçük ekseni.
* ``D_mean``: (D_max + D_min) / 2.
* Ovalite (mutlak): D_max − D_min. Ovalite (%): (D_max − D_min) / D_mean × 100.
* Feret çapları: kenar noktalarının 180 yöndeki izdüşüm genişlikleri (elips varsayımı yok); en küçük /
  en büyük değerleri ayrıca verilir. Elips ve Feret çok farklıysa kesit elips değildir (ör. düz kablo).
* Dairesellikten sapma: en iyi daire uydurmasına göre radyal sapmanın tepe-tepe değeri.

Görünüş kuralları:

* Uç kesit (ROUND): ovalite ancak kesim yüzü optik eksene dik olduğunda anlamlıdır. Eğik bakış bir
  daireyi elipse çevirir ve görüntüden kablonun gerçek ovalitesinden ayırt edilemez. Bu yüzden
  ``face_perpendicular=True`` (operatör sabit fikstürü doğruladı) verilmedikçe sonuç LOW_CONFIDENCE olur.
* Yan görünüş (SIDE): tek görüntü kesitin tek bir yöndeki genişliğini verir; ovalite NOT_APPLICABLE.
  Boyuna çap değişimi raporlanır. Ovalite için kablo kendi ekseni etrafında döndürülerek en az 3 açıda
  ölçülür → :func:`ovality_from_rotations`.

mm dönüşümü: farklar (D_max − D_min, tepe-tepe) yalnızca ölçek eğimiyle (``a``) çevrilir; regresyonun
sabit terimi farkta sadeleşir. Mutlak çaplar ``ScaleCalibration.convert`` ile çevrilir.
Ovalite yüzdesi ölçek varsa mm değerlerinden hesaplanır (v0.15; b ≠ 0 iken piksel oranı biraz farklıdır).
Operatör dik fikstürü sonradan onaylarsa :func:`confirm_face_perpendicular` yalnızca diklik nedenli
LOW_CONFIDENCE'ı kaldırır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from core.status import MeasurementStatus
from core.types import UNIT_MM, UNIT_PCT, MeasuredValue

if TYPE_CHECKING:
    from calibration.scale_model import ScaleCalibration

MIN_POINTS = 12
MIN_ROTATIONS = 3
FERET_DIRECTIONS = 180
METHOD_ELLIPSE = "elips_uydurma"
METHOD_FERET = "feret_izdusum"
METHOD_ROTATION = "donerek_yan_olcum"
PERPENDICULAR_NOTE_PREFIX = "Kesim yüzünün kameraya dikliği doğrulanmadı"
PERPENDICULAR_CONFIRMED_NOTE = "Kesim yüzünün dikliği operatör tarafından doğrulandı (sabit fikstür)"


@dataclass(frozen=True)
class ShapeResult:
    view: str                                     # ROUND | SIDE | ROTATION
    status: MeasurementStatus
    d_max: MeasuredValue
    d_min: MeasuredValue
    d_mean: MeasuredValue
    ovality_abs: MeasuredValue
    ovality_pct: MeasuredValue
    feret_max_px: float | None = None
    feret_min_px: float | None = None
    out_of_roundness_px: float | None = None      # radyal tepe-tepe sapma
    ellipse_angle_deg: float | None = None
    longitudinal: dict[str, Any] = field(default_factory=dict)   # yan görünüş: boyuna değişim
    notes: tuple[str, ...] = ()
    # v0.19 (Faz 2): ISO 1101 dairesellik (measurement.roundness.RoundnessResult.as_dict + mm karşılıkları)
    roundness: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        def mv(v: MeasuredValue) -> dict[str, Any]:
            return {"value": v.value, "unit": v.unit, "status": v.status.value, "method": v.method,
                    "std_uncertainty": v.std_uncertainty, "calibration_id": v.calibration_id,
                    "notes": list(v.notes)}
        return {"view": self.view, "status": self.status.value, "d_max": mv(self.d_max), "d_min": mv(self.d_min),
                "d_mean": mv(self.d_mean), "ovality_abs": mv(self.ovality_abs), "ovality_pct": mv(self.ovality_pct),
                "feret_max_px": self.feret_max_px, "feret_min_px": self.feret_min_px,
                "out_of_roundness_px": self.out_of_roundness_px, "ellipse_angle_deg": self.ellipse_angle_deg,
                "longitudinal": dict(self.longitudinal), "notes": list(self.notes),
                "roundness": dict(self.roundness)}


def _na(status: MeasurementStatus, method: str, unit: str, note: str | None = None) -> MeasuredValue:
    return MeasuredValue.not_measured(status, method, unit=unit, note=note)


def _empty(view: str, status: MeasurementStatus, note: str, **extra: Any) -> ShapeResult:
    m = METHOD_ELLIPSE if view == "ROUND" else METHOD_ROTATION
    return ShapeResult(view, status, _na(status, m, UNIT_MM, note), _na(status, m, UNIT_MM), _na(status, m, UNIT_MM),
                       _na(status, m, UNIT_MM), _na(status, m, UNIT_PCT), notes=(note,), **extra)


def feret_diameters(points: np.ndarray, n_dir: int = FERET_DIRECTIONS) -> tuple[float, float, float]:
    """(en küçük genişlik, en büyük genişlik, en küçüğün yönü °) — izdüşüm genişlikleri."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    th = np.linspace(0, math.pi, n_dir, endpoint=False)
    proj = p @ np.stack([np.cos(th), np.sin(th)])
    w = proj.max(axis=0) - proj.min(axis=0)
    i = int(np.argmin(w))
    return float(w[i]), float(w.max()), float(math.degrees(th[i]))


def _circle_peak_to_peak(p: np.ndarray) -> float:
    A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    b = (p ** 2).sum(axis=1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
    return float(r.max() - r.min())


def _roundness(p: np.ndarray, u_px: float | None, scale: "ScaleCalibration | None") -> dict[str, Any]:
    """ISO 1101 dairesellik (MZC/LSC/MCC/MIC). Fark büyüklükleri yalnız ölçek eğimiyle mm'ye çevrilir."""
    from measurement.roundness import roundness

    try:
        r = roundness(p, u_px)
    except ValueError as exc:
        return {"error": str(exc)}
    d = r.as_dict()
    if scale is not None and scale.kind.value == "ROUND":
        k = scale.mm_per_px
        d.update({"mzc_mm": r.mzc_px * k, "lsc_mm": r.lsc_px * k, "calibration_id": scale.calibration_id,
                  "noise_floor_mm": None if r.noise_floor_px is None else r.noise_floor_px * k})
    return d


def _px_to_mm(value_px: float, u_px: float | None, scale: "ScaleCalibration", absolute: bool,
              method: str, status: MeasurementStatus, notes: list[str]) -> MeasuredValue:
    if absolute:
        v, u, extra = scale.convert(value_px, u_px)
        notes = notes + extra
    else:
        v, u = value_px * scale.mm_per_px, (u_px * scale.mm_per_px if u_px is not None else None)
    return MeasuredValue(v, UNIT_MM, status, method, std_uncertainty=u,
                         expanded_uncertainty=2 * u if u is not None else None,
                         coverage_factor=2.0 if u is not None else None,
                         calibration_id=scale.calibration_id, notes=tuple(notes))


def round_shape(edge_points: np.ndarray | list, scale: "ScaleCalibration | None" = None,
                face_perpendicular: bool = False, u_px: float | None = None) -> ShapeResult:
    """Uç kesit dış kenar noktalarından biçim ölçüleri. ``u_px``: tek kenar noktası konum belirsizliği."""
    p = np.asarray(edge_points, np.float64).reshape(-1, 2)
    if len(p) < MIN_POINTS:
        return _empty("ROUND", MeasurementStatus.INVALID, f"Elips için yetersiz kenar noktası ({len(p)} < {MIN_POINTS})")
    (_, _), (ax1, ax2), ang = cv2.fitEllipse(p.astype(np.float32))
    d_max_px, d_min_px = float(max(ax1, ax2)), float(min(ax1, ax2))
    if d_min_px <= 0:
        return _empty("ROUND", MeasurementStatus.INVALID, "Elips uydurulamadı")
    angle = float(ang if ax1 >= ax2 else (ang + 90.0) % 180.0)
    f_min, f_max, _ = feret_diameters(p)
    oor = _circle_peak_to_peak(p)
    rnd = _roundness(p, u_px, scale)
    d_mean_px = 0.5 * (d_max_px + d_min_px)
    oval_px = d_max_px - d_min_px
    oval_pct = 100.0 * oval_px / d_mean_px
    # Eksen başına belirsizlik: nokta belirsizliği / sqrt(n/4) (her eksen ~n/4 noktayla belirlenir)
    u_axis = (u_px / math.sqrt(max(len(p) / 4.0, 1.0))) if u_px is not None else None
    u_oval = math.sqrt(2) * u_axis if u_axis is not None else None

    status = MeasurementStatus.OK
    notes: list[str] = []
    reasons: list[str] = []                       # LOW_CONFIDENCE nedenleri (confirm_face_perpendicular için)
    if face_perpendicular:
        notes.append(PERPENDICULAR_CONFIRMED_NOTE)
    else:
        status = MeasurementStatus.LOW_CONFIDENCE
        reasons.append("PERPENDICULAR")
        tilt = math.degrees(math.acos(min(d_min_px / d_max_px, 1.0)))
        notes.append(f"Kesim yüzünün kameraya dikliği doğrulanmadı: ölçülen elipslik {tilt:.1f}° eğik bakıştan da "
                     "kaynaklanabilir. Ovalite yalnızca dik fikstürle anlamlıdır.")
    if f_max > 0 and abs(f_max - d_max_px) / f_max > 0.03:
        notes.append("Elips ve Feret çapları %3'ten fazla farklı: kesit elips biçiminde değil "
                     "(düz/çok damarlı kablo veya kenar hatası)")
        status = MeasurementStatus.LOW_CONFIDENCE
        reasons.append("FERET")

    if scale is None or scale.kind.value != "ROUND":
        s = MeasurementStatus.NOT_CALIBRATED if scale is None else MeasurementStatus.CALIBRATION_MISMATCH
        note = "Ölçek yok: değerler yalnızca piksel" if scale is None else "Ölçek uç kesit görünüşü için değil"
        mm = [_na(s, METHOD_ELLIPSE, UNIT_MM, note) for _ in range(4)]
        d_max_v, d_min_v, d_mean_v, oval_abs_v = mm
    else:
        d_max_v = _px_to_mm(d_max_px, u_axis, scale, True, METHOD_ELLIPSE, status, notes)
        d_min_v = _px_to_mm(d_min_px, u_axis, scale, True, METHOD_ELLIPSE, status, notes)
        d_mean_v = _px_to_mm(d_mean_px, u_axis / math.sqrt(2) if u_axis else None, scale, True, METHOD_ELLIPSE,
                             status, notes)
        oval_abs_v = _px_to_mm(oval_px, u_oval, scale, False, METHOD_ELLIPSE, status,
                               notes + ["Fark yalnızca ölçek eğimiyle çevrildi (sabit terim sadeleşir)"])
    # Ölçek yoksa yüzde piksel oranından; ölçek varsa mm değerlerinden (regresyonun sabit terimi b
    # D_mean'i değiştirir, piksel oranı o zaman mm oranından biraz farklı olur).
    if d_mean_v.value is not None and oval_abs_v.value is not None and d_mean_v.value > 0:
        oval_pct = 100.0 * oval_abs_v.value / d_mean_v.value
        u_pct = 100.0 * oval_abs_v.std_uncertainty / d_mean_v.value if oval_abs_v.std_uncertainty is not None else None
        pct_note = "(D_max − D_min) / D_mean, mm değerlerinden"
    else:
        u_pct = 100.0 * u_oval / d_mean_px if u_oval is not None else None
        pct_note = "(D_max − D_min) / D_mean, piksel oranından (ölçek yok)"
    oval_pct_v = MeasuredValue(oval_pct, UNIT_PCT, status, METHOD_ELLIPSE, std_uncertainty=u_pct,
                               notes=(pct_note,))
    return ShapeResult("ROUND", status, d_max_v, d_min_v, d_mean_v, oval_abs_v, oval_pct_v,
                       feret_max_px=f_max, feret_min_px=f_min, out_of_roundness_px=oor, ellipse_angle_deg=angle,
                       longitudinal={"d_max_px": d_max_px, "d_min_px": d_min_px, "d_mean_px": d_mean_px,
                                     "low_confidence_reasons": reasons},
                       notes=tuple(notes), roundness=rnd)


def confirm_face_perpendicular(shape: ShapeResult | None) -> ShapeResult | None:
    """Operatör kesim yüzünün dik olduğunu (sabit fikstür) onayladığında uç kesit sonucunu günceller.

    Yalnızca dikliğin doğrulanmamış olmasından gelen LOW_CONFIDENCE kaldırılır; başka neden (ör. elips ile
    Feret çaplarının uyuşmaması) varsa durum LOW_CONFIDENCE kalır. Uç kesit dışındaki sonuçlar değişmez.
    """
    if shape is None or shape.view != "ROUND" or shape.status is not MeasurementStatus.LOW_CONFIDENCE:
        return shape
    old = list(shape.longitudinal.get("low_confidence_reasons") or [])
    if "PERPENDICULAR" not in old:
        return shape
    reasons = [r for r in old if r != "PERPENDICULAR"]
    status = MeasurementStatus.LOW_CONFIDENCE if reasons else MeasurementStatus.OK

    def up(v: MeasuredValue) -> MeasuredValue:
        if v.status is not MeasurementStatus.LOW_CONFIDENCE:
            return v                               # ör. NOT_CALIBRATED olduğu gibi kalır
        return replace(v, status=status, notes=tuple(n for n in v.notes if not n.startswith(PERPENDICULAR_NOTE_PREFIX)))

    notes = tuple(n for n in shape.notes if not n.startswith(PERPENDICULAR_NOTE_PREFIX)) + (PERPENDICULAR_CONFIRMED_NOTE,)
    return replace(shape, status=status, d_max=up(shape.d_max), d_min=up(shape.d_min), d_mean=up(shape.d_mean),
                   ovality_abs=up(shape.ovality_abs), ovality_pct=up(shape.ovality_pct), notes=notes,
                   longitudinal=dict(shape.longitudinal, low_confidence_reasons=reasons,
                                     face_perpendicular="operator"))


def side_shape(stats_px: dict[str, float], scale: "ScaleCalibration | None" = None) -> ShapeResult:
    """Yan görünüş: ovalite NOT_APPLICABLE; kesitler arası (boyuna) çap değişimi raporlanır."""
    note = ("Tek yan görüntüden ovalite ölçülemez: kabloyu kendi ekseni etrafında döndürüp en az "
            f"{MIN_ROTATIONS} açıda ölçün (ovality_from_rotations)")
    res = _empty("SIDE", MeasurementStatus.NOT_APPLICABLE, note)
    if not stats_px or stats_px.get("n", 0) < 3:
        return res
    lo, hi, med = stats_px["min"], stats_px["max"], stats_px["median"]
    lon: dict[str, Any] = {"min_px": lo, "max_px": hi, "median_px": med, "std_px": stats_px.get("std"),
                           "n": stats_px.get("n"), "range_pct": 100.0 * (hi - lo) / med if med > 0 else None}
    if scale is not None and scale.kind.value == "SIDE":
        lon["range_mm"] = (hi - lo) * scale.mm_per_px
        lon["calibration_id"] = scale.calibration_id
    return ShapeResult(res.view, res.status, res.d_max, res.d_min, res.d_mean, res.ovality_abs, res.ovality_pct,
                       longitudinal=lon, notes=res.notes)


def ovality_from_rotations(diameters: list[MeasuredValue], angles_deg: list[float] | None = None) -> ShapeResult:
    """Aynı noktada farklı dönüş açılarında alınmış yan görünüş çaplarından ovalite.

    Tüm değerler aynı birimde ve (mm ise) aynı kalibrasyonla olmalı. Ölçülemeyen değerler atlanır.
    Açılar 180°'yi eşit aralıklarla kapsamıyorsa gerçek D_max/D_min kaçırılabilir (uyarı).
    """
    ok = [d for d in diameters if d.value is not None and d.status.has_value]
    if len(ok) < MIN_ROTATIONS:
        return _empty("ROTATION", MeasurementStatus.INVALID,
                      f"En az {MIN_ROTATIONS} geçerli açı ölçümü gerekli ({len(ok)} var)")
    units = {d.unit for d in ok}
    cals = {d.calibration_id for d in ok}
    if len(units) > 1 or len(cals) > 1:
        return _empty("ROTATION", MeasurementStatus.CALIBRATION_MISMATCH,
                      "Ölçümler farklı birim veya kalibrasyonla alınmış")
    v = np.array([d.value for d in ok], np.float64)
    u = [d.std_uncertainty for d in ok]
    i_max, i_min = int(np.argmax(v)), int(np.argmin(v))
    dmax, dmin, dmean = float(v[i_max]), float(v[i_min]), float(v.mean())
    status = MeasurementStatus.OK if all(d.status is MeasurementStatus.OK for d in ok) else MeasurementStatus.LOW_CONFIDENCE
    notes = [f"{len(ok)} açıda yan ölçüm"]
    if angles_deg is not None and len(angles_deg) == len(diameters):
        a = np.sort(np.mod([angles_deg[k] for k, d in enumerate(diameters) if d in ok], 180.0))
        gaps = np.diff(np.concatenate([a, [a[0] + 180.0]]))
        if gaps.max() > 180.0 / len(ok) * 1.5:
            notes.append(f"Açılar düzensiz (en büyük boşluk {gaps.max():.0f}°): gerçek en büyük/en küçük çap "
                         "kaçırılmış olabilir")
            status = MeasurementStatus.LOW_CONFIDENCE
    unit = ok[0].unit
    cal = ok[0].calibration_id
    u_max, u_min = u[i_max], u[i_min]
    u_diff = math.hypot(u_max, u_min) if u_max is not None and u_min is not None else None

    def mv(x: float, ux: float | None, unit_: str = unit) -> MeasuredValue:
        return MeasuredValue(x, unit_, status, METHOD_ROTATION, std_uncertainty=ux, calibration_id=cal)

    oval_pct = 100.0 * (dmax - dmin) / dmean
    return ShapeResult("ROTATION", status, mv(dmax, u_max), mv(dmin, u_min), mv(dmean, None),
                       mv(dmax - dmin, u_diff), mv(oval_pct, 100.0 * u_diff / dmean if u_diff else None, UNIT_PCT),
                       notes=tuple(notes))
