"""Elle iki nokta ölçümü: operatörün görüntüde seçtiği iki nokta arası uzaklık (px ve kalibrasyonla mm).

* ``snap=True``: her nokta, iki nokta doğrultusu boyunca en yakın belirgin kenara ESF ile alt piksel
  yapıştırılır (kenardan kenara genişlik ölçümü: ör. yalıtım kalınlığı, iletken çapı). Yapıştırılan noktanın
  konum belirsizliği ESF kovaryansından gelir. Kenar bulunamazsa nokta olduğu gibi kalır ve not düşülür.
* Yapıştırılmayan (serbest) noktanın konum belirsizliği tıklama çözünürlüğüdür: varsayılan 0,5 px / √3
  (dikdörtgen) — gösterim ölçeği küçükse bu daha büyüktür; sonuç "operatör seçimi" notu taşır.
* mm dönüşümü: düzlem kalibrasyonu varsa iki noktanın düzlem koordinatlarından (yön ve konuma bağlı ölçek);
  yalnız pim regresyonu varsa eğim ``a`` ile (sabit terim ``b`` uzunluk farkında sadeleşmez, kenardan kenara
  ölçümde kenar yanlılığı içerir — not düşülür). Ölçek yoksa yalnız px.
Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.status import MeasurementStatus
from core.types import UNIT_MM, UNIT_PX, MeasuredValue

CLICK_U_PX = 0.5 / math.sqrt(3.0)
SNAP_HALF_WINDOW_PX = 8.0
METHOD = "manuel_iki_nokta"
METHOD_SNAP = "manuel_iki_nokta_kenar_esf"


@dataclass(frozen=True)
class ManualMeasurement:
    p1: tuple[float, float]
    p2: tuple[float, float]
    distance_px: MeasuredValue
    distance_mm: MeasuredValue
    angle_deg: float                       # görüntü x eksenine göre
    snapped: tuple[bool, bool]
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        def mv(v: MeasuredValue) -> dict:
            return {"value": v.value, "unit": v.unit, "status": v.status.value, "method": v.method,
                    "std_uncertainty": v.std_uncertainty, "expanded_uncertainty": v.expanded_uncertainty,
                    "calibration_id": v.calibration_id, "notes": list(v.notes)}
        return {"p1": list(self.p1), "p2": list(self.p2), "distance_px": mv(self.distance_px),
                "distance_mm": mv(self.distance_mm), "angle_deg": self.angle_deg, "snapped": list(self.snapped),
                "notes": list(self.notes)}


def snap_to_edge(gray_f: np.ndarray, p: tuple[float, float], direction: tuple[float, float],
                 half_window: float = SNAP_HALF_WINDOW_PX) -> tuple[tuple[float, float], float | None] | None:
    """``p`` noktasını ``direction`` doğrultusunda en güçlü kenara ESF ile yapıştırır. Dönüş: (nokta, u_px) | None."""
    import cv2

    from measurement.edge_subpixel import fit_esf

    d = np.asarray(direction, np.float64)
    nrm = float(np.hypot(*d))
    if nrm < 1e-9:
        return None
    d = d / nrm
    s = np.arange(-half_window, half_window + 0.125, 0.25)
    xs = (p[0] + s * d[0]).astype(np.float32).reshape(1, -1)
    ys = (p[1] + s * d[1]).astype(np.float32).reshape(1, -1)
    prof = cv2.remap(np.asarray(gray_f, np.float32), xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=np.nan).ravel().astype(np.float64)
    ok = np.isfinite(prof)
    if ok.sum() < 12:
        return None
    g = np.abs(np.gradient(np.where(ok, prof, np.nanmean(prof))))
    g = np.convolve(g, np.ones(5) / 5, mode="same")
    k = int(np.argmax(np.where(ok, g, -1)))
    fit = fit_esf(s[ok], prof[ok], float(s[k]), 1.5)
    if not fit.ok or fit.s0 is None or abs(fit.s0 - s[k]) > 3.0:
        return None
    return (float(p[0] + fit.s0 * d[0]), float(p[1] + fit.s0 * d[1])), fit.u_s0


def measure_two_points(p1, p2, scale=None, gray: np.ndarray | None = None, snap: bool = False,
                       click_u_px: float = CLICK_U_PX, validity=None) -> ManualMeasurement:
    """``scale``: ``ScaleCalibration`` | None; ``validity``: ``calibration.validity.CalibrationValidity`` | None
    (verilir ve mm'ye izin vermiyorsa mm üretilmez)."""
    a = (float(p1[0]), float(p1[1]))
    b = (float(p2[0]), float(p2[1]))
    notes: list[str] = []
    snapped = [False, False]
    u_pts = [click_u_px, click_u_px]
    if snap and gray is not None:
        g = gray.astype(np.float32) if gray.ndim == 2 else None
        if g is None:
            import cv2

            g = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dirv = (b[0] - a[0], b[1] - a[1])
        for i, pt in enumerate((a, b)):
            r = snap_to_edge(g, pt, dirv)
            if r is None:
                notes.append(f"{i + 1}. nokta için kenar bulunamadı; tıklanan konum kullanıldı")
                continue
            snapped[i] = True
            u_pts[i] = r[1] if r[1] is not None else click_u_px
            if i == 0:
                a = r[0]
            else:
                b = r[0]
    dist_px = math.hypot(b[0] - a[0], b[1] - a[1])
    angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    u_px = math.hypot(*u_pts)
    method = METHOD_SNAP if all(snapped) else METHOD
    if not all(snapped):
        notes.append("Operatör seçimi: nokta konum belirsizliği tıklama çözünürlüğüyle sınırlı")
    status = MeasurementStatus.OK if dist_px > 0 else MeasurementStatus.INVALID
    d_px = MeasuredValue(dist_px, UNIT_PX, status, method, std_uncertainty=u_px, expanded_uncertainty=2 * u_px,
                         coverage_factor=2.0, notes=tuple(notes))

    if scale is None:
        d_mm = MeasuredValue.not_measured(MeasurementStatus.NOT_CALIBRATED, method,
                                          note="Ölçek yok: uzaklık yalnızca piksel olarak gösterilir.")
    elif validity is not None and not validity.mm_allowed:
        d_mm = MeasuredValue.not_measured(MeasurementStatus.CALIBRATION_MISMATCH, method,
                                          note="Kalibrasyon geçersiz: " + "; ".join(validity.reasons))
    else:
        mm_notes = list(notes)
        st = status
        pc = scale.plane_calibration() if hasattr(scale, "plane_calibration") else None
        if pc is not None:
            u_mean = 0.5 * (u_pts[0] + u_pts[1])
            value, u, extra = pc.distance_mm(a, b, u_mean)
            mm_notes += extra
            mm_notes.append("Düzlem (homografi) kalibrasyonu: konuma ve yöne bağlı ölçek")
            if extra and st is MeasurementStatus.OK:
                st = MeasurementStatus.LOW_CONFIDENCE
        else:
            k = scale.mm_per_px
            value = dist_px * k
            u = u_px * k
            if scale.regression is not None:
                from calibration.scale import PinRegression

                (vaa, _), _ = PinRegression.from_dict(scale.regression).cov
                u = math.hypot(u, dist_px * math.sqrt(max(vaa, 0.0)))
                mm_notes.append("Pim regresyonu eğimiyle (a) çevrildi; sabit terim (b) uzunlukta kullanılmadı")
            if not scale.is_validated:
                st = MeasurementStatus.LOW_CONFIDENCE
                mm_notes.append("TAHMİNİ: tek referanslı hızlı ölçek")
            mm_notes.append("Tek ölçek varsayımı: X/Y farkı ve perspektif dahil değil (düzlem kalibrasyonu yok)")
        if validity is not None and validity.level == "UYARI" and st is MeasurementStatus.OK:
            st = MeasurementStatus.LOW_CONFIDENCE
            mm_notes += list(validity.reasons)
        d_mm = MeasuredValue(value, UNIT_MM, st, method, std_uncertainty=u, expanded_uncertainty=2 * u,
                             coverage_factor=2.0, calibration_id=scale.calibration_id, notes=tuple(mm_notes))
    return ManualMeasurement(a, b, d_px, d_mm, angle, (snapped[0], snapped[1]), tuple(notes))
