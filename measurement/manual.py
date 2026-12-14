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

    d_mm = _length_mm(a, b, dist_px, u_px, u_pts, scale, validity, method, notes, status)
    return ManualMeasurement(a, b, d_px, d_mm, angle, (snapped[0], snapped[1]), tuple(notes))


def _length_mm(a, b, dist_px: float, u_px: float, u_pts, scale, validity, method: str, notes: list[str],
               status: MeasurementStatus) -> MeasuredValue:
    """İki nokta arası uzunluğun mm karşılığı (düzlem kalibrasyonu, pim regresyonu eğimi veya hızlı ölçek)."""
    if scale is None:
        return MeasuredValue.not_measured(MeasurementStatus.NOT_CALIBRATED, method,
                                          note="Ölçek yok: uzaklık yalnızca piksel olarak gösterilir.")
    elif validity is not None and not validity.mm_allowed:
        return MeasuredValue.not_measured(MeasurementStatus.CALIBRATION_MISMATCH, method,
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
        return MeasuredValue(value, UNIT_MM, st, method, std_uncertainty=u, expanded_uncertainty=2 * u,
                             coverage_factor=2.0, calibration_id=scale.calibration_id, notes=tuple(mm_notes))


# ---------------------------------------------------------------- Faz 4: çok nokta, çember, çizgi profili

METHOD_POLY = "manuel_cok_nokta"
METHOD_CIRCLE = "manuel_cember_uydurma"
METHOD_PROFILE = "manuel_cizgi_profili_esf"
PROFILE_EDGE_K = 6.0          # kenar tepe eşiği: gradyan gürültüsünün katı


@dataclass(frozen=True)
class PolylineMeasurement:
    points: tuple[tuple[float, float], ...]
    length_px: MeasuredValue
    length_mm: MeasuredValue
    segments_mm: tuple[float | None, ...]


def measure_polyline(points, scale=None, validity=None, click_u_px: float = CLICK_U_PX) -> PolylineMeasurement:
    """Kırık çizgi uzunluğu (≥ 2 nokta). Her parça ayrı çevrilir (düzlemde konuma bağlı ölçek)."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 2:
        raise ValueError("En az iki nokta gerekir")
    segs = [measure_two_points(pts[i], pts[i + 1], scale, click_u_px=click_u_px, validity=validity)
            for i in range(len(pts) - 1)]
    L = sum(sg.distance_px.value for sg in segs)
    # iç noktalar iki parçada ortaktır; uçlardaki tıklama belirsizliği bağımsız sayılır (tutucu: √n_nokta)
    u_px = click_u_px * math.sqrt(len(pts))
    notes = ("Operatör seçimi: nokta konum belirsizliği tıklama çözünürlüğüyle sınırlı",)
    lp = MeasuredValue(L, UNIT_PX, MeasurementStatus.OK, METHOD_POLY, std_uncertainty=u_px,
                       expanded_uncertainty=2 * u_px, coverage_factor=2.0, notes=notes)
    mms = [sg.distance_mm for sg in segs]
    if all(m.value is not None for m in mms):
        v = sum(m.value for m in mms)
        k = v / L if L > 0 else 0.0
        u_scale = sum((m.std_uncertainty or 0.0) for m in mms)      # ölçek bileşeni parçalar arasında ilişkili
        u = math.hypot(u_px * k, u_scale)
        st = MeasurementStatus.LOW_CONFIDENCE if any(m.status is not MeasurementStatus.OK for m in mms) \
            else MeasurementStatus.OK
        lm = MeasuredValue(v, UNIT_MM, st, METHOD_POLY, std_uncertainty=u, expanded_uncertainty=2 * u,
                           coverage_factor=2.0, calibration_id=mms[0].calibration_id,
                           notes=tuple(dict.fromkeys(n for m in mms for n in m.notes)))
    else:
        lm = replace_method(mms[0], METHOD_POLY)
    return PolylineMeasurement(tuple(pts), lp, lm, tuple(m.value for m in mms))


def replace_method(mv: MeasuredValue, method: str) -> MeasuredValue:
    from dataclasses import replace

    return replace(mv, method=method)


@dataclass(frozen=True)
class CircleMeasurement:
    points: tuple[tuple[float, float], ...]      # (yapıştırılmış) kenar noktaları
    center: tuple[float, float]
    diameter_px: MeasuredValue
    diameter_mm: MeasuredValue
    rms_px: float
    n_snapped: int


def measure_circle(points, scale=None, gray: np.ndarray | None = None, snap: bool = True, validity=None,
                   view: str = "ROUND", click_u_px: float = CLICK_U_PX) -> CircleMeasurement:
    """Kenar üzerinde seçilen ≥ 3 noktadan geometrik çember → çap. ``snap``: her nokta, noktaların ağırlık
    merkezinden geçen radyal doğrultuda en yakın kenara ESF ile yapıştırılır. mm: belirsizlik motoru (çap;
    pim regresyonunun sabit terimi dahil)."""
    from measurement.circle_fit import CircleFitError, fit_circle

    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("Çember için en az 3 nokta gerekir")
    notes: list[str] = []
    n_snap = 0
    if snap and gray is not None:
        import cv2

        g = gray.astype(np.float32) if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY).astype(np.float32)
        c0 = pts.mean(axis=0)
        try:
            f0 = fit_circle(pts) if len(pts) >= 3 else None
            c0 = np.array([f0.cx, f0.cy])
        except CircleFitError:
            pass
        out = []
        for p in pts:
            r = snap_to_edge(g, (p[0], p[1]), (p[0] - c0[0], p[1] - c0[1]))
            if r is None:
                out.append(p)
            else:
                out.append(np.array(r[0]))
                n_snap += 1
        pts = np.array(out)
        if n_snap < len(pts):
            notes.append(f"{len(pts) - n_snap} nokta kenara yapıştırılamadı (tıklanan konum kullanıldı)")
    try:
        fit = fit_circle(pts)
    except CircleFitError as exc:
        raise ValueError(f"Çember uydurulamadı: {exc}") from exc
    d = 2 * fit.r
    u_d = fit.u_diameter if fit.u_diameter is not None else 2 * click_u_px / math.sqrt(len(pts))
    if len(pts) < 5:
        notes.append("5'ten az nokta: çap belirsizliği güvenilir değil (en az 8 nokta önerilir)")
    dpx = MeasuredValue(d, UNIT_PX, MeasurementStatus.OK, METHOD_CIRCLE, std_uncertainty=u_d,
                        expanded_uncertainty=2 * u_d, coverage_factor=2.0, notes=tuple(notes))
    if scale is None:
        dmm = MeasuredValue.not_measured(MeasurementStatus.NOT_CALIBRATED, METHOD_CIRCLE,
                                         note="Ölçek yok: çap yalnızca piksel olarak gösterilir.")
    elif validity is not None and not validity.mm_allowed:
        dmm = MeasuredValue.not_measured(MeasurementStatus.CALIBRATION_MISMATCH, METHOD_CIRCLE,
                                         note="Kalibrasyon geçersiz: " + "; ".join(validity.reasons))
    elif scale.is_validated:
        from uncertainty.engine import diameter_uncertainty

        du = diameter_uncertainty(d, u_d, scale, view, at=(fit.cx, fit.cy))
        st = MeasurementStatus.LOW_CONFIDENCE if (validity is not None and validity.level == "UYARI") \
            else MeasurementStatus.OK
        dmm = MeasuredValue(du.value_mm, UNIT_MM, st, METHOD_CIRCLE, std_uncertainty=du.u_mm,
                            expanded_uncertainty=du.U_mm, coverage_factor=2.0, calibration_id=scale.calibration_id,
                            notes=tuple(notes) + du.notes)
    else:
        v, u, extra = scale.convert(d, u_d)
        dmm = MeasuredValue(v, UNIT_MM, MeasurementStatus.LOW_CONFIDENCE, METHOD_CIRCLE, std_uncertainty=u,
                            expanded_uncertainty=None if u is None else 2 * u,
                            coverage_factor=None if u is None else 2.0, calibration_id=scale.calibration_id,
                            notes=tuple(notes) + tuple(extra) + ("TAHMİNİ: tek referanslı hızlı ölçek",))
    return CircleMeasurement(tuple((float(x), float(y)) for x, y in pts), (float(fit.cx), float(fit.cy)), dpx, dmm,
                             float(fit.rms), n_snap)


@dataclass(frozen=True)
class ProfileEdge:
    s_px: float                 # çizgi başından uzaklık
    x: float
    y: float
    u_px: float | None
    polarity: str               # YUKSELEN / DUSEN (çizgi yönünde parlaklık)


@dataclass(frozen=True)
class LineProfile:
    p1: tuple[float, float]
    p2: tuple[float, float]
    s: tuple[float, ...]
    values: tuple[float, ...]
    edges: tuple[ProfileEdge, ...]
    widths: tuple[ManualMeasurement, ...]     # ardışık kenarlar arası (kenardan kenara)


def line_profile(gray: np.ndarray, p1, p2, scale=None, validity=None, step: float = 0.25,
                 edge_k: float = PROFILE_EDGE_K) -> LineProfile:
    """İki nokta arasındaki parlaklık profili, ESF ile alt piksel kenarlar ve ardışık kenarlar arası genişlikler
    (ör. elle yalıtım kalınlığı: iletken kenarı → yalıtım dış kenarı)."""
    import cv2

    from measurement.edge_subpixel import estimate_noise_sigma, fit_esf

    g = gray.astype(np.float32) if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY).astype(np.float32)
    a = np.array(p1, np.float64)
    b = np.array(p2, np.float64)
    L = float(np.hypot(*(b - a)))
    if L < 4:
        raise ValueError("Çizgi çok kısa")
    d = (b - a) / L
    s = np.arange(0.0, L + step / 2, step)
    xs = (a[0] + s * d[0]).astype(np.float32)[None, :]
    ys = (a[1] + s * d[1]).astype(np.float32)[None, :]
    prof = cv2.remap(g, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0].astype(np.float64)
    noise = max(estimate_noise_sigma(g), 0.5)
    gr = np.gradient(prof, step)
    sm = np.convolve(np.abs(gr), np.ones(5) / 5, mode="same")
    # gürültünün türevi: σ_g ≈ σ·√2 / (2·adım) ölçeğinde; 1 px'lik farkla eşik
    thr = edge_k * noise / 1.0
    peaks = [i for i in range(2, len(sm) - 2)
             if sm[i] >= thr and sm[i] == sm[max(0, i - 8):i + 9].max()]
    edges: list[ProfileEdge] = []
    for i in peaks:
        lo, hi = max(0, i - int(6 / step)), min(len(s), i + int(6 / step) + 1)
        f = fit_esf(s[lo:hi], prof[lo:hi], float(s[i]), 1.5)
        if not f.ok or f.s0 is None or abs(f.s0 - s[i]) > 2.0:
            continue
        if edges and f.s0 - edges[-1].s_px < 1.0:
            continue
        x, y = a + f.s0 * d
        edges.append(ProfileEdge(float(f.s0), float(x), float(y), f.u_s0, "YUKSELEN" if gr[i] > 0 else "DUSEN"))
    widths = []
    for e1, e2 in zip(edges, edges[1:]):
        widths.append(measure_two_points((e1.x, e1.y), (e2.x, e2.y), scale, validity=validity,
                                         click_u_px=math.hypot(e1.u_px or CLICK_U_PX, e2.u_px or CLICK_U_PX)
                                         / math.sqrt(2)))
    return LineProfile((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), tuple(map(float, s)),
                       tuple(map(float, prof)), tuple(edges), tuple(widths))


@dataclass(frozen=True)
class Comparison:
    manual: float
    auto: float
    diff: float
    En: float | None             # |fark| / √(U_m² + U_o²); |En| ≤ 1 → tutarlı (ISO 13528)
    consistent: bool | None
    unit: str

    def text_tr(self) -> str:
        t = f"Manuel {self.manual:.3f} {self.unit}, otomatik {self.auto:.3f} {self.unit}, fark {self.diff:+.3f}"
        if self.En is not None:
            t += f"; En = {self.En:.2f} → " + ("tutarlı (|En| ≤ 1)" if self.consistent else "TUTARSIZ (|En| > 1)")
        else:
            t += "; belirsizlik eksik, En hesaplanmadı"
        return t


def compare_with_auto(manual: MeasuredValue, auto: MeasuredValue) -> Comparison | None:
    """Aynı birimde iki ölçüm; En sayısı (genişletilmiş belirsizliklerle)."""
    if manual.value is None or auto.value is None or manual.unit != auto.unit:
        return None
    diff = manual.value - auto.value
    Um, Ua = manual.expanded_uncertainty, auto.expanded_uncertainty
    En = None
    if Um is not None and Ua is not None and (Um > 0 or Ua > 0):
        En = abs(diff) / math.hypot(Um, Ua)
    return Comparison(manual.value, auto.value, diff, En, None if En is None else En <= 1.0, manual.unit)
