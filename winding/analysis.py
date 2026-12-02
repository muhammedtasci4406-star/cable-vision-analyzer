"""Sargı analizi (yan görünüş, ön ışık): tip, tel açısı, adım, aralık.

Yöntem (Qt'siz):

1. **Kablo bandı:** yan görünüş dedektörü (``image_processing.live_diameter``) eksen açısını,
   dış çapı (D, px) ve eksen çizgisini verir. Bulunamazsa görüntünün tamamı yatay eksenli
   kablo kabul edilir (uyarı ile).
2. **Yüzeyi açma:** silindir yüzeyi ``y = y0 + R·sin(s/R)`` ile yeniden örneklenir; s çevre
   boyunca yay uzunluğudur. Açılmış görüntüde helis teller düz çizgidir ve eksenle yaptıkları
   açı gerçek tel açısı α'dır (izdüşüm sıkışması giderilir). Kenara yakın %20'lik şerit
   kullanılmaz (aşırı eğim).
3. **Frekans analizi:** Hann pencereli, sıfır dolgulu 2B FFT. En güçlü tepe 1. tel ailesini
   verir; açıca farklı, harmonik olmayan ikinci güçlü tepe 2. aileyi verir. Tepe konumu alt-bin
   (parabolik) olarak incelenir.
4. **Geometri (aile başına, şartname E-10/E-11):**
   * α = atan2(|f_x|, |f_s|) (0° eksene paralel, 90° halka); işaretli açı sarım yönünü verir.
   * tellere dik periyot d = 1/|f|, eksen boyunca tel aralığı p = 1/|f_x|,
     çevre boyunca aralık c = 1/|f_s|, aile tel sayısı tahmini n ≈ π·D/c.
   * helis adımı P = π·D/tan α. Formüldeki D tel merkezlerinin çapıdır; tel çapı bilinmediği için
     dış çap kullanılır ve göreli hata ≈ d_tel/D uyarısı yazılır.
   * aralık: periyoda katlanmış ortalama profilde koyu kısmın oranı × d.
5. **Sınıf (kural tabanlı, doğrulanmamış):** tek aile → α<10° PARALLEL_AXIAL, α>80° PARALLEL_RING,
   aksi SPIRAL; iki aile → spektrumun yarım kafes noktalarında ((m·f1+n·f2)/2) tepe varsa BRAIDED
   (altlı-üstlü örgüde tel her kesişimde üste çıkıp alta dalar: periyot ikilenmesi), yoksa
   CROSS_WOUND. Üst katı alttakini tamamen örten çapraz sarım görüntüde tek aile gibi görünür ve
   SPIRAL çıkar (görüntüden ayırt edilemez). Skor RULE_SCORE'dur, olasılık değildir; sonuç en fazla
   LOW_CONFIDENCE olur.

Belirsizlik: açılmış şerit eksen boyunca 4 alt pencereye bölünür; açı ve periyotların alt
pencereler arası standart sapması / √n görüntü içi standart belirsizlik olarak verilir
(kenar yanlılığı, odak ve ölçek dahil değildir).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from core.status import MeasurementStatus
from core.types import UNIT_DEG, UNIT_MM, UNIT_PX, ClassificationResult, MeasuredValue, ScoreType, WindingClass

COVERAGE_K = 2.0
EDGE_FRACTION = 0.8          # sin(s/R) ≤ 0.8 → kenara yakın bant kullanılmaz
PAD = 4                      # FFT sıfır dolgu katsayısı
MIN_CYCLES = 2.5             # pencere başına en az periyot (düşük frekans bastırma)
MIN_PROMINENCE = 6.0         # tepe / medyan genlik; altında belirgin desen yok
SECOND_FAMILY_RATIO = 0.18   # 2. ailenin 1. aileye göre en küçük genlik oranı
BRAID_INTERMOD_RATIO = 0.10  # yarım kafes tepesi / küçük aile tepesi (sentetik: çapraz ≤0,04, örgü ≈0,22)
BRAID_BALANCE = 0.5          # örgüde iki yön eşit görünür: zayıf aile / güçlü aile en az bu kadar
SYMMETRY_TOL_DEG = 12.0      # çapraz/örgü aileleri ±α simetrik olmalı
MAX_SUB_PERIOD_SPREAD = 0.3  # alt pencereler arası periyot std / periyot; üstünde desen tutarsız (sargı değil)
MAX_SUB_ANGLE_SPREAD = 8.0   # alt pencereler arası açı std (°)

CLASS_TR = {
    WindingClass.SPIRAL: "Spiral (tek yönlü helis)",
    WindingClass.PARALLEL_AXIAL: "Paralel (eksene paralel teller)",
    WindingClass.PARALLEL_RING: "Paralel (eksene dik halkalar)",
    WindingClass.CROSS_WOUND: "Çapraz sarım (iki kat, ters yönlü)",
    WindingClass.BRAIDED: "Örgü (altlı-üstlü)",
    WindingClass.TWISTED_PAIR: "Bükümlü çift",
    WindingClass.CONCENTRIC: "Konsantrik teller",
    WindingClass.FOIL_SHIELD: "Folyo ekran",
    WindingClass.UNKNOWN: "Belirsiz",
}


@dataclass(frozen=True)
class WindingFamily:
    angle: MeasuredValue                 # α, derece (0..90)
    signed_angle_deg: float              # sarım yönü işaretli (−90..90)
    perp_period: MeasuredValue           # tellere dik periyot (px veya mm)
    axial_pitch: MeasuredValue           # eksen boyunca tel aralığı p
    lay_length: MeasuredValue            # helis adımı P = π·D/tan α
    gap: MeasuredValue                   # teller arası boşluk (dik)
    wire_width: MeasuredValue            # görünen tel genişliği (dik)
    n_wires_est: int | None              # ailede tahmini tel sayısı (π·D/c)
    strength: float                      # tepe genliği / medyan (belirginlik)
    freq: tuple[float, float]            # (f_x, f_s) çevrim/px, açılmış yüzeyde

    @property
    def lay_direction(self) -> str:
        return "Z" if self.signed_angle_deg > 0 else "S" if self.signed_angle_deg < 0 else "—"

    def as_dict(self) -> dict[str, Any]:
        def mv(m: MeasuredValue):
            return {"value": m.value, "unit": m.unit, "status": m.status.value,
                    "u": m.std_uncertainty, "U": m.expanded_uncertainty, "k": m.coverage_factor,
                    "calibration_id": m.calibration_id, "notes": list(m.notes)}
        return {"angle": mv(self.angle), "signed_angle_deg": self.signed_angle_deg,
                "lay_direction": self.lay_direction, "perp_period": mv(self.perp_period),
                "axial_pitch": mv(self.axial_pitch), "lay_length": mv(self.lay_length), "gap": mv(self.gap),
                "wire_width": mv(self.wire_width), "n_wires_est": self.n_wires_est,
                "strength": self.strength, "freq": list(self.freq)}


@dataclass(frozen=True)
class WindingResult:
    status: MeasurementStatus
    classification: ClassificationResult
    families: tuple[WindingFamily, ...]
    diameter_px: float | None
    axis_angle_deg: float | None
    center_px: tuple[float, float] | None
    unrolled: np.ndarray | None = field(default=None, repr=False, compare=False)
    warnings: tuple[str, ...] = ()
    processing_ms: float = 0.0
    scale_id: str | None = None

    @property
    def label_tr(self) -> str:
        lab = self.classification.label
        return CLASS_TR.get(lab, "—") if lab is not None else "—"

    def summary_tr(self) -> str:
        if not self.families:
            return f"Sargı: {self.classification.status.message_tr}"
        parts = [f"Sargı tipi: {self.label_tr} (kural skoru {self.classification.score:.2f}, doğrulanmamış)"]
        for i, f in enumerate(self.families, 1):
            unit = f.perp_period.unit
            def v(m, nd=2):
                return "—" if m.value is None else f"{m.value:.{nd}f} {m.unit}"
            txt = (f"Aile {i}: α = {f.angle.value:.1f}°"
                   + (f" ± {f.angle.expanded_uncertainty:.1f}°" if f.angle.expanded_uncertainty is not None else "")
                   + f" ({f.lay_direction}), dik periyot {v(f.perp_period)}, eksen boyunca aralık {v(f.axial_pitch)}, "
                   f"adım P {v(f.lay_length, 1)}, boşluk {v(f.gap)}")
            if f.n_wires_est:
                txt += f", tel sayısı ≈ {f.n_wires_est}"
            parts.append(txt)
            del unit
        return "\n".join(parts)

    def as_dict(self) -> dict[str, Any]:
        c = self.classification
        return {"status": self.status.value, "class": c.label.value if c.label else None, "class_tr": self.label_tr,
                "class_status": c.status.value, "score": c.score, "score_type": c.score_type.value if c.score_type else None,
                "model_validated": c.model_validated, "families": [f.as_dict() for f in self.families],
                "diameter_px": self.diameter_px, "axis_angle_deg": self.axis_angle_deg,
                "warnings": list(self.warnings), "processing_ms": self.processing_ms, "scale_id": self.scale_id}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def _locate_band(gray: np.ndarray):
    """(eksen açısı°, D px, merkez (x,y)) veya None."""
    from image_processing.live_diameter import Roi, ShapeKind, analyze_frame

    h, w = gray.shape
    # Sargı deseni (koyu boşluklar) silüeti parçalar; desen periyodundan büyük bulanıklıkla
    # yalnızca kablo bandı kalır. Simetrik bulanıklık %50 kenar geçişini kaydırmaz.
    sigma = max(3.0, min(h, w) / 40.0)
    smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
    res = analyze_frame(smooth, Roi(0, 0, w, h), detect_round=False)
    if res.kind is not ShapeKind.SIDE or res.diameter_px.value is None or len(res.edge_lines) < 2:
        return None
    (a0, a1), (b0, b1) = res.edge_lines[:2]
    cx = (a0[0] + a1[0] + b0[0] + b1[0]) / 4
    cy = (a0[1] + a1[1] + b0[1] + b1[1]) / 4
    return float(res.axis_angle_deg or 0.0), float(res.diameter_px.value), (cx, cy)


def unroll(gray: np.ndarray, axis_angle_deg: float, diameter_px: float, center: tuple[float, float],
           length_px: float | None = None) -> np.ndarray:
    """Silindir yüzeyini açar: satırlar s (yay, 1 px adım), sütunlar eksen boyunca x (1 px)."""
    h, w = gray.shape
    R = diameter_px / 2
    s_max = R * math.asin(EDGE_FRACTION)
    th = math.radians(axis_angle_deg)
    ux, uy = math.cos(th), math.sin(th)
    nx, ny = -uy, ux
    if length_px is None:
        # eksen boyunca, bandın iki kenarı da görüntü içinde kalan en uzun aralık
        ts = np.arange(-2.0 * max(h, w), 2.0 * max(h, w), 1.0)
        ok = np.ones_like(ts, bool)
        for sgn in (-1, 0, 1):
            x = center[0] + ts * ux + sgn * R * EDGE_FRACTION * nx
            y = center[1] + ts * uy + sgn * R * EDGE_FRACTION * ny
            ok &= (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
        if not ok.any():
            return np.zeros((0, 0), np.float32)
        t0, t1 = float(ts[ok].min()), float(ts[ok].max())
    else:
        t0, t1 = -length_px / 2, length_px / 2
    xs = np.arange(t0, t1, 1.0, dtype=np.float32)
    ss = np.arange(-s_max, s_max, 1.0, dtype=np.float32)
    off = R * np.sin(ss / R)
    mx = center[0] + xs[None, :] * ux + off[:, None] * nx
    my = center[1] + xs[None, :] * uy + off[:, None] * ny
    return cv2.remap(gray.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def _spectrum(patch: np.ndarray):
    p = patch.astype(np.float32)
    # yavaş aydınlatma değişimini çıkar (silindir gölgelemesi, gradyan)
    p = p - cv2.GaussianBlur(p, (0, 0), max(4.0, min(p.shape) / 10))
    hy, hx = np.hanning(p.shape[0]), np.hanning(p.shape[1])
    p = p * hy[:, None] * hx[None, :]
    H, W = p.shape[0] * PAD, p.shape[1] * PAD
    F = np.abs(np.fft.fftshift(np.fft.fft2(p, s=(H, W))))
    fy = np.fft.fftshift(np.fft.fftfreq(H))
    fx = np.fft.fftshift(np.fft.fftfreq(W))
    return F, fx, fy


def _peak_at(F, fx, fy, f):
    """(f_x, f_s) civarındaki en büyük genlik (± 1,5 bin)."""
    j = int(np.argmin(np.abs(fx - f[0])))
    i = int(np.argmin(np.abs(fy - f[1])))
    r = PAD + 1
    win = F[max(0, i - r): i + r + 1, max(0, j - r): j + r + 1]
    return float(win.max()) if win.size else 0.0


def _refine(F, i, j, fx, fy):
    def par(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d == 0 else 0.5 * (a - c) / d
    di = par(F[i - 1, j], F[i, j], F[i + 1, j]) if 0 < i < F.shape[0] - 1 else 0.0
    dj = par(F[i, j - 1], F[i, j], F[i, j + 1]) if 0 < j < F.shape[1] - 1 else 0.0
    return float(fx[j] + dj * (fx[1] - fx[0])), float(fy[i] + di * (fy[1] - fy[0]))


def _find_peaks(patch: np.ndarray, max_peaks: int = 6):
    F, fx, fy = _spectrum(patch)
    h, w = patch.shape
    FX, FY = np.meshgrid(fx, fy)
    # düşük frekans (pencere başına < MIN_CYCLES periyot) ve Nyquist yakını bastırılır
    rad = np.hypot(FX * w, FY * h)
    lowcut = np.hypot(FX, FY) < 0  # yer tutucu
    lowcut = (np.abs(FX) * w < MIN_CYCLES) & (np.abs(FY) * h < MIN_CYCLES)
    G = F.copy()
    G[lowcut] = 0
    G[np.hypot(FX, FY) > 0.45] = 0
    G[(FY < 0) | ((FY == 0) & (FX < 0))] = 0       # eşlenik simetri: yarı düzlem
    med = float(np.median(F[~lowcut])) + 1e-9
    peaks = []
    work = G.copy()
    for _ in range(max_peaks):
        i, j = np.unravel_index(int(np.argmax(work)), work.shape)
        if work[i, j] <= 0:
            break
        f = _refine(F, i, j, fx, fy)
        # v0.10: düz (sargısız) kılıfta silindir gölgelemesinin artığı, alçak geçiren sınırın hemen
        # üstünde, eksene paralel (f_x ≈ 0) sahte bir tepe verir; simülasyonda her düz kablo "eksenel
        # paralel, ≈9 tel" çıkıyordu. Bu bölgedeki tepe sargı sayılmaz.
        if abs(f[0]) * w < 1.0 and abs(f[1]) * h < 1.5 * MIN_CYCLES:
            r = int(PAD * 2.5)
            work[max(0, i - r): i + r + 1, max(0, j - r): j + r + 1] = 0
            continue
        peaks.append((f, float(F[i, j]) / med))
        r = int(PAD * 2.5)
        work[max(0, i - r): i + r + 1, max(0, j - r): j + r + 1] = 0
    del rad
    return peaks, (F, fx, fy, med)


def _angle(f):
    return math.degrees(math.atan2(abs(f[0]), abs(f[1])))


def _signed(f):
    """Tel doğrultusunun eksene göre işaretli açısı (−90..90]."""
    fx, fs = f
    a = math.degrees(math.atan2(fx, -fs)) if (fx, fs) != (0, 0) else 0.0
    while a > 90:
        a -= 180
    while a <= -90:
        a += 180
    return a


def _is_harmonic(f, base, tol=0.12):
    for k in (2, 3, 4):
        if math.hypot(f[0] - k * base[0], f[1] - k * base[1]) < tol * k * math.hypot(*base):
            return True
        if math.hypot(f[0] + k * base[0], f[1] + k * base[1]) < tol * k * math.hypot(*base):
            return True
    return False


def _fold_profile(patch: np.ndarray, f, bins: int = 32) -> np.ndarray:
    h, w = patch.shape
    yy, xx = np.mgrid[0:h, 0:w]
    phase = ((xx * f[0] + yy * f[1]) % 1.0 + 1.0) % 1.0
    p = patch - cv2.GaussianBlur(patch, (0, 0), max(4.0, 1.5 / max(math.hypot(*f), 1e-6)))
    idx = np.minimum((phase * bins).astype(int), bins - 1)
    s = np.bincount(idx.ravel(), weights=p.ravel(), minlength=bins)
    n = np.bincount(idx.ravel(), minlength=bins)
    return s / np.maximum(n, 1)


def _gap_fraction(profile: np.ndarray) -> float:
    lo, hi = float(profile.min()), float(profile.max())
    if hi - lo < 1e-6:
        return float("nan")
    th = lo + 0.5 * (hi - lo)
    return float(np.mean(profile < th))


def _mv(value, unit, u, method, scale_k=None, scale_id=None, notes=()):
    if value is None or not math.isfinite(value):
        return MeasuredValue.not_measured(MeasurementStatus.NOT_APPLICABLE, method, unit=unit)
    if unit == UNIT_MM:
        if scale_k is None:
            return MeasuredValue.not_measured(MeasurementStatus.NOT_CALIBRATED, method, unit=UNIT_MM,
                                              note="Ölçek yok: uzunluklar yalnızca piksel olarak verilir.")
        value, u = value * scale_k, (u * scale_k if u is not None else None)
        notes = tuple(notes) + ("TAHMİNİ: tek referanslı hızlı ölçek; doğrulanmış kalibrasyon değildir.",)
    return MeasuredValue(value=float(value), unit=unit, status=MeasurementStatus.LOW_CONFIDENCE, method=method,
                         std_uncertainty=u, expanded_uncertainty=(COVERAGE_K * u if u is not None else None),
                         coverage_factor=(COVERAGE_K if u is not None else None),
                         calibration_id=scale_id if unit == UNIT_MM else None, notes=tuple(notes))


def _sub_estimates(patch: np.ndarray, f_ref, n_sub: int = 4):
    """Alt pencerelerde aynı ailenin tepe konumu (açı ve periyot tekrarlanabilirliği için)."""
    h, w = patch.shape
    out = []
    step = w // n_sub
    if step < 24:
        return out
    for k in range(n_sub):
        sub = patch[:, k * step:(k + 1) * step]
        F, fx, fy = _spectrum(sub)
        FX, FY = np.meshgrid(fx, fy)
        near = np.hypot(FX - f_ref[0], FY - f_ref[1]) < 0.35 * math.hypot(*f_ref)
        near |= np.hypot(FX + f_ref[0], FY + f_ref[1]) < 0.35 * math.hypot(*f_ref)
        G = np.where(near, F, 0)
        i, j = np.unravel_index(int(np.argmax(G)), G.shape)
        if G[i, j] <= 0:
            continue
        f = _refine(F, i, j, fx, fy)
        if f[0] * f_ref[0] + f[1] * f_ref[1] < 0:
            f = (-f[0], -f[1])
        out.append(f)
    return out


# ---------------------------------------------------------------------------
# Ana işlev
# ---------------------------------------------------------------------------

def analyze_winding(image: np.ndarray, axis_angle_deg: float | None = None, diameter_px: float | None = None,
                    center: tuple[float, float] | None = None, mm_per_px: float | None = None,
                    scale_id: str | None = None, keep_unrolled: bool = False) -> WindingResult:
    """Yan görünüşte sargı deseni analizi. ``image`` BGR veya gri olabilir."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    warnings: list[str] = []
    method = "acilmis_yuzey_fft_kural"

    def fail(status, msg):
        return WindingResult(status, ClassificationResult(None, status, method, notes=(msg,)), (), diameter_px,
                             axis_angle_deg, center, None, tuple(warnings + [msg]),
                             (time.perf_counter() - t0) * 1000, scale_id)

    if axis_angle_deg is None or diameter_px is None or center is None:
        band = _locate_band(gray)
        if band is None:
            h, w = gray.shape
            axis_angle_deg, diameter_px, center = 0.0, float(h) / EDGE_FRACTION * 0.98, (w / 2, h / 2)
            warnings.append("Kablo kenarları bulunamadı; görüntünün tamamı yatay eksenli kablo yüzeyi kabul "
                            "edildi (yakın çekim). Açı ve adım bu varsayıma bağlıdır.")
        else:
            axis_angle_deg, diameter_px, center = band
    if diameter_px < 40:
        return fail(MeasurementStatus.QUALITY_FAILED, f"Kablo görüntüde çok ince ({diameter_px:.0f} px); "
                                                       "sargı analizi için en az 40 px gerekir")

    patch = unroll(gray, axis_angle_deg, diameter_px, center)
    if patch.size == 0 or patch.shape[1] < 48 or patch.shape[0] < 24:
        return fail(MeasurementStatus.QUALITY_FAILED, "Kablo yüzeyinden yeterli uzunlukta şerit alınamadı")
    contrast = float(np.percentile(patch, 95) - np.percentile(patch, 5))
    peaks, (F, fx, fy, med) = _find_peaks(patch)
    if contrast < 12 or not peaks or peaks[0][1] < MIN_PROMINENCE:
        msg = ("Belirgin periyodik sargı deseni bulunamadı (düz kılıf, odak dışı veya yetersiz ön ışık; "
               f"yüzey kontrastı {contrast:.0f})")
        cls = ClassificationResult(WindingClass.UNKNOWN, MeasurementStatus.LOW_CONFIDENCE, method,
                                   score=0.0, score_type=ScoreType.RULE_SCORE, notes=(msg,))
        return WindingResult(MeasurementStatus.LOW_CONFIDENCE, cls, (), float(diameter_px), float(axis_angle_deg),
                             (float(center[0]), float(center[1])), patch if keep_unrolled else None,
                             tuple(warnings + [msg]), (time.perf_counter() - t0) * 1000, scale_id)

    def consistent(f) -> bool:
        """Tel ailesi tüm yüzeyde aynı periyot ve açıyla görünmeli (yazı, kesit, kenar desenleri görünmez)."""
        subs = _sub_estimates(patch, f)
        if len(subs) < 3:
            return True
        fm = math.hypot(*f)
        spread_d = float(np.std([1 / math.hypot(*x) for x in subs], ddof=1)) * fm
        spread_a = float(np.std([_angle(x) for x in subs], ddof=1))
        # alt pencerede 3 periyottan az varsa açı çözünürlüğü kaba: yalnızca periyot tutarlılığına bak
        cycles = fm * min(patch.shape[0], patch.shape[1] // 4)
        return spread_d <= MAX_SUB_PERIOD_SPREAD and (cycles < 3 or spread_a <= MAX_SUB_ANGLE_SPREAD)

    f1, s1 = peaks[0]
    if not consistent(f1):
        msg = ("Düzenli tel deseni bulunamadı: baskın desen yüzeyin farklı bölgelerinde farklı periyot/açı "
               "veriyor (sargı değil; yazı, uç kesit veya düzensiz yüzey olabilir)")
        cls = ClassificationResult(WindingClass.UNKNOWN, MeasurementStatus.LOW_CONFIDENCE, method,
                                   score=0.0, score_type=ScoreType.RULE_SCORE, notes=(msg,))
        return WindingResult(MeasurementStatus.LOW_CONFIDENCE, cls, (), float(diameter_px), float(axis_angle_deg),
                             (float(center[0]), float(center[1])), patch if keep_unrolled else None,
                             tuple(warnings + [msg]), (time.perf_counter() - t0) * 1000, scale_id)
    fam = [(f1, s1)]
    asym = None
    for f, s in peaks[1:]:
        if s < SECOND_FAMILY_RATIO * s1 or s < MIN_PROMINENCE:
            continue
        if _is_harmonic(f, f1):
            continue
        da = abs(_signed(f) - _signed(f1))
        da = min(da, 180 - da)
        if da < 15:
            continue
        if abs(abs(_signed(f)) - abs(_signed(f1))) > SYMMETRY_TOL_DEG:
            # çapraz sarım ve örgüde iki yön ±α simetriktir; simetrik olmayan bileşen (kesişim çarpımı,
            # aydınlatma) tel ailesi sayılmaz, daha zayıf simetrik aile aranmaya devam edilir
            asym = asym or f
            continue
        if not consistent(f):
            continue
        fam.append((f, s))
        break
    if len(fam) == 1 and asym is not None:
        warnings.append(f"İkinci desen bileşeni ({_angle(asym):.0f}°) birinciye (±{_angle(f1):.0f}°) simetrik "
                        "değil; ayrı tel ailesi sayılmadı")

    braid_ratio = None
    if len(fam) == 2:
        (fa, sa), (fb, sb) = fam
        # Örgüde her tel kesişimlerde sırayla üstte/altta kalır (periyot ikilenmesi): spektrumda
        # yarım kafes noktalarında, (m·f1 + n·f2)/2 (m veya n tek), tepeler oluşur. Çapraz sarımda
        # hep aynı kat üsttedir; bütün enerji tam kafes noktalarında (m·f1 + n·f2) kalır.
        half = []
        for m in range(-3, 4):
            for n in range(-3, 4):
                if m % 2 == 0 and n % 2 == 0:
                    continue
                c = ((m * fa[0] + n * fb[0]) / 2, (m * fa[1] + n * fb[1]) / 2)
                fr = math.hypot(*c)
                if fr * min(patch.shape) < MIN_CYCLES or fr > 0.45:
                    continue
                half.append(_peak_at(F, fx, fy, c))
        half = half or [0.0]
        braid_ratio = max(half) / med / min(sa, sb)

    k = mm_per_px
    unit = UNIT_MM if k is not None else UNIT_PX
    families = []
    D = diameter_px
    for f, s in fam:
        subs = _sub_estimates(patch, f)
        ang = _angle(f)
        fm = math.hypot(*f)
        d_perp = 1.0 / fm
        # B türü taban: sıfır dolgulu FFT tepe çözünürlüğü (yarım bin, düzgün dağılım)
        df = 0.5 / (PAD * min(patch.shape))
        u_ang_res = math.degrees(df / fm) / math.sqrt(3)
        u_d_res = d_perp ** 2 * df / math.sqrt(3)
        if len(subs) >= 3:
            u_ang = math.hypot(float(np.std([_angle(x) for x in subs], ddof=1) / math.sqrt(len(subs))), u_ang_res)
            u_d = math.hypot(float(np.std([1 / math.hypot(*x) for x in subs], ddof=1) / math.sqrt(len(subs))),
                             u_d_res)
        else:
            u_ang, u_d = u_ang_res, u_d_res
        p_ax = 1.0 / abs(f[0]) if abs(f[0]) * patch.shape[1] >= 1.0 else None
        c_sp = 1.0 / abs(f[1]) if abs(f[1]) * patch.shape[0] >= 0.5 else None
        n_est = int(round(math.pi * D / c_sp)) if c_sp else None
        lay = math.pi * D / math.tan(math.radians(ang)) if 1.0 < ang < 89.0 else None
        u_lay = None
        if lay is not None and u_ang is not None:
            u_lay = math.pi * D * math.radians(u_ang) / math.sin(math.radians(ang)) ** 2
        prof = _fold_profile(patch.astype(np.float32), f)
        gfrac = _gap_fraction(prof)
        gap = d_perp * gfrac if math.isfinite(gfrac) else None
        wire = d_perp * (1 - gfrac) if math.isfinite(gfrac) else None
        lay_note = ("P = π·D/tan α; D olarak dış çap kullanıldı (tel merkezleri çapı değil), "
                    "göreli hata ≈ d_tel/D.",)
        families.append(WindingFamily(
            angle=_mv(ang, UNIT_DEG, u_ang, method,
                      notes=("Açılmış yüzeyde ölçülen tel açısı. Belirsizlik: alt pencereler arası tekrarlanabilirlik "
                             "+ FFT çözünürlüğü; kablo ekseninin kameraya göre eğikliği dahil değildir.",)),
            signed_angle_deg=_signed(f),
            perp_period=_mv(d_perp, unit, u_d, method, k, scale_id),
            axial_pitch=_mv(p_ax, unit, None, method, k, scale_id),
            lay_length=_mv(lay, unit, u_lay, method, k, scale_id, notes=lay_note),
            gap=_mv(gap, unit, None, method, k, scale_id,
                    notes=("Görünen koyu bant (yarı yükseklik eşiği). Yuvarlak tellerin koyu kenarları da sayıldığı "
                           "için gerçek boşluğu büyük gösterebilir (sentetikte ≈ %25).",)),
            wire_width=_mv(wire, unit, None, method, k, scale_id),
            n_wires_est=n_est, strength=float(s), freq=(float(f[0]), float(f[1]))))

    # --- sınıf
    a1 = families[0].angle.value
    if len(families) == 1:
        label = (WindingClass.PARALLEL_AXIAL if a1 < 10 else WindingClass.PARALLEL_RING if a1 > 80
                 else WindingClass.SPIRAL)
        score = min(1.0, s1 / 40.0)
        if len(peaks) > 1 and peaks[1][1] > 0.6 * s1 and not _is_harmonic(peaks[1][0], f1):
            score *= 0.6
            warnings.append("Desen karmaşık: ikinci güçlü bileşen tek aileyle açıklanamıyor")
    else:
        balance = min(s1, fam[1][1]) / max(s1, fam[1][1])
        label = WindingClass.BRAIDED if (braid_ratio is not None and braid_ratio >= BRAID_INTERMOD_RATIO
                                         and balance >= BRAID_BALANCE) else WindingClass.CROSS_WOUND
        margin = abs((braid_ratio or 0) - BRAID_INTERMOD_RATIO) / BRAID_INTERMOD_RATIO
        score = float(min(1.0, 0.4 + 0.6 * min(1.0, margin)) * min(1.0, min(s1, fam[1][1]) / 20.0))
    notes = ["Kural tabanlı sınıf; gerçek numunelerle doğrulanmadı. Skor olasılık değildir."]
    if braid_ratio is not None:
        notes.append(f"Örgü göstergesi (yarım kafes tepe oranı) {braid_ratio:.2f} (eşik {BRAID_INTERMOD_RATIO}); "
                     f"iki yön denge oranı {balance:.2f} (örgü için ≥ {BRAID_BALANCE}; çapraz sarımda üst kat baskın)")
    cls = ClassificationResult(label, MeasurementStatus.LOW_CONFIDENCE, "fft_kural_v1", score=float(score),
                               score_type=ScoreType.RULE_SCORE, model_validated=False, notes=tuple(notes))
    if k is None:
        warnings.append("Ölçek yok: periyot, adım ve aralık piksel olarak verildi.")
    return WindingResult(MeasurementStatus.LOW_CONFIDENCE, cls, tuple(families), float(D), float(axis_angle_deg),
                         (float(center[0]), float(center[1])), patch if keep_unrolled else None, tuple(warnings),
                         (time.perf_counter() - t0) * 1000, scale_id)


def draw_winding_overlay(image: np.ndarray, res: WindingResult) -> np.ndarray:
    """Görüntüye eksen, bant ve tel ailesi yönlerini çizer (BGR kopya döner)."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if res.center_px is None or res.diameter_px is None:
        return out
    t = max(1, out.shape[1] // 500)
    cx, cy = res.center_px
    th = math.radians(res.axis_angle_deg or 0.0)
    ux, uy, nx, ny = math.cos(th), math.sin(th), -math.sin(th), math.cos(th)
    L = max(out.shape)
    R = res.diameter_px / 2 * EDGE_FRACTION
    for sgn in (-1, 1):
        p0 = (int(cx - L * ux + sgn * R * nx), int(cy - L * uy + sgn * R * ny))
        p1 = (int(cx + L * ux + sgn * R * nx), int(cy + L * uy + sgn * R * ny))
        cv2.line(out, p0, p1, (0, 200, 255), t, cv2.LINE_AA)
    colors = [(60, 220, 60), (255, 120, 40)]
    for f, col in zip(res.families, colors):
        a = math.radians(f.signed_angle_deg)
        # tel doğrultusu (açılmış yüzeyde) ≈ merkez çizgisinde görüntüde aynı açı
        dx, dy = math.cos(a) * ux + math.sin(a) * nx, math.cos(a) * uy + math.sin(a) * ny
        ln = res.diameter_px * 0.5
        cv2.line(out, (int(cx - ln * dx), int(cy - ln * dy)), (int(cx + ln * dx), int(cy + ln * dy)), col, 2 * t,
                 cv2.LINE_AA)
    label = f"{res.label_tr}" + (f"  a={res.families[0].angle.value:.1f} deg" if res.families else "")
    tr = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")      # OpenCV yazı tipi Türkçe karakter çizemez
    cv2.putText(out, label.translate(tr).encode("ascii", "replace").decode(), (10, 30 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * t,
                (0, 255, 255), 2 * t, cv2.LINE_AA)
    return out
