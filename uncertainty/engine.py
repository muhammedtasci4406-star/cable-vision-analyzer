"""Belirsizlik motoru: bir çap ölçümünün (px) mm sonucu ve GUM bütçesi.

Bileşenler (mm, standart belirsizlik k=1; ``calibration.budget.UncertaintyBudget``):

=================  =====  ==============================================================================
kenar              A      bu ölçümün kenar konum belirsizliği (ESF/çember uydurma kovaryansı) × ölçek
olcek              A      pim regresyonu parametre kovaryansı (sertifika belirsizliği tabanıyla) — veya
                          düzlem kalibrasyonunda homografi artığı (iki nokta)
mercek             B      iç kalibrasyonun yeniden izdüşüm RMS'i × ölçek (düzeltilmiş görüntüde kalan bozulma)
perspektif         B      yalnız yan görünüş ve kamera mesafesi biliniyorsa: silindir teğet büyümesi sınırı/√3
konum              A      V-blok/konum tekrarlanabilirliği (ayrı tekrar deneyinden); yoksa HESAPLANMADI
vblok              B      v0.30: V-blok eksen kayması düzeltmesi açıksa kamera uzaklığı Z0 belirsizliğinin etkisi
=================  =====  ==============================================================================

Hesaplanmayan bileşen bütçeye 0 olarak GİRMEZ; ``missing`` listesinde ve ölçüm notunda görünür. Sonuç
U = k·u_c (k = 2, ≈ %95). Bu, kalibrasyonun ve ölçümün YAZILIM tarafındaki belirsizliğidir; gerçek
doğruluk referans numunelerle doğrulanmalıdır (Faz 7).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from calibration.budget import COVERAGE_K, UncertaintyBudget, perspective_bound_mm, rectangular
from calibration.scale import PinRegression


@dataclass(frozen=True)
class DiameterUncertainty:
    value_mm: float
    budget: UncertaintyBudget
    notes: tuple[str, ...]

    @property
    def u_mm(self) -> float:
        return self.budget.u_c

    @property
    def U_mm(self) -> float:
        return self.budget.U

    def as_dict(self) -> dict:
        return {"value_mm": self.value_mm, **self.budget.as_dict(), "notes": list(self.notes)}


def diameter_uncertainty(d_px: float, u_px: float | None, scale, view: str,
                         at: tuple[float, float] | None = None,
                         direction: tuple[float, float] | None = None) -> DiameterUncertainty:
    """``scale``: ``calibration.scale_model.ScaleCalibration``. ``view``: "SIDE" | "ROUND"."""
    extras = dict(scale.extras or {})
    b = UncertaintyBudget(k=COVERAGE_K)
    notes: list[str] = []
    if scale.regression is not None:
        reg = PinRegression.from_dict(scale.regression)
        value, u_params, extra = reg.predict(d_px, None)
        notes += extra
        k_mm = reg.a
        b.set("olcek", u_params)
    elif scale.plane is not None:
        value, u_plane, extra = scale.convert_at(d_px, None, at, direction)
        notes += extra
        k_mm, _ = scale.local_scale(at, direction)
        b.set("olcek", u_plane)
    else:
        value = d_px * scale.mm_per_px + scale.offset_mm
        k_mm = scale.mm_per_px
        b.set("olcek", None)
        notes.append("Ölçek belirsizliği bilinmiyor (hızlı tek nokta ölçek)")
    b.set("kenar", None if u_px is None else abs(u_px) * k_mm)
    rms_px = extras.get("intrinsics_rms_px")
    if rms_px is not None:
        b.set("mercek", float(rms_px) * k_mm)
    elif scale.is_validated:
        b.set("mercek", None)
    distance = extras.get("distance_mm")
    if view == "SIDE":
        if distance:
            try:
                b.set("perspektif", rectangular(perspective_bound_mm(value, float(distance))))
            except ValueError:
                b.set("perspektif", None)
        else:
            b.set("perspektif", None)
    pos = extras.get("position_u_mm")
    b.set("konum", None if pos is None else float(pos))
    vb = extras.get("vblock")
    if vb and view == "SIDE":
        from calibration.vblock import VBlockGeometry, correct_diameter

        ref = tuple(scale.regression.get("ref_mm", ())) if scale.regression else ()
        corr = correct_diameter(value, VBlockGeometry.from_dict(vb), ref)
        notes.append(corr.note)
        if corr.applied:
            value = corr.value_mm
            b.set("vblok", corr.u_mm)
    if b.missing:
        names = {"olcek": "ölçek", "kenar": "kenar", "mercek": "mercek bozulması", "perspektif": "perspektif",
                 "konum": "konum tekrarlanabilirliği", "vblok": "V-blok kamera uzaklığı"}
        notes.append("Belirsizlik bütçesi eksik (hesaplanmadı): " + ", ".join(names.get(m, m) for m in b.missing))
    dom = b.dominant()
    if dom is not None:
        notes.append(f"Baskın belirsizlik bileşeni: {dom}")
    if not math.isfinite(value):
        raise ValueError("Ölçek dönüşümü sonlu değer vermedi")
    return DiameterUncertainty(value, b, tuple(notes))


@dataclass(frozen=True)
class LengthUncertainty(DiameterUncertainty):
    """Fark büyüklüğü (kalınlık, merkez kayması, iki nokta) için mm sonucu; ``k_mm`` kullanılan yerel ölçek."""

    k_mm: float = 0.0


def length_uncertainty(L_px: float, u_px: float | None, scale, at: tuple[float, float] | None = None,
                       direction: tuple[float, float] | None = None) -> LengthUncertainty:
    """Bir FARK uzunluğunu (ör. yalıtım kalınlığı = dış kenar − iç kenar) mm'ye çevirir.

    Çaptan farkı: pim regresyonunun sabit terimi b eklenmez (b, aynı yönlü iki dış kenarın yanlılığıdır; iç ve
    dış kenar farkında aynı şekilde oluşmaz). Ölçek bileşeni yalnız eğimin belirsizliğidir: L·u_a. Düzlem
    kalibrasyonunda yerel ölçek ve homografi artığı (iki nokta) kullanılır. Kenar yanlılığının bu farka etkisi
    bilinmez ve notta yazılır. Konum tekrarlanabilirliği bir katman kalınlığına uygulanmaz.
    """
    extras = dict(scale.extras or {})
    b = UncertaintyBudget(k=COVERAGE_K)
    notes: list[str] = []
    if scale.regression is not None:
        reg = PinRegression.from_dict(scale.regression)
        k_mm = reg.a
        b.set("olcek", abs(L_px) * math.sqrt(max(reg.cov[0][0], 0.0)))
    elif scale.plane is not None:
        k_mm, extra = scale.local_scale(at, direction)
        notes += extra
        b.set("olcek", math.sqrt(2.0) * scale.plane_calibration().rms_mm)
    else:
        k_mm = scale.mm_per_px
        b.set("olcek", None)
        notes.append("Ölçek belirsizliği bilinmiyor (hızlı tek nokta ölçek)")
    value = L_px * k_mm
    b.set("kenar", None if u_px is None else abs(u_px) * k_mm)
    rms_px = extras.get("intrinsics_rms_px")
    if rms_px is not None:
        b.set("mercek", float(rms_px) * k_mm)
    elif scale.is_validated:
        b.set("mercek", None)
    notes.append("Fark ölçümü: iç ve dış kenarın bulucu yanlılığı farklı olabilir (gerçek numuneyle doğrulanmadı)")
    if b.missing:
        names = {"olcek": "ölçek", "kenar": "kenar", "mercek": "mercek bozulması"}
        notes.append("Belirsizlik bütçesi eksik (hesaplanmadı): " + ", ".join(names.get(m, m) for m in b.missing))
    if not math.isfinite(value):
        raise ValueError("Ölçek dönüşümü sonlu değer vermedi")
    return LengthUncertainty(value, b, tuple(notes), k_mm)
