"""Ölçümden hat hesabına aktarım (v0.30, "tersine yeterlilik kontrolü").

Kamerayla ölçülen ve katalogdan tahmin edilen kablonun ailesi, damar sayısı, iletkeni ve (katalogdaki) kesiti
hat hesabına taşınır. IEC 60228 iletken kesitini DİRENÇLE tanımlar; dış çap kesiti kanıtlamaz. Bu yüzden
aktarımda kesit "katalog tahmini" olarak işaretlenir ve isteğe bağlı ölçülen 20 °C DC direnç girilirse kesit
IEC 60228 en yüksek direnç tablosundan denetlenir. Qt içe aktarmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

IEC60228_WARNING = ("Dış çap iletken kesitini kanıtlamaz (IEC 60228 kesiti 20 °C DC dirençle tanımlar). "
                    "Kesit katalog tahminidir; kesin sonuç için iletkenin 20 °C DC direncini ölçüp girin.")


@dataclass(frozen=True)
class MeasuredCable:
    family: str | None
    cores: int | None
    material: str | None          # "CU" | "AL" | None
    section_mm2: float | None     # katalog tahmini
    outer_d_mm: float | None
    title: str = ""
    estimate_status: str = ""     # AYIRT_EDICI / BELIRSIZ ...
    n_types: int = 0

    def warnings(self) -> list[str]:
        w = [IEC60228_WARNING]
        if self.estimate_status and self.estimate_status != "AYIRT_EDICI":
            w.append(f"Tahmin ayırt edici değil ({self.n_types} olası tip): aile ve kesiti kablo üzerindeki "
                     "baskıdan doğrulayın.")
        return w


MATERIAL_FROM_TR = {"Bakır": "CU", "Alüminyum": "AL"}


def match_cable_type(types: dict, family: str | None) -> str | None:
    """Hat hesabındaki kablo tipi kimliği (aile kodu tipin kodlarından biriyse)."""
    if not family:
        return None
    f = family.strip().upper()
    for tid, ct in types.items():
        if f in (c.upper() for c in ct.codes) or f == ct.family.upper():
            return tid
    return None


@dataclass(frozen=True)
class R20Check:
    measured_ohm_km: float
    nominal_section_mm2: float | None   # direncin sağladığı en büyük nominal kesit
    rmax_ohm_km: float | None
    claimed_ok: bool | None             # katalog kesiti bu dirençle sağlanıyor mu
    note: str


def section_from_r20(tables, material: str, r_meas_ohm_km: float, claimed_mm2: float | None = None,
                     conductor_class: int = 2) -> R20Check:
    """Ölçülen R20 ≤ Rmax(S) koşulunu sağlayan en büyük nominal kesit (IEC 60228)."""
    if r_meas_ohm_km <= 0:
        raise ValueError("Direnç pozitif olmalı")
    sections = sorted({s for m in ("B1", "C", "E") for s in tables.sections(material, m)} |
                      {1.5, 2.5, 4, 6, 10, 16, 25, 35, 50, 70, 95, 120, 150, 185, 240, 300})
    best, best_r = None, None
    for s in sections:
        lk = tables.resistance20(material, s, conductor_class)
        if lk.value is not None and lk.value >= r_meas_ohm_km:
            best, best_r = s, lk.value
    claimed_ok = None
    if claimed_mm2 is not None:
        lk = tables.resistance20(material, claimed_mm2, conductor_class)
        claimed_ok = None if lk.value is None else r_meas_ohm_km <= lk.value + 1e-12
    if best is None:
        note = "Ölçülen direnç tablodaki en küçük kesitin sınırından da büyük: iletken IEC 60228'e uymuyor olabilir."
    else:
        note = (f"R20 = {r_meas_ohm_km:g} Ω/km ≤ Rmax({best:g} mm²) = {best_r:g} Ω/km → en fazla {best:g} mm² "
                f"nominal kesit (IEC 60228 sınıf {conductor_class}).")
        if claimed_ok is False:
            note += f" Katalog tahmini {claimed_mm2:g} mm² bu dirençle SAĞLANMIYOR."
        elif claimed_ok:
            note += f" Katalog tahmini {claimed_mm2:g} mm² ile tutarlı."
    return R20Check(r_meas_ohm_km, best, best_r, claimed_ok, note)
