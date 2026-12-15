"""Kalite kararı: PASS / WARNING / FAIL / UNVERIFIED (GEÇ / UYARI / KAL / DOĞRULANMADI) — CVA 1.0 Faz 5.

Bu modül ölçmez ve sınır uydurmaz; mevcut karşılaştırmaları (``catalog.compare.Comparison``, üretim modu
``measurement.production.Verdict``) tek bir kalite durumuna eşler ve iki kapı uygular:

1. **Kalibrasyon kapısı** (yalnız mm büyüklükleri):
   * mm yok / kalibrasyon geçersiz → karar verilemez: ``UNVERIFIED``.
   * kalibrasyon doğrulanmamış (hızlı tek nokta ölçek veya geçerlilik "UYARI") → ``PASS`` asla verilmez
     (``UNVERIFIED``); sınır dışı görünen ölçüm ``FAIL`` yerine ``WARNING`` olur (kesinleşmemiş red).
2. **Veri kapısı**: kaynakta sınır yoksa (``SINIR_YOK``) o büyüklük ``UNVERIFIED``'dır; eşleştirme toleransı
   veya nominal değer sınır sayılmaz.

Eşleme (ISO 14253-1 karar kuralı, ``catalog.compare`` ile aynı):

=========================== =========== ==========================================
Karşılaştırma               Durum       Açıklama
=========================== =========== ==========================================
UYGUN                       PASS        değer ± U tamamen sınırlar içinde
UYGUN_DEGIL                 FAIL        değer ± U tamamen dışarıda
BELIRSIZ                    WARNING     sınır belirsizlik aralığında
UYGUN_BELIRSIZLIKSIZ        WARNING     içeride ama U yok → uygunluk ispatlanamaz
UYGUN_DEGIL_BELIRSIZLIKSIZ  FAIL        dışarıda (U yok; not düşülür)
SINIR_YOK / OLCUM_YOK       UNVERIFIED
=========================== =========== ==========================================

Genel karar: herhangi biri FAIL → FAIL; değilse zorunlu bir büyüklük UNVERIFIED → UNVERIFIED; değilse biri
WARNING → WARNING; değilse PASS. Zorunlu olmayan (bilgi amaçlı) büyüklüklerin UNVERIFIED olması PASS'i
engellemez ama özet bunları ayrıca sayar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class QcStatus(str, Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    UNVERIFIED = "UNVERIFIED"

    @property
    def label_tr(self) -> str:
        return {"PASS": "GEÇ", "WARNING": "UYARI", "FAIL": "KAL", "UNVERIFIED": "DOĞRULANMADI"}[self.value]

    @property
    def color(self) -> str:
        return {"PASS": "#1f9d3a", "WARNING": "#d08a00", "FAIL": "#d02b2b", "UNVERIFIED": "#6b6b6b"}[self.value]


SEVERITY = {QcStatus.PASS: 0, QcStatus.WARNING: 1, QcStatus.UNVERIFIED: 2, QcStatus.FAIL: 3}


@dataclass(frozen=True)
class CalibrationGate:
    """Kararın dayandığı kalibrasyonun durumu."""
    calibration_id: str | None
    mm_allowed: bool                 # mm değer üretilebilir mi (geçerlilik YOK/GECERSIZ değil)
    validated: bool                  # tam, doğrulanmış kalibrasyon (hızlı ölçek değil, geçerlilik GECERLI)
    reasons: tuple[str, ...] = ()

    @classmethod
    def none(cls) -> "CalibrationGate":
        return cls(None, False, False, ("Ölçek / kalibrasyon yok",))

    @classmethod
    def from_scale(cls, scale, validity=None) -> "CalibrationGate":
        """``scale``: ``ScaleCalibration`` | None; ``validity``: ``calibration.validity.CalibrationValidity``."""
        if scale is None:
            return cls.none()
        if validity is None:
            from calibration.validity import assess

            validity = assess(scale=scale)
        reasons = tuple(validity.reasons)
        if not validity.mm_allowed:
            return cls(scale.calibration_id, False, False, reasons or (validity.label_tr,))
        validated = bool(scale.is_validated) and validity.level == "GECERLI"
        if not validated and not reasons:
            reasons = ("Doğrulanmış kalibrasyon değil",)
        return cls(scale.calibration_id, True, validated, reasons)

    def as_dict(self) -> dict[str, Any]:
        return {"calibration_id": self.calibration_id, "mm_allowed": self.mm_allowed, "validated": self.validated,
                "reasons": list(self.reasons)}


@dataclass(frozen=True)
class QcCheck:
    key: str                         # outer_diameter, ovality, core_count, insulation_min_1, sheath_min …
    label_tr: str
    status: QcStatus
    value: float | None
    unit: str
    expanded_uncertainty: float | None
    lower: float | None
    upper: float | None
    source: str
    reasons: tuple[str, ...] = ()
    required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "label_tr": self.label_tr, "status": self.status.value,
                "status_tr": self.status.label_tr, "value": self.value, "unit": self.unit,
                "expanded_uncertainty": self.expanded_uncertainty, "lower": self.lower, "upper": self.upper,
                "source": self.source, "reasons": list(self.reasons), "required": self.required}


def _map(verdict_value: str) -> tuple[QcStatus, list[str]]:
    m = {"UYGUN": (QcStatus.PASS, []),
         "UYGUN_DEGIL": (QcStatus.FAIL, []),
         "BELIRSIZ": (QcStatus.WARNING, ["Sınır ölçüm belirsizliği aralığında: uygunluk ispatlanamaz"]),
         "UYGUN_BELIRSIZLIKSIZ": (QcStatus.WARNING, ["Değer sınırlar içinde ama belirsizlik hesaplanmadı: "
                                                      "uygunluk ispatlanamaz"]),
         "UYGUN_DEGIL_BELIRSIZLIKSIZ": (QcStatus.FAIL, ["Değer sınır dışında (belirsizlik hesaplanmadı)"]),
         "SINIR_YOK": (QcStatus.UNVERIFIED, ["Kaynakta bu büyüklük için sınır yok"]),
         "OLCUM_YOK": (QcStatus.UNVERIFIED, ["Karşılaştırılabilir ölçüm yok"])}
    st, r = m[verdict_value]
    return st, list(r)


def apply_gate(status: QcStatus, reasons: list[str], gate: CalibrationGate | None, needs_mm: bool
               ) -> tuple[QcStatus, list[str]]:
    """Kalibrasyon kapısı (yalnız mm büyüklüklerinde)."""
    if not needs_mm or status is QcStatus.UNVERIFIED:
        return status, reasons
    gate = gate or CalibrationGate.none()
    if not gate.mm_allowed:
        return QcStatus.UNVERIFIED, reasons + ["Kalibrasyon yok veya geçersiz: karar verilemez"] + list(gate.reasons)
    if not gate.validated:
        why = "; ".join(gate.reasons) or "doğrulanmış kalibrasyon yok"
        if status is QcStatus.PASS:
            return QcStatus.UNVERIFIED, reasons + [f"GEÇ verilemez: {why}"]
        if status is QcStatus.FAIL:
            return QcStatus.WARNING, reasons + [f"Sınır dışı görünüyor; KAL kesinleşmedi: {why}"]
    return status, reasons


def from_comparison(c, label_tr: str, gate: CalibrationGate | None = None, required: bool | None = None,
                    low_confidence: bool = False) -> QcCheck:
    """``c``: ``catalog.compare.Comparison``. ``required`` None → yalnız dış çap zorunlu sayılır."""
    status, reasons = _map(c.verdict.value)
    reasons += [n for n in c.notes if n not in reasons]
    status, reasons = apply_gate(status, reasons, gate, needs_mm=c.unit == "mm")
    if low_confidence and status is QcStatus.PASS:
        status = QcStatus.WARNING
        reasons.append("Ölçüm düşük güvenli: GEÇ yerine UYARI")
    if required is None:
        required = c.quantity == "outer_diameter"
    return QcCheck(c.quantity, label_tr, status, c.value, c.unit, c.expanded_uncertainty, c.lower, c.upper,
                   c.limit_source, tuple(dict.fromkeys(reasons)), required)


def from_production(verdict, gate: CalibrationGate | None) -> tuple[QcStatus, list[str]]:
    """``measurement.production.Verdict`` → kalite durumu (+ nedenler)."""
    v = verdict.value
    if v == "NO_SPEC":
        return QcStatus.UNVERIFIED, ["Sınır girilmedi / beklenen kablonun kaynaklı sınırı yok"]
    if v == "NO_MM":
        return QcStatus.UNVERIFIED, ["mm ölçüm yok (ölçek yok veya kalibrasyon geçersiz)"]
    st = {"PASS": QcStatus.PASS, "FAIL": QcStatus.FAIL, "UNCERTAIN": QcStatus.WARNING}[v]
    reasons = ["Sınır ölçüm belirsizliği aralığında"] if st is QcStatus.WARNING else []
    return apply_gate(st, reasons, gate, needs_mm=True)


@dataclass(frozen=True)
class QcReport:
    checks: tuple[QcCheck, ...]
    overall: QcStatus
    gate: CalibrationGate | None = None
    reasons: tuple[str, ...] = ()
    product_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def unverified_optional(self) -> tuple[QcCheck, ...]:
        return tuple(c for c in self.checks if not c.required and c.status is QcStatus.UNVERIFIED)

    def summary_tr(self) -> str:
        head = f"Kalite kararı: {self.overall.label_tr}"
        decided = [c for c in self.checks if c.status is not QcStatus.UNVERIFIED]
        if self.checks:
            head += f" ({len(decided)}/{len(self.checks)} büyüklük karara girdi)"
        lines = [head] + [f"  • {r}" for r in self.reasons]
        for c in self.checks:
            val = "—" if c.value is None else f"{c.value:.3f} {c.unit}" + (
                f" ± {c.expanded_uncertainty:.3f}" if c.expanded_uncertainty is not None else "")
            lim = ("—" if c.lower is None and c.upper is None else
                   f"{'—' if c.lower is None else f'{c.lower:.3f}'} … {'—' if c.upper is None else f'{c.upper:.3f}'}")
            lines.append(f"  {c.label_tr}: {c.status.label_tr} — ölçülen {val}, sınır {lim}"
                         + ("" if c.required else " (bilgi)"))
            lines += [f"      {r}" for r in c.reasons]
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {"overall": self.overall.value, "overall_tr": self.overall.label_tr,
                "checks": [c.as_dict() for c in self.checks], "reasons": list(self.reasons),
                "gate": None if self.gate is None else self.gate.as_dict(), "product_id": self.product_id,
                **({"extra": self.extra} if self.extra else {})}


def evaluate(checks, gate: CalibrationGate | None = None, product_id: str | None = None) -> QcReport:
    checks = tuple(checks)
    reasons: list[str] = []
    if not checks:
        return QcReport((), QcStatus.UNVERIFIED, gate, ("Karşılaştırılacak büyüklük yok (ürün seçilmedi?)",),
                        product_id)
    if any(c.status is QcStatus.FAIL for c in checks):
        overall = QcStatus.FAIL
        reasons.append("KAL: " + ", ".join(c.label_tr for c in checks if c.status is QcStatus.FAIL))
    elif any(c.required and c.status is QcStatus.UNVERIFIED for c in checks):
        overall = QcStatus.UNVERIFIED
        reasons.append("Doğrulanamayan zorunlu büyüklük: " + ", ".join(
            c.label_tr for c in checks if c.required and c.status is QcStatus.UNVERIFIED))
    elif not any(c.status in (QcStatus.PASS, QcStatus.WARNING) for c in checks):
        overall = QcStatus.UNVERIFIED
        reasons.append("Hiçbir büyüklük karara girmedi")
    elif any(c.status is QcStatus.WARNING for c in checks):
        overall = QcStatus.WARNING
        reasons.append("UYARI: " + ", ".join(c.label_tr for c in checks if c.status is QcStatus.WARNING))
    else:
        overall = QcStatus.PASS
    opt = [c.label_tr for c in checks if not c.required and c.status is QcStatus.UNVERIFIED]
    if opt and overall is not QcStatus.FAIL:
        reasons.append("Kontrol edilemeyen (bilgi): " + ", ".join(opt))
    return QcReport(checks, overall, gate, tuple(reasons), product_id)


@dataclass
class QcCounters:
    """Üretim modu sayaçları (kalite durumuna göre)."""
    total: int = 0
    by_status: dict[str, int] = field(default_factory=dict)

    def add(self, st: QcStatus) -> None:
        self.total += 1
        self.by_status[st.value] = self.by_status.get(st.value, 0) + 1

    def text_tr(self) -> str:
        g = self.by_status
        rate = f" · verim %{100 * g.get('PASS', 0) / self.total:.1f}" if self.total else ""
        return (f"Toplam {self.total} · GEÇ {g.get('PASS', 0)} · UYARI {g.get('WARNING', 0)} · KAL {g.get('FAIL', 0)}"
                f" · DOĞRULANMADI {g.get('UNVERIFIED', 0)}{rate}")
