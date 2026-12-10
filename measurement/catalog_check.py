"""Ölçülen dış çapın kablo kataloğuyla iki yönlü karşılaştırılması.

1. **Ölçüm → katalog:** ölçüm aralığıyla (değer ± U ± ek tolerans) dış çap
   aralığı kesişen tüm katalog girişleri aday olarak listelenir.
2. **Katalog → ölçüm:** kullanıcı beklenen kablo tipini seçerse, ölçüm
   aralığının o tipin [min, maks] dış çap aralığına göre durumu verilir.

Dış çap eşleşmesi kablo tipini kanıtlamaz; yalnızca tutarlılığı gösterir.
mm değeri yoksa (kalibrasyonsuz) karşılaştırma yapılmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from catalog.cable_catalog import Catalog, CatalogEntry
from core.status import MeasurementStatus
from core.types import UNIT_MM, MeasuredValue


class CatalogMatchStatus(str, Enum):
    UNIQUE_MATCH = "UNIQUE_MATCH"
    MULTIPLE_MATCH = "MULTIPLE_MATCH"
    NO_MATCH = "NO_MATCH"
    NOT_CALIBRATED = "NOT_CALIBRATED"
    NOT_MEASURED = "NOT_MEASURED"

    @property
    def message_tr(self) -> str:
        return {
            "UNIQUE_MATCH": "Katalogda tek uygun tip var",
            "MULTIPLE_MATCH": "Katalogda birden fazla uygun tip var",
            "NO_MATCH": "Katalogda bu çapa uyan tip yok",
            "NOT_CALIBRATED": "mm ölçek yok; katalogla karşılaştırılamaz",
            "NOT_MEASURED": "Geçerli çap ölçümü yok",
        }[self.value]


class ExpectedCheckStatus(str, Enum):
    CONSISTENT = "CONSISTENT"        # ölçüm aralığı tamamen tipin aralığında
    BORDERLINE = "BORDERLINE"        # kısmen içinde (sınırda)
    INCONSISTENT = "INCONSISTENT"    # tamamen dışında
    NOT_SELECTED = "NOT_SELECTED"
    NOT_CALIBRATED = "NOT_CALIBRATED"
    NOT_MEASURED = "NOT_MEASURED"

    @property
    def message_tr(self) -> str:
        return {
            "CONSISTENT": "UYGUN — ölçüm seçilen tipin dış çap aralığında",
            "BORDERLINE": "SINIRDA — ölçüm aralığı tipin sınırını kesiyor",
            "INCONSISTENT": "UYGUN DEĞİL — ölçüm seçilen tipin dış çap aralığı dışında",
            "NOT_SELECTED": "Beklenen kablo tipi seçilmedi",
            "NOT_CALIBRATED": "mm ölçek yok; doğrulama yapılamaz",
            "NOT_MEASURED": "Geçerli çap ölçümü yok",
        }[self.value]


@dataclass(frozen=True)
class Candidate:
    entry: CatalogEntry
    deviation_from_nominal_mm: float
    fully_inside: bool
    score: float = 0.0          # çap tutarlılık skoru 0–1 (olasılık DEĞİL; bkz. diameter_consistency_score)


def diameter_consistency_score(measured_mm: float, u_mm: float, entry: CatalogEntry) -> float:
    """Ölçülen dış çapın bir katalog kaydıyla **yalnızca çap bakımından** tutarlılığı (0–1).

    skor = exp(-½·(Δ/σ)²); Δ = ölçüm − nominal, σ² = (U/2)² + (yarı aralık/2)².
    Ölçüm nominale eşitse 1; aralık sınırında (U=0 iken) ≈ 0,14. %80 skor,
    sapmanın yaklaşık 0,67σ olduğu anlamına gelir. Bu bir sınıflandırma olasılığı
    değildir: aynı çaptaki başka kablolar da yüksek skor alır. Eşiğin (ör. %80)
    gerçek başarısı ``validation`` modülüyle test verisinde ölçülmelidir.
    """
    import math

    half = max((entry.outer_diameter_max_mm - entry.outer_diameter_min_mm) / 2, 1e-6)
    sigma = math.sqrt((max(u_mm, 0.0) / 2) ** 2 + (half / 2) ** 2)
    d = measured_mm - entry.outer_diameter_nominal_mm
    return float(math.exp(-0.5 * (d / sigma) ** 2))


@dataclass(frozen=True)
class CatalogCheckResult:
    match_status: CatalogMatchStatus
    candidates: tuple[Candidate, ...]
    expected: CatalogEntry | None
    expected_status: ExpectedCheckStatus
    expected_in_candidates: bool | None
    interval_mm: tuple[float, float] | None
    estimated: bool                    # ölçüm doğrulanmamış (ör. hızlı ölçek)
    notes: tuple[str, ...] = field(default_factory=tuple)
    core_count: int | None = None      # v0.16.1: süzmede kullanılan damar sayısı (uç kesitten), yoksa None
    excluded_by_cores: int = 0         # çapı uyup damar sayısı uymadığı için elenen kayıt sayısı

    @property
    def best(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None

    @property
    def summary_tr(self) -> str:
        prefix = "TAHMİNİ: " if self.estimated else ""
        parts = [self.match_status.message_tr]
        if self.expected is not None:
            parts.append(f"{self.expected.designation}: {self.expected_status.message_tr}")
        return prefix + " | ".join(parts)

    def as_dict(self) -> dict:
        return {
            "match_status": self.match_status.value,
            "candidates": [{"id": c.entry.id, "designation": c.entry.designation, "family": c.entry.family,
                            "score": round(c.score, 4),
                            "range_mm": [c.entry.outer_diameter_min_mm, c.entry.outer_diameter_max_mm],
                            "deviation_from_nominal_mm": round(c.deviation_from_nominal_mm, 3),
                            "fully_inside": c.fully_inside} for c in self.candidates],
            "expected_id": self.expected.id if self.expected else None,
            "expected_status": self.expected_status.value,
            "expected_in_candidates": self.expected_in_candidates,
            "interval_mm": list(self.interval_mm) if self.interval_mm else None,
            "estimated": self.estimated,
            "notes": list(self.notes),
            "core_count": self.core_count,
            "excluded_by_cores": self.excluded_by_cores,
        }


def check_against_catalog(
    measured: MeasuredValue,
    catalog: Catalog,
    expected_id: str | None = None,
    extra_tolerance_mm: float = 0.0,
    max_candidates: int = 12,
    core_count: int | None = None,
) -> CatalogCheckResult:
    """Ölçülen dış çapa uyan katalog kayıtları.

    ``core_count`` (v0.16.1): uç kesit analizinden bilinen damar sayısı. Verilirse damar sayısı katalogda
    yazılı olup farklı olan kayıtlar elenir; damar sayısı katalogda yazmayan (VERİ YOK) kayıtlar kalır ama
    damar sayısı eşleşenlerden sonra sıralanır.
    """
    expected = catalog.get(expected_id) if expected_id else None

    if measured.value is None:
        no_cal = measured.status in (MeasurementStatus.NOT_CALIBRATED,
                                     MeasurementStatus.CALIBRATION_MISMATCH)
        ms = CatalogMatchStatus.NOT_CALIBRATED if no_cal else CatalogMatchStatus.NOT_MEASURED
        es = ExpectedCheckStatus.NOT_CALIBRATED if no_cal else ExpectedCheckStatus.NOT_MEASURED
        if expected is None:
            es = ExpectedCheckStatus.NOT_SELECTED
        return CatalogCheckResult(ms, (), expected, es, None, None, False)
    if measured.unit != UNIT_MM:
        es = ExpectedCheckStatus.NOT_CALIBRATED if expected else ExpectedCheckStatus.NOT_SELECTED
        return CatalogCheckResult(CatalogMatchStatus.NOT_CALIBRATED, (), expected, es, None, None, False)

    notes = []
    u = measured.expanded_uncertainty
    if u is None:
        u = 0.0
        notes.append("Ölçüm belirsizliği bilinmiyor; yalnızca ek tolerans kullanıldı.")
    half = u + max(extra_tolerance_mm, 0.0)
    v = measured.value
    lo, hi = v - half, v + half
    estimated = measured.status is not MeasurementStatus.OK
    if estimated:
        notes.append("Ölçüm doğrulanmış kalibrasyona dayanmıyor; eşleşme tahminidir.")

    cands = []
    excluded = 0
    for e in catalog.entries:
        if hi >= e.outer_diameter_min_mm and lo <= e.outer_diameter_max_mm:
            if core_count is not None and e.core_count is not None and e.core_count != core_count:
                excluded += 1
                continue
            cands.append(Candidate(e, v - e.outer_diameter_nominal_mm,
                                   lo >= e.outer_diameter_min_mm and hi <= e.outer_diameter_max_mm,
                                   diameter_consistency_score(v, u, e)))
    cands.sort(key=lambda c: (core_count is not None and c.entry.core_count is None, -round(c.score, 6),
                              c.entry.id != expected_id, not c.fully_inside, abs(c.deviation_from_nominal_mm)))
    if core_count is not None:
        notes.append(f"Uç kesitte {core_count} damar sayıldı (doğrulanmamış); "
                     f"çapı uyup damar sayısı farklı {excluded} kayıt elendi.")
    if not cands:
        ms = CatalogMatchStatus.NO_MATCH
    elif len(cands) == 1:
        ms = CatalogMatchStatus.UNIQUE_MATCH
    else:
        ms = CatalogMatchStatus.MULTIPLE_MATCH

    if expected is None:
        es, in_c = ExpectedCheckStatus.NOT_SELECTED, None
    else:
        in_c = any(c.entry.id == expected.id for c in cands)
        if lo >= expected.outer_diameter_min_mm and hi <= expected.outer_diameter_max_mm:
            es = ExpectedCheckStatus.CONSISTENT
        elif hi < expected.outer_diameter_min_mm or lo > expected.outer_diameter_max_mm:
            es = ExpectedCheckStatus.INCONSISTENT
        else:
            es = ExpectedCheckStatus.BORDERLINE
    return CatalogCheckResult(ms, tuple(cands[:max_candidates]), expected, es, in_c,
                              (lo, hi), estimated, tuple(notes), core_count, excluded)
