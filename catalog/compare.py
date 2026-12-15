"""Ölçüm sonucu ↔ katalog sınırı karşılaştırması (uygunluk kararı).

İki ayrı kavram karıştırılmaz:

* **Eşleştirme toleransı** (``CatalogDB.match_catalog``): "bu kablo hangi ürün olabilir?" sorusu için bir
  varsayımdır (yaklaşık dış çap ± %5 / 0,3 mm). Ürün şartnamesi değildir.
* **Katalog sınırı** (bu modül): yalnızca kaynak belgede gerçekten yazan sınır kullanılır — üreticinin
  min/maks dış çapı, izin verilen en büyük ovalite. Kaynak yalnızca "yaklaşık" değer veriyorsa sınır
  yoktur → ``SINIR_YOK`` (sınır uydurulmaz).

Karar kuralı (ölçüm belirsizliğini hesaba katan, "koruma bandı" yaklaşımı; ISO 14253-1'deki uygunluk /
uygunsuzluk ispatı kavramına dayanır, standart metni kullanılmaz):

* [değer − U, değer + U] tamamen sınırlar içinde → ``UYGUN``
* tamamen dışında → ``UYGUN_DEGIL``
* sınır belirsizlik aralığının içinde kalıyorsa → ``BELIRSIZ`` (karar verilemez; daha iyi ölçüm gerekir)
* U hesaplanmamışsa karar yalnızca değere göre verilir ve ``BELIRSIZLIK_YOK`` notu eklenir; durum en fazla
  ``UYGUN_BELIRSIZLIKSIZ`` / ``UYGUN_DEGIL_BELIRSIZLIKSIZ`` olur.

Ölçüm mm değilse (kalibrasyon yok/uyuşmuyor) veya değer yoksa karşılaştırma yapılmaz (``OLCUM_YOK``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from catalog.catalog_db import ProductRecord
from core.types import UNIT_MM, UNIT_PCT, MeasuredValue


class Verdict(str, Enum):
    UYGUN = "UYGUN"
    UYGUN_DEGIL = "UYGUN_DEGIL"
    BELIRSIZ = "BELIRSIZ"
    UYGUN_BELIRSIZLIKSIZ = "UYGUN_BELIRSIZLIKSIZ"
    UYGUN_DEGIL_BELIRSIZLIKSIZ = "UYGUN_DEGIL_BELIRSIZLIKSIZ"
    SINIR_YOK = "SINIR_YOK"
    OLCUM_YOK = "OLCUM_YOK"

    @property
    def label_tr(self) -> str:
        return {
            "UYGUN": "Katalog sınırları içinde (belirsizlik dahil)",
            "UYGUN_DEGIL": "Katalog sınırları dışında (belirsizlik dahil)",
            "BELIRSIZ": "Karar verilemez: sınır ölçüm belirsizliği aralığında",
            "UYGUN_BELIRSIZLIKSIZ": "Değer sınırlar içinde; belirsizlik hesaplanmadı",
            "UYGUN_DEGIL_BELIRSIZLIKSIZ": "Değer sınırlar dışında; belirsizlik hesaplanmadı",
            "SINIR_YOK": "Kaynakta bu büyüklük için sınır yok",
            "OLCUM_YOK": "Karşılaştırılabilir ölçüm yok",
        }[self.value]


@dataclass(frozen=True)
class Comparison:
    quantity: str                       # outer_diameter | ovality | core_count | insulation_min_<i> | sheath_min
    verdict: Verdict
    product_id: str
    value: float | None
    unit: str
    expanded_uncertainty: float | None
    lower: float | None
    upper: float | None
    limit_source: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {"quantity": self.quantity, "verdict": self.verdict.value, "verdict_tr": self.verdict.label_tr,
                "product_id": self.product_id, "value": self.value, "unit": self.unit,
                "expanded_uncertainty": self.expanded_uncertainty, "lower": self.lower, "upper": self.upper,
                "limit_source": self.limit_source, "notes": list(self.notes)}


def decide(value: float, U: float | None, lower: float | None, upper: float | None) -> Verdict:
    lo = -float("inf") if lower is None else lower
    hi = float("inf") if upper is None else upper
    if U is None:
        return Verdict.UYGUN_BELIRSIZLIKSIZ if lo <= value <= hi else Verdict.UYGUN_DEGIL_BELIRSIZLIKSIZ
    if lo <= value - U and value + U <= hi:
        return Verdict.UYGUN
    if value + U < lo or value - U > hi:
        return Verdict.UYGUN_DEGIL
    return Verdict.BELIRSIZ


def _source(p: ProductRecord, field_name: str) -> str:
    import json

    fs = p["field_sources"]
    if fs:
        d = json.loads(fs)
        if field_name in d:
            return d[field_name]
    return p["manufacturer_doc"] or p["data_source"] or "kaynak belirtilmemiş"


def _measured(m: MeasuredValue | None, unit: str) -> tuple[float | None, float | None, list[str]]:
    if m is None or m.value is None or not m.status.has_value:
        return None, None, ["Ölçüm değeri yok" + (f" ({m.status.value})" if m is not None else "")]
    if m.unit != unit:
        return None, None, [f"Ölçüm birimi {m.unit}, karşılaştırma için {unit} gerekli (kalibrasyon?)"]
    U = m.expanded_uncertainty
    if U is None and m.std_uncertainty is not None:
        U = 2.0 * m.std_uncertainty
    notes = [] if U is not None else ["Belirsizlik hesaplanmadı: karar yalnızca değere göre"]
    if m.status.value == "LOW_CONFIDENCE":
        notes.append("Ölçüm düşük güvenli (LOW_CONFIDENCE)")
    return float(m.value), U, notes


def compare_outer_diameter(p: ProductRecord, measured_mm: MeasuredValue | None) -> Comparison:
    lo, hi = p["outer_diameter_min_mm"], p["outer_diameter_max_mm"]
    v, U, notes = _measured(measured_mm, UNIT_MM)
    if lo is None and hi is None:
        od = p["outer_diameter_mm"]
        n = ["Kaynak yalnızca " + ("yaklaşık/nominal dış çap" if od is not None else "dış çap vermiyor")
             + " veriyor: uygunluk sınırı yok (eşleştirme toleransı şartname değildir)"]
        return Comparison("outer_diameter", Verdict.SINIR_YOK, p.id, v, UNIT_MM, U, None, None,
                          _source(p, "outer_diameter_mm"), tuple(n + notes))
    if v is None:
        return Comparison("outer_diameter", Verdict.OLCUM_YOK, p.id, None, UNIT_MM, None, lo, hi,
                          _source(p, "outer_diameter_min_mm"), tuple(notes))
    return Comparison("outer_diameter", decide(v, U, lo, hi), p.id, v, UNIT_MM, U, lo, hi,
                      _source(p, "outer_diameter_min_mm"), tuple(notes))


def compare_ovality(p: ProductRecord, ovality_pct: MeasuredValue | None) -> Comparison:
    lim = p["ovality_max_pct"]
    v, U, notes = _measured(ovality_pct, UNIT_PCT)
    if lim is None:
        return Comparison("ovality", Verdict.SINIR_YOK, p.id, v, UNIT_PCT, U, None, None,
                          _source(p, "ovality_max_pct"), tuple(["Kaynakta ovalite sınırı yok"] + notes))
    if v is None:
        return Comparison("ovality", Verdict.OLCUM_YOK, p.id, None, UNIT_PCT, None, 0.0, lim,
                          _source(p, "ovality_max_pct"), tuple(notes))
    notes.append("Ovalite tanımı programındır ((D_max − D_min)/D_mean); kaynaktaki tanımla aynı olduğu "
                 "kontrol edilmeli")
    return Comparison("ovality", decide(v, U, None, lim), p.id, v, UNIT_PCT, U, 0.0, lim,
                      _source(p, "ovality_max_pct"), tuple(notes))


def compare_core_count(p: ProductRecord, n_cores: int | None, low_confidence: bool = True) -> Comparison:
    """Damar sayısı: kaynaktaki ``core_count`` ile tam eşitlik. Otomatik damar sayımı doğrulanmamış
    (LOW_CONFIDENCE) olduğundan eşitlik en fazla "belirsizliksiz uygun" olur, fark "belirsiz" sayılır."""
    want = p["core_count"]
    src = _source(p, "core_count")
    if want is None:
        return Comparison("core_count", Verdict.SINIR_YOK, p.id, n_cores, "adet", None, None, None, src,
                          ("Kaynakta damar sayısı yok",))
    if n_cores is None:
        return Comparison("core_count", Verdict.OLCUM_YOK, p.id, None, "adet", None, want, want, src,
                          ("Uç kesitte damar sayılmadı",))
    same = int(n_cores) == int(want)
    if low_confidence:
        v = Verdict.UYGUN_BELIRSIZLIKSIZ if same else Verdict.BELIRSIZ
        notes = ("Otomatik damar sayımı doğrulanmamış (düşük güvenli): operatör onayı gerekir",)
    else:
        v = Verdict.UYGUN if same else Verdict.UYGUN_DEGIL
        notes = ()
    return Comparison("core_count", v, p.id, float(n_cores), "adet", None, float(want), float(want), src, notes)


THICKNESS_FIELDS = {"insulation": "insulation_thickness_mm", "sheath": "sheath_thickness_mm"}


def compare_min_thickness(p: ProductRecord, quantity: str, t_min_mm: MeasuredValue | None, rule=None,
                          label: str | None = None) -> Comparison:
    """En ince yalıtım / kılıf kalınlığı. Alt sınır = kural(nominal); ``rule``: ``quality_control.rules``.

    Nominal kalınlık sınır DEĞİLDİR: kural yoksa (veya kaynakta nominal yoksa) ``SINIR_YOK``."""
    fld = THICKNESS_FIELDS[quantity]
    q = label or f"{quantity}_min"
    nominal = p[fld]
    v, U, notes = _measured(t_min_mm, UNIT_MM)
    src = _source(p, fld)
    if nominal is None:
        return Comparison(q, Verdict.SINIR_YOK, p.id, v, UNIT_MM, U, None, None, src,
                          tuple(["Kaynakta nominal kalınlık yok"] + notes))
    if rule is None:
        return Comparison(q, Verdict.SINIR_YOK, p.id, v, UNIT_MM, U, None, None, src, tuple(
            [f"Nominal {nominal:g} mm kaynakta var ama en ince nokta için kaynaklı kural tanımlı değil "
             "(nominal değer sınır değildir; Kalite kuralları penceresinden standarttaki kuralı girin)"] + notes))
    lo = rule.lower_mm(nominal)
    src = f"{src}; kural: {rule.text_tr}"
    if v is None:
        return Comparison(q, Verdict.OLCUM_YOK, p.id, None, UNIT_MM, None, lo, None, src, tuple(notes))
    return Comparison(q, decide(v, U, lo, None), p.id, v, UNIT_MM, U, lo, None, src, tuple(notes))


def compare_product(p: ProductRecord, diameter_mm: MeasuredValue | None = None,
                    ovality_pct: MeasuredValue | None = None) -> list[Comparison]:
    return [compare_outer_diameter(p, diameter_mm), compare_ovality(p, ovality_pct)]
