"""Ürün (katalog kaydı) + ölçümler → kalite raporu (Faz 5). Qt içe aktarmaz.

Girdiler isteğe bağlıdır; ölçülmeyen büyüklük karara girmez (DOĞRULANMADI, bilgi amaçlı):

* ``diameter_mm`` — canlı dış çap (yan görünüş) veya uç kesitin elips ortalaması (``MeasuredValue``).
* ``ovality_pct`` — ``MeasuredValue`` (%).
* ``section`` — ``cross_section.analysis.CrossSectionResult``: damar sayısı, damar yalıtımları, dış kılıf.
  Canlı çap yoksa dış çap da buradan alınır.
* ``rules`` — ``quality_control.rules.load_rules`` sözlüğü (kaynaklı kalınlık kuralları).
"""

from __future__ import annotations

from catalog.compare import compare_core_count, compare_min_thickness, compare_outer_diameter, compare_ovality
from core.status import MeasurementStatus
from core.types import UNIT_MM, MeasuredValue
from quality_control.qc import CalibrationGate, QcReport, evaluate, from_comparison

THICKNESS_METHOD = "kalinlik_360_isin_esf"


def thickness_value(d: dict | None) -> MeasuredValue | None:
    """``RingThickness.as_dict()`` → en ince kalınlık (mm, U k=2). mm yoksa None."""
    if not d:
        return None
    mm = d.get("mm") or {}
    v = mm.get("t_min_mm")
    if v is None or not mm.get("calibration_id"):
        return None
    U = mm.get("t_min_U_mm")
    status = MeasurementStatus.OK if mm.get("validated") else MeasurementStatus.LOW_CONFIDENCE
    return MeasuredValue(float(v), UNIT_MM, status, THICKNESS_METHOD,
                         std_uncertainty=None if U is None else U / 2.0, expanded_uncertainty=U,
                         coverage_factor=None if U is None else 2.0, calibration_id=mm["calibration_id"],
                         notes=tuple(d.get("notes") or ()))


def product_comparisons(product, diameter_mm: MeasuredValue | None = None,
                        ovality_pct: MeasuredValue | None = None, section=None, rules: dict | None = None
                        ) -> list[tuple]:
    """Karşılaştırmalar: [(Comparison, etiket, zorunlu mu, düşük güvenli mi), …]. Sıra: dış çap, ovalite,
    (kesit varsa) damar sayısı, damar yalıtımları, dış kılıf."""
    rules = rules or {}
    out: list[tuple] = []
    dia = diameter_mm
    if (dia is None or dia.value is None) and section is not None:
        dia = section.outer_diameter
    low = dia is not None and dia.status is MeasurementStatus.LOW_CONFIDENCE
    out.append((compare_outer_diameter(product, dia), "Dış çap", True, low))
    oc = compare_ovality(product, ovality_pct)
    out.append((oc, "Ovalite", oc.verdict.value not in ("SINIR_YOK", "OLCUM_YOK"), False))
    if section is not None:
        cc = compare_core_count(product, section.n_cores,
                                low_confidence=section.core_count_status is not MeasurementStatus.OK)
        out.append((cc, "Damar sayısı", cc.verdict.value != "SINIR_YOK", False))
        for c in section.cores:
            if c.insulation is None:
                continue
            tv = thickness_value(c.insulation)
            comp = compare_min_thickness(product, "insulation", tv, rules.get("insulation"),
                                         label=f"insulation_min_{c.index}")
            out.append((comp, f"Yalıtım en ince (damar {c.index})", comp.verdict.value != "SINIR_YOK",
                        tv is not None and tv.status is not MeasurementStatus.OK))
        if section.sheath is not None:
            tv = thickness_value(section.sheath)
            comp = compare_min_thickness(product, "sheath", tv, rules.get("sheath"), label="sheath_min")
            out.append((comp, "Dış kılıf en ince", comp.verdict.value != "SINIR_YOK",
                        tv is not None and tv.status is not MeasurementStatus.OK))
    return out


def evaluate_product(product, diameter_mm: MeasuredValue | None = None, ovality_pct: MeasuredValue | None = None,
                     section=None, rules: dict | None = None, gate: CalibrationGate | None = None) -> QcReport:
    if product is None:
        return evaluate((), gate)
    checks = [from_comparison(c, label, gate, required=req, low_confidence=low)
              for c, label, req, low in product_comparisons(product, diameter_mm, ovality_pct, section, rules)]
    return evaluate(checks, gate, product.id)
