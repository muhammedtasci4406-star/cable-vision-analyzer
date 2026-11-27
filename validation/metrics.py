"""Doğrulama metrikleri. Her metrik ayrı raporlanır; veri yoksa None + açıklama (asla 0)."""

from __future__ import annotations

import math
import statistics as st
from dataclasses import dataclass, field

from validation.dataset import ValidationSet


@dataclass
class MetricResult:
    name: str
    n: int
    values: dict = field(default_factory=dict)
    note: str = ""

    def as_dict(self) -> dict:
        return {"name": self.name, "n": self.n, **self.values, "note": self.note}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _ids(vs: ValidationSet, sample_ids: set[str] | None, view: str | None = None) -> list[str]:
    return [i for i, im in vs.images.items()
            if (sample_ids is None or im.sample_id in sample_ids) and (view is None or im.view == view)
            and i in vs.results]


def outer_diameter_error(vs: ValidationSet, sample_ids: set[str] | None = None) -> MetricResult:
    errs = []
    for i in _ids(vs, sample_ids):
        res, im = vs.results[i], vs.images[i]
        ref = vs.reference_mean(im.sample_id, "dis_cap")
        if res.outer_diameter_mm is not None and ref is not None:
            errs.append(res.outer_diameter_mm - ref)
    if not errs:
        return MetricResult("Dış çap ölçüm hatası (mm)", 0, note="Referanslı dış çap sonucu yok")
    a = [abs(e) for e in errs]
    return MetricResult("Dış çap ölçüm hatası (mm)", len(errs), {
        "bias_mm": st.fmean(errs), "mae_mm": st.fmean(a), "rmse_mm": math.sqrt(st.fmean([e * e for e in errs])),
        "max_abs_mm": max(a), "p95_abs_mm": sorted(a)[min(len(a) - 1, int(math.ceil(0.95 * len(a))) - 1)],
        "within_0_1_mm": sum(x <= 0.1 for x in a) / len(a)})


def core_count_accuracy(vs: ValidationSet, sample_ids: set[str] | None = None) -> MetricResult:
    k = n = 0
    for i in _ids(vs, sample_ids, "KESIT"):
        ref = vs.reference_mean(vs.images[i].sample_id, "damar_sayisi")
        res = vs.results[i].core_count
        if ref is None or res is None:
            continue
        n += 1
        k += int(res == round(ref))
    if n == 0:
        return MetricResult("Damar sayısı tespit başarısı", 0,
                            note="Kesit görüntüsü + damar sayısı referansı + sistem sonucu yok "
                                 "(damar analizi henüz uygulanmadı)")
    return MetricResult("Damar sayısı tespit başarısı", n, {"accuracy": k / n, "ci95": wilson_interval(k, n)})


def core_diameter_error(vs: ValidationSet, sample_ids: set[str] | None = None) -> MetricResult:
    errs = []
    for i in _ids(vs, sample_ids, "KESIT"):
        res = vs.results[i]
        sid = vs.images[i].sample_id
        for idx, d in enumerate(res.core_diameters_mm, start=1):
            ref = vs.reference_mean(sid, "damar_cap", idx) or vs.reference_mean(sid, "damar_cap")
            if ref is not None:
                errs.append(d - ref)
    if not errs:
        return MetricResult("Damar çapı ölçüm hatası (mm)", 0, note="Damar çapı sonucu veya referansı yok")
    a = [abs(e) for e in errs]
    return MetricResult("Damar çapı ölçüm hatası (mm)", len(errs),
                        {"bias_mm": st.fmean(errs), "mae_mm": st.fmean(a), "max_abs_mm": max(a)})


def classification_accuracy(vs: ValidationSet, sample_ids: set[str] | None = None) -> MetricResult:
    """Kablo tipi sınıflandırma: en iyi aday doğru ürün mü (ürün ve aile düzeyinde ayrı)."""
    kp = kf = n = nf = 0
    for i in _ids(vs, sample_ids):
        s = vs.samples[vs.images[i].sample_id]
        res = vs.results[i]
        if not s.in_catalog or s.true_product_id is None or res.top_product_id is None:
            continue
        n += 1
        kp += int(res.top_product_id == s.true_product_id)
        if res.top_family is not None and s.family:
            nf += 1
            kf += int(res.top_family == s.family)
    if n == 0:
        return MetricResult("Kablo tipi sınıflandırma başarısı", 0, note="Katalogda olan numune sonucu yok")
    v = {"product_accuracy": kp / n, "product_ci95": wilson_interval(kp, n)}
    if nf:
        v.update({"family_accuracy": kf / nf, "family_ci95": wilson_interval(kf, nf)})
    return MetricResult("Kablo tipi sınıflandırma başarısı", n, v)


def threshold_analysis(vs: ValidationSet, threshold: float = 0.80, sample_ids: set[str] | None = None) -> MetricResult:
    """Eşik üstü ("YÜKSEK EŞLEŞME") bildirimlerinin gerçek başarısı.

    * kapsama: sonuçların kaçında en iyi skor ≥ eşik
    * kesinlik: eşik üstü bildirimlerin kaçı doğru ürün
    * yanlış pozitif oranı: eşik üstü bildirimlerin kaçı YANLIŞ ürün (katalogda olmayan numuneler dahil)
    * katalog dışı numunede yanlış alarm: katalogda olmayan numunelerin kaçında eşik aşıldı
    """
    alerts = correct = total = out_cat = out_cat_alert = 0
    for i in _ids(vs, sample_ids):
        s = vs.samples[vs.images[i].sample_id]
        res = vs.results[i]
        if res.top_score is None:
            continue
        total += 1
        if not s.in_catalog:
            out_cat += 1
        if res.top_score >= threshold:
            alerts += 1
            ok = s.in_catalog and res.top_product_id == s.true_product_id
            correct += int(ok)
            if not s.in_catalog:
                out_cat_alert += 1
    name = f"%{threshold * 100:.0f} eşleşme eşiği"
    if total == 0:
        return MetricResult(name, 0, note="Skorlu sistem sonucu yok")
    v = {"threshold": threshold, "coverage": alerts / total, "alerts": alerts,
         "precision": (correct / alerts) if alerts else None,
         "precision_ci95": wilson_interval(correct, alerts),
         "false_positive_rate": ((alerts - correct) / alerts) if alerts else None,
         "out_of_catalog_samples": out_cat,
         "out_of_catalog_false_alarm_rate": (out_cat_alert / out_cat) if out_cat else None}
    return MetricResult(name, total, v)


def threshold_sweep(vs: ValidationSet, sample_ids: set[str] | None = None,
                    thresholds=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)) -> list[MetricResult]:
    return [threshold_analysis(vs, t, sample_ids) for t in thresholds]


def repeatability(vs: ValidationSet, sample_ids: set[str] | None = None) -> MetricResult:
    """Aynı numune + aynı oturumdaki tekrar ölçümlerin birleşik standart sapması (ISO 5725 r = 2,8·s_r).

    Ayrıca referans aletin kendi tekrarlanabilirliği (kumpas/mikrometre tekrarları) verilir.
    """
    groups: dict[tuple[str, str], list[float]] = {}
    for i in _ids(vs, sample_ids):
        im, res = vs.images[i], vs.results[i]
        if res.outer_diameter_mm is not None:
            groups.setdefault((im.sample_id, im.session), []).append(res.outer_diameter_mm)
    usable = [g for g in groups.values() if len(g) >= 2]
    v: dict = {}
    if usable:
        num = sum((len(g) - 1) * st.variance(g) for g in usable)
        dof = sum(len(g) - 1 for g in usable)
        s_r = math.sqrt(num / dof)
        v.update({"system_sr_mm": s_r, "system_r_mm": 2.8 * s_r, "groups": len(usable)})
    ref_groups: dict[tuple[str, str], list[float]] = {}
    for r in vs.references:
        if r.quantity == "dis_cap" and (sample_ids is None or r.sample_id in sample_ids):
            ref_groups.setdefault((r.sample_id, r.instrument), []).append(r.value)
    ref_usable = [g for g in ref_groups.values() if len(g) >= 2]
    if ref_usable:
        num = sum((len(g) - 1) * st.variance(g) for g in ref_usable)
        dof = sum(len(g) - 1 for g in ref_usable)
        v["reference_sr_mm"] = math.sqrt(num / dof)
    if not v:
        return MetricResult("Tekrarlanabilirlik", 0,
                            note="Aynı numune/oturumda en az 2 tekrar ölçüm gerekir")
    return MetricResult("Tekrarlanabilirlik", sum(len(g) for g in usable), v)


def evaluate(vs: ValidationSet, sample_ids: set[str] | None = None, threshold: float = 0.80) -> dict:
    return {
        "outer_diameter": outer_diameter_error(vs, sample_ids).as_dict(),
        "core_count": core_count_accuracy(vs, sample_ids).as_dict(),
        "core_diameter": core_diameter_error(vs, sample_ids).as_dict(),
        "classification": classification_accuracy(vs, sample_ids).as_dict(),
        "threshold": threshold_analysis(vs, threshold, sample_ids).as_dict(),
        "threshold_sweep": [m.as_dict() for m in threshold_sweep(vs, sample_ids)],
        "repeatability": repeatability(vs, sample_ids).as_dict(),
    }
