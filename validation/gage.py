"""v0.17 Doğrulama sihirbazı: çalışma alanı kayıtlarından ölçüm sistemi analizi (MSA / Gage R&R).

Girdi: numunelerin referans değerleri (kumpas / mikrometre, ``reference`` tablosu) ve aynı numunelerin
uygulamadaki ölçümleri (``measurement`` tablosu; oturum = tekrar grubu / operatör / gün).

Çıktılar:
* **Tolerans içinde kalma oranı** (%90 hedefi): |ölçüm − referans| ≤ max(mutlak, bağıl·referans), Wilson %95 aralığı.
* **Yanlılık** (ortalama hata), hata std, en büyük mutlak hata.
* **Doğrusallık**: hata = a + b·referans doğrusal uydurma.
* **Tekrarlanabilirlik** (σ_e, aynı oturum içi), **tekrar üretilebilirlik** (σ_o, oturumlar arası),
  σ_GRR, %GRR (toleransa göre, 6σ / tolerans genişliği) ve ayırt edilebilir kategori sayısı (ndc).
* **Katalog top-1 / top-3**: numunenin katalog tipi biliniyorsa, kaydın aday listesinde kaçıncı sırada.
* **Damar sayısı doğruluğu**: referans "damar_sayisi" ile uç kesit analizinin sayısı.

Karar kuralı (``target`` = 0,90): nokta tahmini ≥ hedef VE Wilson alt sınırı ≥ hedef − 0,05 → KARŞILANDI;
Wilson üst sınırı < hedef → KARŞILANMADI; n < ``min_n`` → YETERSİZ VERİ; aksi halde BELİRSİZ (daha fazla ölçüm).
Bu modül sayı uydurmaz: veri yoksa değer None döner.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from statistics import mean, stdev
from typing import Any

from validation.metrics import wilson_interval

VERDICT_TR = {
    "MET": "KARŞILANDI",
    "NOT_MET": "KARŞILANMADI",
    "UNCERTAIN": "BELİRSİZ — daha fazla ölçüm gerekli",
    "INSUFFICIENT": "YETERSİZ VERİ",
}


@dataclass(frozen=True)
class GageSettings:
    abs_tol_mm: float = 0.10
    rel_tol: float = 0.01
    target: float = 0.90
    min_n: int = 30

    def tol(self, ref: float) -> float:
        return max(self.abs_tol_mm, self.rel_tol * abs(ref))


@dataclass
class RateResult:
    k: int
    n: int
    rate: float | None
    ci: tuple[float, float] | None
    verdict: str

    @property
    def verdict_tr(self) -> str:
        return VERDICT_TR[self.verdict]

    def as_dict(self) -> dict:
        return {"k": self.k, "n": self.n, "rate": self.rate, "ci": list(self.ci) if self.ci else None,
                "verdict": self.verdict}


@dataclass
class SampleRow:
    sample_id: int
    code: str
    ref_mm: float | None
    n: int
    mean_mm: float | None
    std_mm: float | None
    bias_mm: float | None
    n_pass: int
    n_sessions: int


@dataclass
class GageReport:
    settings: GageSettings
    rows: list[SampleRow]
    tolerance: RateResult
    bias_mm: float | None = None
    error_std_mm: float | None = None
    max_abs_error_mm: float | None = None
    linearity: dict | None = None            # {"intercept", "slope", "r"}
    sigma_repeat_mm: float | None = None
    sigma_reprod_mm: float | None = None
    sigma_grr_mm: float | None = None
    pct_grr: float | None = None
    ndc: int | None = None
    catalog_top1: RateResult | None = None
    catalog_top3: RateResult | None = None
    core_count: RateResult | None = None
    en_rate: RateResult | None = None        # Faz 7: |hata| ≤ √(U² + U_ref²) oranı (En ≤ 1), hedef %95
    n_without_u: int = 0                     # belirsizlik beyanı olmayan mm ölçümü
    by_calibration: dict = field(default_factory=dict)   # kalibrasyon kimliği → {"n", "bias_mm", "max_abs_mm"}
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("bias_mm", "error_std_mm", "max_abs_error_mm", "linearity",
                                            "sigma_repeat_mm", "sigma_reprod_mm", "sigma_grr_mm", "pct_grr",
                                            "ndc", "notes")}
        d["tolerance"] = self.tolerance.as_dict()
        d["n_without_u"] = self.n_without_u
        d["by_calibration"] = self.by_calibration
        for k in ("catalog_top1", "catalog_top3", "core_count", "en_rate"):
            v = getattr(self, k)
            d[k] = v.as_dict() if v else None
        d["settings"] = vars(self.settings)
        d["rows"] = [vars(r) for r in self.rows]
        return d

    def summary_tr(self) -> str:
        t = self.tolerance
        lines = []
        if t.n:
            lines.append(f"Tolerans içinde: {t.k}/{t.n} = %{100 * t.rate:.1f} "
                         f"(%95 aralık %{100 * t.ci[0]:.1f}–%{100 * t.ci[1]:.1f}) → "
                         f"%{100 * self.settings.target:.0f} hedefi: {t.verdict_tr}")
        else:
            lines.append("Referans değeri olan numunede mm ölçümü yok → " + t.verdict_tr)
        if self.bias_mm is not None:
            lines.append(f"Yanlılık: {self.bias_mm:+.3f} mm · hata std {_f(self.error_std_mm)} mm · "
                         f"en büyük |hata| {_f(self.max_abs_error_mm)} mm")
        if self.linearity:
            lines.append(f"Doğrusallık: hata = {self.linearity['intercept']:+.3f} + "
                         f"{self.linearity['slope']:+.4f}·D (r = {self.linearity['r']:.2f})")
        if self.sigma_grr_mm is not None:
            lines.append(f"Gage R&R: σ_tekrar {_f(self.sigma_repeat_mm, 4)} mm, σ_üretilebilirlik "
                         f"{_f(self.sigma_reprod_mm, 4)} mm, σ_GRR {_f(self.sigma_grr_mm, 4)} mm"
                         + (f", %GRR (toleransa göre) %{self.pct_grr:.1f}" if self.pct_grr is not None else "")
                         + (f", ndc {self.ndc}" if self.ndc is not None else ""))
        if self.en_rate is not None and self.en_rate.n:
            e = self.en_rate
            lines.append(f"Belirsizlik beyanı tutarlılığı (En ≤ 1): {e.k}/{e.n} = %{100 * e.rate:.1f} "
                         f"(%95 aralık %{100 * e.ci[0]:.1f}–%{100 * e.ci[1]:.1f}) → %95 beklentisi: {e.verdict_tr}")
        if self.n_without_u:
            lines.append(f"{self.n_without_u} mm ölçümünde belirsizlik (U) kaydı yok; En hesabına girmedi.")
        if len(self.by_calibration) > 1:
            lines.append("Kalibrasyona göre yanlılık: " + "; ".join(
                f"{k}: {v['bias_mm']:+.3f} mm (n={v['n']})" for k, v in sorted(self.by_calibration.items())))
        for name, r in (("Katalog top-1", self.catalog_top1), ("Katalog top-3", self.catalog_top3),
                        ("Damar sayısı", self.core_count)):
            if r is not None and r.n:
                lines.append(f"{name}: {r.k}/{r.n} = %{100 * r.rate:.1f} → {r.verdict_tr}")
        lines += self.notes
        return "\n".join(lines)


def _f(v, nd: int = 3) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def rate_result(k: int, n: int, target: float, min_n: int) -> RateResult:
    if n == 0:
        return RateResult(0, 0, None, None, "INSUFFICIENT")
    ci = wilson_interval(k, n)
    p = k / n
    if n < min_n:
        v = "INSUFFICIENT"
    elif p >= target and ci[0] >= target - 0.05:
        v = "MET"
    elif ci[1] < target:
        v = "NOT_MET"
    else:
        v = "UNCERTAIN"
    return RateResult(k, n, p, ci, v)


def _linfit(x: list[float], y: list[float]) -> dict | None:
    if len(x) < 3 or len(set(round(v, 6) for v in x)) < 2:
        return None
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    syy = sum((b - my) ** 2 for b in y)
    slope = sxy / sxx
    r = sxy / math.sqrt(sxx * syy) if syy > 0 else 0.0
    return {"intercept": my - slope * mx, "slope": slope, "r": r}


def grr(groups: dict[int, dict[int, list[float]]], tol_width: float | None,
        part_sigma: float | None) -> tuple[float | None, float | None, float | None, float | None, int | None]:
    """ANOVA'ya dayalı basit Gage R&R. ``groups[numune][oturum] = [ölçümler]``.

    σ_e² = oturum içi birleşik varyans; σ_o² = max(0, oturum ortalamalarının numune içi varyansı − σ_e²/n̄).
    """
    ss_w = df_w = 0.0
    between: list[float] = []
    n_in: list[int] = []
    for sessions in groups.values():
        means = []
        for vals in sessions.values():
            if len(vals) >= 2:
                m = mean(vals)
                ss_w += sum((v - m) ** 2 for v in vals)
                df_w += len(vals) - 1
            if vals:
                means.append(mean(vals))
                n_in.append(len(vals))
        if len(means) >= 2:
            between.append(stdev(means) ** 2)
    if df_w == 0:
        return None, None, None, None, None
    s_e2 = ss_w / df_w
    s_e = math.sqrt(s_e2)
    s_o = None
    if between:
        nbar = mean(n_in)
        s_o = math.sqrt(max(0.0, mean(between) - s_e2 / nbar))
    s_grr = math.sqrt(s_e2 + (s_o or 0.0) ** 2)
    pct = 100 * 6 * s_grr / tol_width if tol_width else None
    ndc = int(1.41 * part_sigma / s_grr) if (part_sigma and s_grr > 0) else None
    return s_e, s_o, s_grr, pct, ndc


def _candidates(m: dict) -> list[str]:
    try:
        cc = (json.loads(m.get("data") or "{}").get("catalog_check") or {})
    except (TypeError, ValueError):
        return []
    return [c.get("id") for c in cc.get("candidates") or []]


def _n_cores(m: dict) -> int | None:
    try:
        res = json.loads(m.get("data") or "{}").get("result") or {}
    except (TypeError, ValueError):
        return None
    n = ((res.get("analyses") or {}).get("section") or {}).get("n_cores")
    return int(n) if isinstance(n, int) else None


EN_TARGET = 0.95      # k=2 genişletilmiş belirsizlik doğruysa |hata| ≤ U oranı ≈ %95 beklenir


def reference_expanded_u(refs: list[dict]) -> float | None:
    """Referans (kumpas/mikrometre) ortalamasının genişletilmiş belirsizliği U_ref (k=2), mm.

    Çözünürlük ``resolution`` dikdörtgen dağılım (u = r/√12) sayılır; birden çok okuma varsa ortalamanın standart
    hatası da eklenir. Çözünürlük ve tekrar yoksa ``None`` (bilinmiyor; 0 uydurulmaz, çağıran karar verir).
    """
    if not refs:
        return None
    vals = [r["value"] for r in refs]
    res = [r.get("resolution") for r in refs if r.get("resolution")]
    parts = []
    if res:
        parts.append(max(res) / math.sqrt(12.0))
    if len(vals) > 1:
        parts.append(stdev(vals) / math.sqrt(len(vals)))
    if not parts:
        return None
    return 2.0 * math.sqrt(sum(p * p for p in parts))


def analyze_workspace(db: Any, settings: GageSettings | None = None, sample_ids: list[int] | None = None,
                      project_id: int | None = None) -> GageReport:
    """Çalışma alanındaki (``ProjectDB``) numunelerden doğrulama raporu."""
    s = settings or GageSettings()
    samples = db.samples(project_id)
    if sample_ids is not None:
        wanted = set(sample_ids)
        samples = [x for x in samples if x["id"] in wanted]
    rows: list[SampleRow] = []
    k = n = 0
    refs_x: list[float] = []
    errs: list[float] = []
    groups: dict[int, dict[int, list[float]]] = {}
    tols: list[float] = []
    ref_vals: list[float] = []
    t1 = t3 = nc = 0
    ck = cn = 0
    en_k = en_n = n_no_u = 0
    by_cal: dict[str, list[float]] = {}
    no_ref_u: set[str] = set()
    notes: list[str] = []
    for smp in samples:
        refs = db.references(smp["id"])
        drefs = [r for r in refs if r["quantity"] == "dis_cap"]
        dref = [r["value"] for r in drefs]
        cref = [int(r["value"]) for r in refs if r["quantity"] == "damar_sayisi"]
        ms = db.measurements(smp["id"])
        vals = [(m["session_id"], m["diameter_mm"]) for m in ms if m.get("diameter_mm") is not None]
        ref = mean(dref) if dref else None
        U_ref = reference_expanded_u(drefs)
        n_pass = 0
        if ref is not None and vals:
            tol = s.tol(ref)
            tols.append(tol)
            ref_vals.append(ref)
            g = groups.setdefault(smp["id"], {})
            for ses, v in vals:
                e = v - ref
                errs.append(e)
                refs_x.append(ref)
                ok = abs(e) <= tol
                n_pass += ok
                g.setdefault(ses, []).append(v)
            k += n_pass
            n += len(vals)
            for m in ms:
                v = m.get("diameter_mm")
                if v is None:
                    continue
                e = v - ref
                cal = m.get("scale_id") or "kimliksiz"
                b = by_cal.setdefault(cal, [])
                b.append(e)
                U = m.get("u_mm")
                if U is None or U <= 0:
                    n_no_u += 1
                    continue
                en_n += 1
                en_k += abs(e) <= math.hypot(U, U_ref or 0.0)
            if not U_ref:
                no_ref_u.add(smp["code"])
        cat_id = smp.get("catalog_id")
        if cat_id:
            for m in ms:
                c = _candidates(m)
                if not c:
                    continue
                nc += 1
                t1 += c[:1] == [cat_id]
                t3 += cat_id in c[:3]
        if cref:
            for m in ms:
                got = _n_cores(m)
                if got is not None:
                    cn += 1
                    ck += got == cref[0]
        vv = [v for _, v in vals]
        rows.append(SampleRow(smp["id"], smp["code"], ref, len(vv), mean(vv) if vv else None,
                              stdev(vv) if len(vv) > 1 else None,
                              (mean(vv) - ref) if (vv and ref is not None) else None, n_pass,
                              len({ses for ses, _ in vals})))
    rep = GageReport(s, rows, rate_result(k, n, s.target, s.min_n), notes=notes, n_without_u=n_no_u)
    rep.by_calibration = {c: {"n": len(es), "bias_mm": mean(es), "max_abs_mm": max(abs(x) for x in es)}
                          for c, es in by_cal.items()}
    if en_n:
        rep.en_rate = rate_result(en_k, en_n, EN_TARGET, s.min_n)
        if no_ref_u:
            notes.append("Referans çözünürlüğü girilmemiş numuneler (" + ", ".join(sorted(no_ref_u)) +
                         "): referans belirsizliği 0 alındı, En sıkı hesaplandı.")
    if errs:
        rep.bias_mm = mean(errs)
        rep.error_std_mm = stdev(errs) if len(errs) > 1 else None
        rep.max_abs_error_mm = max(abs(e) for e in errs)
        rep.linearity = _linfit(refs_x, errs)
        tol_width = 2 * mean(tols) if tols else None
        part = stdev(ref_vals) if len(ref_vals) > 1 else None
        (rep.sigma_repeat_mm, rep.sigma_reprod_mm, rep.sigma_grr_mm, rep.pct_grr,
         rep.ndc) = grr(groups, tol_width, part)
        if rep.sigma_repeat_mm is None:
            notes.append("Tekrarlanabilirlik için aynı oturumda en az 2 ölçüm gerekir.")
        if rep.sigma_reprod_mm is None and rep.sigma_repeat_mm is not None:
            notes.append("Tekrar üretilebilirlik için her numunede en az 2 oturum (farklı gün / operatör) gerekir.")
    else:
        notes.append("Dış çap referansı girilmiş ve mm ölçümü olan numune yok. Numuneye kumpas/mikrometre "
                     "değerini 'Referans' olarak girin ve ölçek alarak ölçüm kaydedin.")
    if nc:
        rep.catalog_top1 = rate_result(t1, nc, s.target, s.min_n)
        rep.catalog_top3 = rate_result(t3, nc, s.target, s.min_n)
    if cn:
        rep.core_count = rate_result(ck, cn, s.target, s.min_n)
    if n and n < 150:
        notes.append(f"{n} ölçüm var. %90 iddiasının alt sınırının %85'i geçmesi için yaklaşık 150 bağımsız "
                     "ölçüm gerekir (ör. 30 kablo × 5 tekrar, iki ayrı gün).")
    return rep
