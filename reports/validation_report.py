"""v0.17 Doğrulama (Gage R&R) raporu — PDF."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from config import SOFTWARE_NAME, SOFTWARE_VERSION
from reports.pdf_report import _esc, _kv, _num, _styles, _table, register_fonts
from validation.gage import GageReport

METHOD_TEXT = (
    "Yöntem: Her numunenin dış çapı referans cihazla (kumpas / mikrometre) ölçülüp çalışma alanına girilmiştir. "
    "Uygulamanın aynı numunede kaydettiği her mm ölçümü referansla karşılaştırılır. Tolerans = en büyük "
    "(mutlak, bağıl × referans). Oran için Wilson %95 güven aralığı verilir. Gage R&R: aynı oturum içindeki "
    "dağılım tekrarlanabilirlik (σ_e), oturumlar arası fark tekrar üretilebilirlik (σ_o); %GRR = 6σ_GRR / "
    "tolerans genişliği. Karar: oran ≥ hedef ve alt sınır ≥ hedef − 5 puan → KARŞILANDI.")


def _pct(r) -> str:
    if r is None or not r.n:
        return "—"
    return (f"{r.k}/{r.n} = %{100 * r.rate:.1f}  (%95 aralık %{100 * r.ci[0]:.1f}–%{100 * r.ci[1]:.1f})  → "
            f"{r.verdict_tr}")


def build_validation_report(rep: GageReport, path: str | Path, operator: str = "", branding=None,
                            branding_path: str | Path | None = None) -> Path:
    register_fonts()
    st = _styles()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = _dt.datetime.now()
    s = rep.settings
    story: list = []
    if branding is not None and branding.configured:          # v0.17 kurumsal şablon
        from reports.branding import content_digest, header_flowables
        story += header_flowables(branding, st, branding.next_report_no(branding_path),
                                  content_digest(rep.as_dict()))
    story += [Paragraph("Ölçüm Sistemi Doğrulama Raporu", st["title"]),
              _kv([("Yazılım", f"{SOFTWARE_NAME} {SOFTWARE_VERSION}"),
                   ("Rapor tarihi", now.strftime("%d.%m.%Y %H:%M")),
                   ("Hazırlayan", operator or "—"),
                   ("Tolerans", f"± max({_num(s.abs_tol_mm, 2)} mm; %{100 * s.rel_tol:.1f} × referans)"),
                   ("Hedef", f"Ölçümlerin en az %{100 * s.target:.0f}'ı tolerans içinde")], st),
              Paragraph(_esc(METHOD_TEXT), st["box"]),
              Paragraph("Sonuç", st["h1"]),
              _kv([("Dış çap tolerans içinde", _pct(rep.tolerance)),
                   ("Yanlılık (ortalama hata)", _num(rep.bias_mm) + " mm"),
                   ("Hata std / en büyük |hata|", f"{_num(rep.error_std_mm)} / {_num(rep.max_abs_error_mm)} mm"),
                   ("Doğrusallık", "—" if not rep.linearity else
                    f"hata = {rep.linearity['intercept']:+.3f} + {rep.linearity['slope']:+.4f}·D  "
                    f"(r = {rep.linearity['r']:.2f})"),
                   ("σ tekrarlanabilirlik", _num(rep.sigma_repeat_mm, 4) + " mm"),
                   ("σ tekrar üretilebilirlik", _num(rep.sigma_reprod_mm, 4) + " mm"),
                   ("σ GRR / %GRR", f"{_num(rep.sigma_grr_mm, 4)} mm / "
                                    f"{'—' if rep.pct_grr is None else f'%{rep.pct_grr:.1f}'}"),
                   ("Ayırt edilebilir kategori (ndc)", "—" if rep.ndc is None else str(rep.ndc)),
                   ("Katalog top-1", _pct(rep.catalog_top1)),
                   ("Katalog top-3", _pct(rep.catalog_top3)),
                   ("Damar sayısı", _pct(rep.core_count)),
                   ("Belirsizlik beyanı tutarlılığı (En ≤ 1, beklenen ≈ %95)",
                    _pct(rep.en_rate) + (f"; U kaydı olmayan {rep.n_without_u} ölçüm" if rep.n_without_u else "")),
                   ("Kalibrasyona göre yanlılık", "; ".join(
                       f"{k}: {v['bias_mm']:+.3f} mm (n={v['n']})" for k, v in sorted(rep.by_calibration.items()))
                    or "—")], st)]
    rows = [["Numune", "Referans Ø (mm)", "n", "Ortalama (mm)", "Std (mm)", "Yanlılık (mm)", "Tolerans içi",
             "Oturum"]]
    for r in rep.rows:
        rows.append([r.code, _num(r.ref_mm), r.n, _num(r.mean_mm), _num(r.std_mm), _num(r.bias_mm),
                     f"{r.n_pass}/{r.n}" if r.ref_mm is not None else "—", r.n_sessions])
    story += [Paragraph("Numuneler", st["h1"]),
              _table(rows, st, [3.4 * cm, 2.2 * cm, 1 * cm, 2.2 * cm, 1.8 * cm, 2.1 * cm, 2 * cm, 1.4 * cm])]
    if rep.notes:
        story += [Spacer(1, 6)] + [Paragraph("Not: " + _esc(n), st["small"]) for n in rep.notes]
    if branding is not None and branding.configured:
        from reports.branding import signature_flowables
        story += signature_flowables(branding, st, operator)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.6 * cm, title="Doğrulama Raporu", author=SOFTWARE_NAME)
    doc.build(story)
    return path
