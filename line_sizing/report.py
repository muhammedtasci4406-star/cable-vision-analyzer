"""Hat hesabı PDF raporu (ReportLab + gömülü DejaVu Sans). Qt içe aktarmaz."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from line_sizing.calc import DEVICE_TR, SizingResult
from line_sizing.tables import INSULATION_TR, MATERIAL_TR, METHOD_TR, LineTables, load_tables

DISCLAIMER_TR = ("Bu hesap IEC 60364-5-52, IEC 60364-4-43 ve IEC 60228 tablolarının yayımlanmış kopyalarından "
                 "(kaynaklar son bölümde) yapılan bir ön boyutlandırmadır. Tablolar resmî standart metniyle "
                 "karşılaştırılmamıştır. Uygulamada üretici katalog değerleri, yerel yönetmelik (Elektrik İç Tesisleri "
                 "Yönetmeliği) ve yetkili mühendis onayı önceliklidir. Tabloda olmayan değer tahmin edilmez: "
                 "'VERİ YOK' olarak gösterilir.")


def _n(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}".replace(".", ",")


def build_line_report(result: SizingResult, path: str | Path, tables: LineTables | None = None,
                      title: str = "Hat Hesabı Raporu") -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    from config import SOFTWARE_NAME, SOFTWARE_VERSION
    from reports.pdf_report import FONT, _esc, _kv, _styles, _table, register_fonts

    tables = tables or load_tables()
    register_fonts()
    st = _styles()
    i = result.inp
    path = Path(path)
    now = datetime.now()
    story = [Paragraph(_esc(title + (f" — {i.label}" if i.label else "")), st["title"]),
             Paragraph(_esc(DISCLAIMER_TR), st["box"]),
             Paragraph("Hat bilgileri", st["h1"])]
    story.append(_kv([
        ("Sistem", {"1F": "Tek faz (faz-nötr)", "3F": "Üç faz", "DC": "Doğru akım"}[i.system]
                   + f", {i.nominal_voltage():g} V"),
        ("Yük akımı IB / cos φ", f"{i.current_a:g} A" + ("" if i.system == "DC" else f" / {i.cos_phi:g}")),
        ("Kablo tipi", result.cable.label if result.cable else "Genel (tip seçilmedi)"),
        ("Üretici verisi", f"{i.product.label} — {i.product.source}" if i.product else "Yok (standart tablo)"),
        ("Hat uzunluğu", f"{i.length_m:g} m"),
        ("İletken / yalıtım", f"{MATERIAL_TR[i.material]}, sınıf {i.conductor_class} / "
                              f"{INSULATION_TR.get(i.insulation, i.insulation)}"),
        ("Döşeme yöntemi", METHOD_TR.get(i.method, i.method) + (f", {i.cores} damarlı" if i.cores else "")),
        ("Ortam", f"toprak {i.ground_c:g} °C, {i.soil_resistivity:g} K·m/W, "
                  + ("kanal içinde" if i.buried_in_duct else "doğrudan gömülü") if i.method == "D"
                  else f"hava {i.ambient_c:g} °C"),
        ("Gruplama", f"{i.circuits} devre"),
        ("Gerilim düşümü sınırı", f"%{i.vdrop_limit_pct:g} (önceki düşüm %{i.upstream_vdrop_pct:g})"),
        ("Koruma", DEVICE_TR[i.device] + (f", In = {i.device_in_a:g} A" if i.device_in_a else "")
                   + (f", eğri {i.mcb_curve}" if i.device == "MCB" else "")),
        ("Kısa devre", "girilmedi" if i.ik_ka is None else f"Ik = {i.ik_ka:g} kA, t = {i.clearing_time_s:g} s"),
    ], st))
    story += [Paragraph("Sonuç", st["h1"]), Paragraph(_esc(result.summary_tr), st["base"]),
              Paragraph(_esc(f"Veri güveni: {result.confidence}"), st["h2"])]
    for a in result.assumptions:
        story.append(Paragraph("• Varsayım: " + _esc(a), st["warn"]))
    for e in result.suitability:
        story.append(Paragraph("• Uygun değil: " + _esc(e), st["warn"]))
    if result.sensitivity:
        story.append(Paragraph("Duyarlılık (koşullar kötüleşirse)", st["h2"]))
        story.append(_table([["Senaryo", "Durum", "Ayrıntı"]]
                            + [[sc.name, sc.status.value, sc.detail] for sc in result.sensitivity],
                            st, col_widths=[4.5 * cm, 2.4 * cm, 10.7 * cm]))
        story.append(Paragraph(_esc("SINIRDA: " + (f"dayanıklı seçim {result.robust_section:g} mm²"
                                                   if result.robust_section else "dayanıklı kesit bulunamadı")
                                    if result.marginal else "Önerilen kesit bu kötüleşmelerde de geçiyor."), st["base"]))
    for w in result.warnings:
        story.append(Paragraph("• " + _esc(w), st["warn"]))
    rec = result.recommended
    if rec is not None:
        story.append(Paragraph(f"Önerilen kesit {rec.section_mm2:g} mm² — kontroller", st["h2"]))
        story.append(_table([["Kontrol", "Durum", "Ayrıntı"]] + [[c.name, c.status.value, c.detail] for c in rec.checks],
                            st, col_widths=[4 * cm, 2.6 * cm, 11 * cm]))
        story.append(Paragraph("Düzeltme katsayıları", st["h2"]))
        story.append(_table([["Katsayı", "Değer", "Kaynak / not"]]
                            + [[k, _n(v.value, 3), v.note] for k, v in rec.factors.items()],
                            st, col_widths=[4 * cm, 2 * cm, 11.6 * cm]))
    story.append(Paragraph("Tüm kesitler", st["h1"]))
    rows = [["Kesit mm²", "Durum", "I'z A", "ΔU %", "Toplam %", "Kayıp W", "Neden (zorunlu kontroller)"]]
    for e in result.evaluations:
        rows.append([f"{e.section_mm2:g}", e.status.value, _n(e.iz_corrected_a, 1), _n(e.vdrop_pct),
                     _n(e.vdrop_total_pct), _n(e.power_loss_w, 0), "; ".join(e.reasons) or "—"])
    story.append(_table(rows, st, col_widths=[1.6 * cm, 1.9 * cm, 1.5 * cm, 1.4 * cm, 1.6 * cm, 1.5 * cm, 8.1 * cm]))
    story.append(Paragraph("Kaynak tablolar", st["h1"]))
    srows = [["Tablo", "Başlık", "Kaynak", "Durum"]]
    for m in tables.all_meta():
        srows.append([m["standard_ref"] or m["table_id"], m["title_tr"],
                      f"{m['source_name'] or ''} {m['source_url']} (erişim {m['accessed']})", m["status"]])
    story.append(_table(srows, st, col_widths=[3.2 * cm, 4.5 * cm, 7.4 * cm, 2.5 * cm]))
    story.append(Spacer(1, 6))

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(FONT, 7)
        canvas.drawString(1.5 * cm, 1 * cm, f"{SOFTWARE_NAME} {SOFTWARE_VERSION} · {now:%d.%m.%Y %H:%M} · "
                                            "Hat hesabı ön boyutlandırmadır; tablolar doğrulanmalıdır")
        canvas.drawRightString(A4[0] - 1.5 * cm, 1 * cm, f"Sayfa {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.6 * cm, title=title, author=SOFTWARE_NAME)
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return path
