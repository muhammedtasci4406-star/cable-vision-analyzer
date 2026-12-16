"""Ölçüm raporu (PDF, ReportLab + DejaVu Sans; Türkçe karakterler için gömülü yazı tipi).

Rapor, çalışma alanı veritabanına (``workspace.project_db``) kaydedilmiş ölçümlerden üretilir:
her ölçüm için görüntü, çap (px / mm ± U), durum kodları, katalog sonucu, yakalanan karede
yapılmış analizler (sargı, uç kesit, kılıf baskısı) ve uyarılar. Numunenin referans ölçümleri
varsa özet ve sapma da eklenir.

Kurallar (şartname): ölçülmeyen değer "—" yazılır, asla 0 değil; doğrulanmış kalibrasyonu olmayan
mm değeri TAHMİNİ olarak işaretlenir; katalog/sınıf skorları olasılık değildir.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Iterable

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak
from reportlab.platypus import Paragraph as _RLParagraph
from reportlab.platypus import SimpleDocTemplate, Spacer, Table, TableStyle

from core.i18n import translate_phrases

_LANG = "tr"     # v0.17: build_measurement_report(lang="en") süresince "en"


def _L(text: str) -> str:
    return translate_phrases(text, _LANG) if isinstance(text, str) else text


def Paragraph(text, style, *a, **k):  # noqa: N802 (ReportLab adıyla uyumlu)
    return _RLParagraph(_L(text), style, *a, **k)

from config import SOFTWARE_NAME, SOFTWARE_VERSION
from measurement.catalog_check import CatalogMatchStatus, ExpectedCheckStatus

FONT_DIR = Path(__file__).resolve().parent / "fonts"
_SYSTEM_FONT_DIRS = (Path("/usr/share/fonts/truetype/dejavu"), Path("C:/Windows/Fonts"))
FONT, FONT_BOLD = "DejaVuSans", "DejaVuSans-Bold"

DISCLAIMER = ("Bu rapor yazılımın ürettiği sonuçları içerir. Sistem henüz fiziksel referanslarla doğrulanmamıştır "
              "(Faz 2 kalibrasyonu yapılmadı). Doğrulanmış kalibrasyonu olmayan mm değerleri TAHMİNİDİR. "
              "Katalog tutarlılık skorları ve sınıf skorları olasılık değildir. Ölçülmeyen değerler “—” ile "
              "gösterilir. Baskıdan okunan bilgiler okunan metindir, ölçüm değildir.")

VIEW_TR = {"ROUND": "Kesit / yuvarlak", "SIDE": "Yan görünüş"}


def _enum_tr(enum_cls, v: str | None) -> str:
    if not v:
        return "—"
    try:
        return enum_cls(v).message_tr
    except ValueError:
        return str(v)


ANALYSIS_TR = {"section": "Uç kesit analizi", "print": "Kılıf baskısı (OCR)", "winding": "Sargı analizi",
               "defects": "Dış yüzey kusur adayları"}


class ReportError(Exception):
    def __init__(self, message_tr: str):
        super().__init__(message_tr)
        self.message_tr = message_tr


def _find_font(name: str) -> Path | None:
    for d in (FONT_DIR, *_SYSTEM_FONT_DIRS):
        p = d / name
        if p.is_file():
            return p
    return None


def register_fonts() -> None:
    if FONT in pdfmetrics.getRegisteredFontNames():
        return
    reg, bold = _find_font("DejaVuSans.ttf"), _find_font("DejaVuSans-Bold.ttf")
    if reg is None:
        raise ReportError(f"DejaVuSans.ttf bulunamadı ({FONT_DIR}); Türkçe karakterli PDF üretilemez.")
    pdfmetrics.registerFont(TTFont(FONT, str(reg)))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(bold or reg)))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT_BOLD, italic=FONT, boldItalic=FONT_BOLD)


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle("base", fontName=FONT, fontSize=9, leading=12, alignment=TA_LEFT)
    return {
        "base": base,
        "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#555555")),
        "title": ParagraphStyle("title", parent=base, fontName=FONT_BOLD, fontSize=15, leading=19, spaceAfter=4),
        "h1": ParagraphStyle("h1", parent=base, fontName=FONT_BOLD, fontSize=12, leading=15, spaceBefore=8,
                             spaceAfter=4, textColor=colors.HexColor("#1f3a5f")),
        "h2": ParagraphStyle("h2", parent=base, fontName=FONT_BOLD, fontSize=10, leading=13, spaceBefore=6,
                             spaceAfter=2),
        "warn": ParagraphStyle("warn", parent=base, textColor=colors.HexColor("#8a4b00")),
        "box": ParagraphStyle("box", parent=base, fontSize=8, leading=10.5, backColor=colors.HexColor("#fff6e0"),
                              borderColor=colors.HexColor("#e0b050"), borderWidth=0.5, borderPadding=5,
                              spaceBefore=4, spaceAfter=8),
    }


def _esc(s: Any) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _num(v: Any, nd: int = 3) -> str:
    if v is None or v == "":
        return "—"
    try:
        return f"{float(v):.{nd}f}".replace(".", ",")
    except (TypeError, ValueError):
        return str(v)


def _status_tr(v: str | None) -> str:
    if not v:
        return "—"
    from core.status import MeasurementStatus

    try:
        return MeasurementStatus(v).message_tr
    except ValueError:
        return str(v)


def _table(rows: list[list[Any]], st: dict, col_widths=None, header: bool = True) -> Table:
    data = [[c if isinstance(c, _RLParagraph) else _RLParagraph(_esc(_L(c)), st["base"]) for c in r] for r in rows]
    t = Table(data, colWidths=col_widths, hAlign="LEFT", repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b0b0")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5"))]
    t.setStyle(TableStyle(style))
    return t


def _kv(pairs: list[tuple[str, Any]], st: dict) -> Table:
    return _table([[k, v] for k, v in pairs], st, col_widths=[5 * cm, 12 * cm], header=False)


def _image(path: str | None, max_w: float, max_h: float):
    if not path or not Path(path).is_file():
        return None
    try:
        w, h = ImageReader(path).getSize()
    except Exception:
        return None
    f = min(max_w / w, max_h / h)
    return Image(path, width=w * f, height=h * f)


def _mm_cell(row: dict) -> str:
    mm = row.get("diameter_mm")
    if mm is None:
        return "— (ölçek yok)"
    u = row.get("u_mm")
    s = _num(mm) + (f" ± {_num(u)} (U, k=2)" if u is not None else " (belirsizlik hesaplanmadı)")
    if row.get("mm_status") != "OK":
        s += "  TAHMİNİ"
    return s


def _quality_text(res: dict) -> str:
    q = res.get("capture_quality") or {}
    avg = res.get("frame_average") or {}
    if not q:
        return "— (kaydedilmedi)"
    s = q.get("level", "—")
    if q.get("edge_width_px") is not None:
        s += f", kenar genişliği ≈ {_num(q['edge_width_px'], 1)} px"
    s += f", parlaklık {_num(q.get('mean_level'), 0)}"
    if avg.get("n_requested", 1) > 1:
        s += f", {avg.get('n_used')}/{avg.get('n_requested')} kare ortalaması"
    for w in q.get("warnings") or []:
        s += f" · {w}"
    return s


THICK_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f")


def _thickness_chart(sec: dict, st: dict):
    """Faz 6: uç kesit kalınlık profilleri (damar yalıtımları + dış kılıf), açıya göre. Veri yoksa None."""
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, String

    series, names = [], []
    unit = "mm"
    parts = [(f"Damar {c.get('index')}", c.get("insulation")) for c in sec.get("cores") or []]
    parts.append(("Dış kılıf", sec.get("sheath")))
    any_px = False
    for name, t in parts:
        if not t or not t.get("angles_deg"):
            continue
        prof = (t.get("mm") or {}).get("profile_mm")
        if prof is None:
            prof, any_px = t.get("thickness_px"), True
        pts = [(a, v) for a, v in zip(t["angles_deg"], prof or []) if v is not None]
        if len(pts) >= 10:
            series.append(pts)
            names.append(name)
    if not series:
        return None
    if any_px:
        unit = "px (ölçek yok)"
    d = Drawing(17 * cm, 6.2 * cm)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 1.3 * cm, 0.9 * cm, 11.5 * cm, 4.8 * cm
    lp.data = series
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax = 0, 360
    lp.xValueAxis.valueSteps = [0, 60, 120, 180, 240, 300, 360]
    lp.xValueAxis.labels.fontName = lp.yValueAxis.labels.fontName = st["small"].fontName
    lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
    for i in range(len(series)):
        lp.lines[i].strokeColor = colors.HexColor(THICK_COLORS[i % len(THICK_COLORS)])
        lp.lines[i].strokeWidth = 0.8
    d.add(lp)
    d.add(String(1.3 * cm, 5.85 * cm, f"Kalınlık profili ({unit}) — açı (°)", fontName=st["small"].fontName,
                 fontSize=8))
    lg = Legend()
    lg.x, lg.y = 13.3 * cm, 5.2 * cm
    lg.fontName, lg.fontSize = st["small"].fontName, 7
    lg.colorNamePairs = [(colors.HexColor(THICK_COLORS[i % len(THICK_COLORS)]), n) for i, n in enumerate(names)]
    d.add(lg)
    return d


def _thickness_table(sec: dict, st: dict):
    rows = [["Katman", "En ince", "U en ince (k=2)", "Ortalama", "En kalın", "Eş merkezlilik"]]
    parts = [(f"Damar {c.get('index')} yalıtımı", c.get("insulation")) for c in sec.get("cores") or []]
    parts.append(("Dış kılıf", sec.get("sheath")))
    for name, t in parts:
        if not t:
            continue
        mm = t.get("mm") or {}
        if mm.get("t_min_mm") is not None:
            rows.append([name, f"{_num(mm['t_min_mm'])} mm", _num(mm.get("t_min_U_mm")), _num(mm.get("t_mean_mm")),
                         _num(mm.get("t_max_mm")), _num(t.get("concentricity"), 3)])
        else:
            rows.append([name, f"{_num(t.get('t_min_px'), 2)} px", "—", _num(t.get("t_mean_px"), 2),
                         _num(t.get("t_max_px"), 2), _num(t.get("concentricity"), 3)])
    if len(rows) == 1:
        return None
    return _table(rows, st, [4 * cm, 2.6 * cm, 2.8 * cm, 2.4 * cm, 2.4 * cm, 2.6 * cm])


def _qc_story(qc: dict, st: dict) -> list:
    """Faz 5: kalite kararı (GEÇ / UYARI / KAL / DOĞRULANMADI) ve büyüklük tablosu."""
    out = [Paragraph(f"Kalite kararı: {_esc(qc.get('overall_tr') or qc.get('overall'))}", st["h2"])]
    gate = qc.get("gate") or {}
    if gate:
        out.append(Paragraph("Kalibrasyon: " + _esc(gate.get("calibration_id") or "yok") + (
            " (doğrulanmış)" if gate.get("validated") else " (DOĞRULANMAMIŞ: GEÇ verilmez)"), st["small"]))
    rows = [["Büyüklük", "Ölçülen", "Sınır", "Durum", "Kaynak"]]
    for c in qc.get("checks") or []:
        val = "—" if c.get("value") is None else f"{_num(c['value'])} {c.get('unit') or ''}" + (
            f" ± {_num(c['expanded_uncertainty'])}" if c.get("expanded_uncertainty") is not None else "")
        lo, hi = c.get("lower"), c.get("upper")
        lim = "—" if lo is None and hi is None else f"{_num(lo) if lo is not None else '—'} … {_num(hi) if hi is not None else '—'}"
        rows.append([c.get("label_tr") or c.get("key"), val, lim,
                     (c.get("status_tr") or "") + ("" if c.get("required", True) else " (bilgi)"),
                     Paragraph(_esc((c.get("source") or "—")[:160]), st["small"])])
    out.append(_table(rows, st, [4.2 * cm, 3.4 * cm, 2.8 * cm, 2.8 * cm, 4.2 * cm]))
    for r in qc.get("reasons") or []:
        out.append(Paragraph("• " + _esc(r), st["small"]))
    return out


def _measurement_story(db, m: dict, st: dict) -> list:
    data = json.loads(m.get("data") or "{}")
    res = data.get("result") or {}
    cc = data.get("catalog_check") or {}
    story: list = [Paragraph(f"Ölçüm {m['id']}", st["h1"])]

    sess = db.session(m["session_id"]) or {}
    story.append(_kv([
        ("Numune / oturum", f"{m.get('sample_code') or '—'} / {m.get('session_name') or sess.get('name') or '—'}"),
        ("Zaman", (m.get("time") or "—").replace("T", " ")),
        ("Kamera", sess.get("camera") or "—"),
        ("Görünüş", VIEW_TR.get(m.get("view"), m.get("view") or "—")),
        ("Görüntü dosyası", Path(m["image_path"]).name if m.get("image_path") else "— (kaydedilmedi)"),
    ], st))

    img = _image(m.get("image_path"), 17 * cm, 9 * cm)
    if img is not None:
        story += [Spacer(1, 4), img]

    # --- çap
    story.append(Paragraph("Çap ölçümü", st["h2"]))
    stats = res.get("stats_px") or {}
    inner_mm = m.get("inner_mm")
    story.append(_kv([
        ("Durum", _status_tr(m.get("status"))),
        ("Dış çap (px)", _num(m.get("diameter_px"), 1) + (f"  (std {_num(stats.get('std'), 2)} px, n={stats.get('n')})"
                                                          if stats.get("std") is not None else "")),
        ("Dış çap (mm)", _mm_cell(m)),
        ("mm durumu", _status_tr(m.get("mm_status"))),
        ("İç çap (mm)", _num(inner_mm) if inner_mm is not None else
         ("— (" + (_num(m.get("inner_px"), 1) + " px)" if m.get("inner_px") is not None else "ölçülmedi)"))),
        ("Ölçek kimliği", m.get("scale_id") or "— (ölçek yok)"),
        ("Kontrast / dairesellik", f"{_num(res.get('contrast'), 1)} / {_num(res.get('circularity'), 3)}"),
        ("Görüntü kalitesi", _quality_text(res)),
    ], st))
    notes = ((res.get("diameter_mm") or {}).get("notes") or [])
    for n in notes:
        story.append(Paragraph("Not: " + _esc(n), st["small"]))

    # --- v0.17: iki yönlü ölçüm ve üretim kararı
    td = res.get("two_direction")
    if td:
        nd = 3 if td.get("unit") == "mm" else 1
        story.append(Paragraph("İki yönlü ölçüm (0° / 90°)", st["h2"]))
        story.append(_kv([
            ("0° / 90°", f"{_num(td.get('d0'), nd)} / {_num(td.get('d90'), nd)} {td.get('unit')}"),
            ("Ortalama", f"{_num(td.get('mean'), nd)} {td.get('unit')}"
                         + (f" ± {_num(td.get('expanded_uncertainty'), nd)}" if td.get("expanded_uncertainty")
                            is not None else "")),
            ("Ovalite", f"%{_num(td.get('ovality_pct'), 2)}"),
        ], st))
    prod = res.get("production")
    if prod:
        spec = prod.get("spec") or {}
        story.append(Paragraph("Üretim kararı", st["h2"]))
        story.append(_kv([
            ("Kalite durumu", prod.get("qc_status_tr") or "—"),
            ("Ölçüm kararı", prod.get("verdict_tr") or prod.get("verdict") or "—"),
            ("Sınır", f"{_num(spec.get('lower_mm'))} – {_num(spec.get('upper_mm'))} mm "
                      f"{('(' + spec['label'] + ')') if spec.get('label') else ''}" if spec else "—"),
        ], st))
        for r in prod.get("qc_reasons") or []:
            story.append(Paragraph("Neden: " + _esc(r), st["small"]))
    qc = (res.get("conformity") or {}).get("qc")
    if qc:
        story += _qc_story(qc, st)
    if res.get("operator"):
        story.append(Paragraph("Ölçen: " + _esc(res["operator"]), st["small"]))

    # --- katalog
    story.append(Paragraph("Katalog karşılaştırması", st["h2"]))
    if not cc:
        story.append(Paragraph("Katalog karşılaştırması yapılmadı.", st["base"]))
    else:
        story.append(_kv([
            ("Sonuç", _enum_tr(CatalogMatchStatus, cc.get("match_status"))),
            ("Beklenen tip", f"{cc.get('expected_id') or '—'} → "
                             f"{_enum_tr(ExpectedCheckStatus, cc.get('expected_status'))}"),
            ("Ölçüm aralığı (mm)", " – ".join(_num(v) for v in cc["interval_mm"]) if cc.get("interval_mm") else "—"),
        ], st))
        est = cc.get("cable_estimate") or {}
        if est:                                     # v0.28: tahmini kablo
            rows_e = est.get("rows") or []
            best = rows_e[0] if rows_e else {}
            from measurement.cable_estimate import EstimateStatus
            story.append(_kv([
                ("Tahmini kablo", (best.get("title") or "—") + (f"  (+{est.get('n_types', 1) - 1} olası tip)"
                                                                 if (est.get("n_types") or 0) > 1 else "")),
                ("Tahmin durumu", _enum_tr(EstimateStatus, est.get("status"))),
                ("Üretici / kaynak", (", ".join(best.get("manufacturers") or []) or "—") + " · "
                 + (best.get("source") or "—")[:120]),
            ], st))
        cands = cc.get("candidates") or []
        if cands:
            rows = [["Kayıt", "Aile", "Katalog aralığı (mm)", "Nominalden sapma (mm)", "Tutarlılık skoru*"]]
            for c in cands[:8]:
                rng = c.get("range_mm") or [None, None]
                rows.append([c.get("designation") or c.get("id"), c.get("family") or "—",
                             f"{_num(rng[0], 2)} – {_num(rng[1], 2)}", _num(c.get("deviation_from_nominal_mm")),
                             _num(c.get("score"), 2)])
            story += [Spacer(1, 3), _table(rows, st, [5 * cm, 2.3 * cm, 3.6 * cm, 3.4 * cm, 2.7 * cm]),
                      Paragraph("* Ölçülen çapın katalog aralığıyla tutarlılığı; olasılık değildir.", st["small"])]
        for n in cc.get("notes") or []:
            story.append(Paragraph("Not: " + _esc(n), st["small"]))

    # --- analizler
    analyses = res.get("analyses") or {}
    for kind in ("section", "print", "winding", "defects"):
        a = analyses.get(kind)
        if not a:
            continue
        block = [Paragraph(ANALYSIS_TR[kind], st["h2"])]
        summary = a.get("summary_tr") or json.dumps({k: v for k, v in a.items() if k not in ("overlay_path",)},
                                                    ensure_ascii=False, default=str)[:1500]
        for line in str(summary).split("\n"):
            block.append(Paragraph(_esc(line), st["base"]))
        for w in a.get("warnings") or []:
            block.append(Paragraph("Uyarı: " + _esc(w), st["warn"]))
        if kind == "section":
            tt = _thickness_table(a, st)
            if tt is not None:
                block += [Spacer(1, 3), tt]
            ch = _thickness_chart(a, st)
            if ch is not None:
                block += [Spacer(1, 3), ch]
        ov = _image(a.get("overlay_path"), 12 * cm, 6.5 * cm)
        if ov is not None:
            block += [Spacer(1, 3), ov]
        story.append(KeepTogether(block))

    warns = res.get("warnings") or []
    if warns:
        story.append(Paragraph("Uyarılar", st["h2"]))
        story += [Paragraph("• " + _esc(w), st["warn"]) for w in warns]
    return story


def _sample_story(db, sample_id: int, st: dict) -> list:
    refs = db.references(sample_id)
    summ = db.sample_summary(sample_id)
    s = db.sample(sample_id) or {}
    story = [Paragraph(f"Numune özeti: {_esc(s.get('code', ''))}", st["h1"]),
             _kv([("Katalog kaydı", s.get("catalog_id") or "—"), ("Aile / üretici",
                  f"{s.get('family') or '—'} / {s.get('manufacturer') or '—'}"),
                  ("Ölçüm sayısı (mm olan)", f"{summ['n_measurements']} ({summ['n_mm']})"),
                  ("Ortalama dış çap (mm)", _num(summ.get("mean_mm"))),
                  ("Standart sapma (mm)", _num(summ.get("std_mm"))),
                  ("Referans ortalaması (mm)", _num(summ.get("ref_mean_mm"))),
                  ("Sapma: ölçüm − referans (mm)", _num(summ.get("bias_mm")))], st)]
    if refs:
        rows = [["Büyüklük", "Değer", "Cihaz", "Çözünürlük", "Tekrar"]]
        rows += [[r["quantity"], _num(r["value"]), r.get("instrument") or "—", _num(r.get("resolution")),
                  r.get("repeat") or "—"] for r in refs]
        story += [Spacer(1, 4), Paragraph("Referans ölçümler", st["h2"]),
                  _table(rows, st, [3.5 * cm, 2.5 * cm, 5 * cm, 2.5 * cm, 2 * cm])]
    else:
        story.append(Paragraph("Bu numune için referans (kumpas/mikrometre) ölçümü girilmemiş; sapma "
                               "hesaplanamaz.", st["small"]))
    return story


def build_measurement_report(db, measurement_ids: Iterable[int], path: str | Path, title: str | None = None,
                             operator: str = "", branding=None, branding_path: str | Path | None = None,
                             lang: str = "tr") -> Path:
    """Seçili ölçümlerden PDF rapor üretir ve dosya yolunu döndürür.

    ``branding`` (v0.17, ``reports.branding.Branding``): ayarlıysa firma başlığı, rapor numarası, QR kod ve
    imza alanı eklenir; ``branding_path`` verilirse rapor sayacı oraya yazılır. ``lang="en"``: sabit başlık ve
    etiketler İngilizce (analiz özetleri gibi üretilen metinler Türkçe kalır)."""
    global _LANG
    _LANG = "en" if lang == "en" else "tr"
    try:
        return _build(db, measurement_ids, path, title, operator, branding, branding_path)
    finally:
        _LANG = "tr"


def _build(db, measurement_ids, path, title, operator, branding, branding_path) -> Path:
    register_fonts()
    st = _styles()
    ids = list(dict.fromkeys(int(i) for i in measurement_ids))
    by_id = {m["id"]: m for m in db.measurements()}
    rows = [by_id[i] for i in ids if i in by_id]
    if not rows:
        raise ReportError("Raporlanacak ölçüm yok.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = _dt.datetime.now()

    story: list = []
    report_no = None
    if branding is not None and branding.configured:
        from reports.branding import content_digest, header_flowables
        report_no = branding.next_report_no(branding_path)
        digest = content_digest([[m["id"], m.get("time"), m.get("diameter_mm")] for m in rows])
        story += header_flowables(branding, st, report_no, digest)
    story += [Paragraph(_esc(title or "Kablo Ölçüm Raporu"), st["title"]),
                   _kv(([("Rapor no", report_no)] if report_no else []) +
                       [("Yazılım", f"{SOFTWARE_NAME} {SOFTWARE_VERSION}"),
                        ("Rapor tarihi", now.strftime("%d.%m.%Y %H:%M")),
                        ("Ölçüm sayısı", str(len(rows))),
                        ("Hazırlayan", operator or "—")], st),
                   Paragraph(_esc(DISCLAIMER), st["box"])]

    # özet tablosu
    srows = [["No", "Numune", "Görünüş", "Dış Ø (px)", "Dış Ø (mm)", "En iyi katalog", "Beklenen"]]
    for m in rows:
        srows.append([m["id"], m.get("sample_code") or "—", VIEW_TR.get(m.get("view"), m.get("view") or "—"),
                      _num(m.get("diameter_px"), 1), _mm_cell(m), m.get("best_catalog_id") or "—",
                      _enum_tr(ExpectedCheckStatus, m.get("expected_status"))])
    story += [Paragraph("Özet", st["h1"]),
              _table(srows, st, [1.1 * cm, 2.4 * cm, 2.4 * cm, 1.9 * cm, 4.2 * cm, 3.2 * cm, 2 * cm])]
    if branding is not None and branding.configured:
        from reports.branding import signature_flowables
        story += signature_flowables(branding, st, operator)

    for m in rows:
        story += [PageBreak()] + _measurement_story(db, m, st)

    sample_ids = []
    for m in rows:
        sid = (db.session(m["session_id"]) or {}).get("sample_id")
        if sid is not None and sid not in sample_ids:
            sample_ids.append(sid)
    for sid in sample_ids:
        story += [PageBreak()] + _sample_story(db, sid, st)

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(FONT, 7)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(1.5 * cm, 1 * cm, (f"{report_no} · " if report_no else "")
                          + f"{SOFTWARE_NAME} {SOFTWARE_VERSION} · {now:%d.%m.%Y %H:%M} · "
                          + _L("Doğrulanmamış sistem: mm değerleri TAHMİNİ"))
        canvas.drawRightString(A4[0] - 1.5 * cm, 1 * cm, _L(f"Sayfa {doc.page}"))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.6 * cm, title=_L(title or "Kablo Ölçüm Raporu"),
                            author=SOFTWARE_NAME, creator=f"{SOFTWARE_NAME} {SOFTWARE_VERSION}")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return path
