"""Excel raporu (openpyxl) — Faz 6. Qt içe aktarmaz; ``DatabaseWorker`` içinde de çalışabilir.

Sayfalar:
* **Özet**: filtre, sayılar, ortalama / std / en küçük / en büyük çap (yalnız mm değerleri), kalite durumu
  sayıları, uyarılar (ör. doğrulanmamış kalibrasyonla alınmış değerler TAHMİNİ).
* **Ölçümler**: her kayıt bir satır (sayılar sayı hücresi; boş = ölçülmedi, 0 yazılmaz).
* **Kalite**: kayıtlardaki kalite kararı tabloları (büyüklük, ölçülen, sınır, durum, kaynak).
* **Kalınlık**: uç kesit analizlerindeki damar yalıtımı ve dış kılıf kalınlıkları.
* **Referanslar**: kumpas / mikrometre referans ölçümleri.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from database.repository import HistoryFilter, MeasurementRepository, stats

QC_TR = {"PASS": "GEÇ", "WARNING": "UYARI", "FAIL": "KAL", "UNVERIFIED": "DOĞRULANMADI"}
QC_FILL = {"PASS": "C6EFCE", "WARNING": "FFEB9C", "FAIL": "FFC7CE", "UNVERIFIED": "E7E6E6"}
VIEW_TR = {"SIDE": "Yan", "ROUND": "Uç kesit"}

MEAS_COLS = (("id", "No", 7), ("time", "Zaman", 20), ("sample_code", "Numune", 16), ("session_name", "Oturum", 12),
             ("view", "Görünüş", 10), ("status", "Durum", 16), ("diameter_px", "Çap (px)", 10),
             ("diameter_mm", "Çap (mm)", 10), ("u_mm", "U (mm, k=2)", 11), ("mm_status", "mm durumu", 16),
             ("scale_id", "Kalibrasyon", 22), ("qc_status", "Kalite", 14), ("expected_id", "Beklenen", 16),
             ("best_catalog_id", "En iyi katalog", 18), ("image_path", "Görüntü", 40))


def _header(ws, cols, row: int = 1) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill

    for j, (_k, title, width) in enumerate(cols, 1):
        c = ws.cell(row=row, column=j, value=title)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DCE6F1")
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[c.column_letter].width = width
    ws.freeze_panes = ws.cell(row=row + 1, column=1)


def _num_fmt(ws, col: int, first: int, last: int, fmt: str) -> None:
    for r in range(first, last + 1):
        ws.cell(row=r, column=col).number_format = fmt


def build_excel_report(repo: MeasurementRepository, path: str | Path, flt: HistoryFilter = HistoryFilter(),
                       title: str = "Ölçüm raporu", operator: str = "", software_version: str = "") -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    rows = repo.history(flt, with_data=True)
    st = stats(rows)
    wb = Workbook()
    ws = wb.active
    ws.title = "Özet"
    now = _dt.datetime.now().isoformat(timespec="seconds")
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=14)
    info: list[tuple[str, Any]] = [
        ("Oluşturma", now), ("Yazılım", software_version or "—"), ("Hazırlayan", operator or "—"),
        ("Filtre: numune", next((r.sample_code for r in rows), "—") if flt.sample_id is not None else "tümü"),
        ("Filtre: tarih", f"{flt.since or '—'} … {flt.until or '—'}"),
        ("Filtre: görünüş", VIEW_TR.get(flt.view or "", "tümü")),
        ("Filtre: kalite", QC_TR.get(flt.qc_status or "", "tümü")),
        ("Ölçüm sayısı", st.n), ("mm değeri olan", st.n_mm),
        ("Ortalama çap (mm)", st.mean_mm), ("Standart sapma (mm)", st.std_mm),
        ("En küçük (mm)", st.min_mm), ("En büyük (mm)", st.max_mm)]
    for k, v in sorted(st.by_qc.items()):
        info.append((f"Kalite: {QC_TR.get(k, 'kayıtlı değil' if k == 'YOK' else k)}", v))
    for i, (k, v) in enumerate(info, 3):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        c = ws.cell(row=i, column=2, value=v)
        if isinstance(v, float):
            c.number_format = "0.0000"
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 40
    r0 = len(info) + 4
    notes = []
    est = sum(1 for r in rows if r.diameter_mm is not None and r.mm_status not in (None, "OK"))
    if est:
        notes.append(f"{est} ölçümün mm değeri doğrulanmış kalibrasyon olmadan alındı (TAHMİNİ).")
    if any(r.qc_status is None for r in rows):
        notes.append("Kalite durumu boş olan kayıtlar: ürün seçilmeden veya v0.22'den önce kaydedilmiş.")
    notes.append("Boş hücre = ölçülmedi / hesaplanmadı; 0 yazılmaz. Sentetik veya simülasyon verisi gerçek "
                 "doğruluk değildir.")
    for i, n in enumerate(notes):
        ws.cell(row=r0 + i, column=1, value="Not: " + n)

    # --- ölçümler
    wm = wb.create_sheet("Ölçümler")
    _header(wm, MEAS_COLS)
    for i, r in enumerate(rows, 2):
        d = r.as_dict()
        for j, (k, _t, _w) in enumerate(MEAS_COLS, 1):
            v = d.get(k)
            if k == "view":
                v = VIEW_TR.get(v or "", v)
            if k == "qc_status":
                v = QC_TR.get(v or "", v)
            c = wm.cell(row=i, column=j, value=v)
            if k == "qc_status" and r.qc_status in QC_FILL:
                c.fill = PatternFill("solid", fgColor=QC_FILL[r.qc_status])
    n = len(rows) + 1
    for k, fmt in (("diameter_px", "0.00"), ("diameter_mm", "0.0000"), ("u_mm", "0.0000")):
        _num_fmt(wm, [c[0] for c in MEAS_COLS].index(k) + 1, 2, n, fmt)
    wm.auto_filter.ref = f"A1:{wm.cell(row=max(n, 1), column=len(MEAS_COLS)).coordinate}"

    # --- kalite
    QCOLS = (("id", "Ölçüm", 8), ("overall", "Genel karar", 14), ("label", "Büyüklük", 26), ("value", "Ölçülen", 11),
             ("unit", "Birim", 7), ("U", "U (k=2)", 10), ("lower", "Alt sınır", 10), ("upper", "Üst sınır", 10),
             ("status", "Durum", 14), ("required", "Zorunlu", 9), ("source", "Sınırın kaynağı", 50),
             ("reasons", "Nedenler", 60))
    wq = wb.create_sheet("Kalite")
    _header(wq, QCOLS)
    i = 2
    for r in rows:
        res = (r.data or {}).get("result") or {}
        qc = (res.get("conformity") or {}).get("qc")
        if not qc:
            continue
        for ch in qc.get("checks") or []:
            vals = (r.id, QC_TR.get(qc.get("overall"), qc.get("overall")), ch.get("label_tr"), ch.get("value"),
                    ch.get("unit"), ch.get("expanded_uncertainty"), ch.get("lower"), ch.get("upper"),
                    QC_TR.get(ch.get("status"), ch.get("status")), "evet" if ch.get("required") else "bilgi",
                    ch.get("source"), " | ".join(ch.get("reasons") or []))
            for j, v in enumerate(vals, 1):
                c = wq.cell(row=i, column=j, value=v)
                if j == 9 and ch.get("status") in QC_FILL:
                    c.fill = PatternFill("solid", fgColor=QC_FILL[ch["status"]])
            i += 1
    for col in (4, 6, 7, 8):
        _num_fmt(wq, col, 2, i - 1, "0.0000")

    # --- kalınlık
    TCOLS = (("id", "Ölçüm", 8), ("part", "Katman", 22), ("t_min", "En ince", 10), ("U", "U en ince (k=2)", 12),
             ("t_mean", "Ortalama", 10), ("t_max", "En kalın", 10), ("unit", "Birim", 7),
             ("conc", "Eş merkezlilik", 13), ("n_ok", "Geçerli ışın", 11), ("cal", "Kalibrasyon", 22))
    wt = wb.create_sheet("Kalınlık")
    _header(wt, TCOLS)
    i = 2

    def put(mid, part, t):
        nonlocal i
        mm = t.get("mm") or {}
        use_mm = mm.get("t_min_mm") is not None
        vals = (mid, part, mm.get("t_min_mm") if use_mm else t.get("t_min_px"), mm.get("t_min_U_mm") if use_mm else None,
                mm.get("t_mean_mm") if use_mm else t.get("t_mean_px"),
                mm.get("t_max_mm") if use_mm else t.get("t_max_px"), "mm" if use_mm else "px",
                t.get("concentricity"), t.get("n_ok"), mm.get("calibration_id"))
        for j, v in enumerate(vals, 1):
            wt.cell(row=i, column=j, value=v)
        i += 1

    for r in rows:
        sec = (((r.data or {}).get("result") or {}).get("analyses") or {}).get("section") or {}
        for core in sec.get("cores") or []:
            if core.get("insulation"):
                put(r.id, f"Damar {core.get('index')} yalıtımı", core["insulation"])
        if sec.get("sheath"):
            put(r.id, "Dış kılıf", sec["sheath"])
    for col in (3, 4, 5, 6):
        _num_fmt(wt, col, 2, i - 1, "0.0000")
    _num_fmt(wt, 8, 2, i - 1, "0.000")

    # --- referanslar
    RCOLS = (("sample_code", "Numune", 16), ("quantity", "Nicelik", 14), ("value", "Değer", 10),
             ("instrument", "Alet", 18), ("resolution", "Çözünürlük", 11), ("repeat", "Tekrar", 8),
             ("operator", "Ölçen", 14), ("core_index", "Damar", 7), ("time", "Zaman", 20))
    wr = wb.create_sheet("Referanslar")
    _header(wr, RCOLS)
    refs = repo.references(flt.sample_id)
    for i, ref in enumerate(refs, 2):
        for j, (k, _t, _w) in enumerate(RCOLS, 1):
            wr.cell(row=i, column=j, value=ref.get(k))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path
