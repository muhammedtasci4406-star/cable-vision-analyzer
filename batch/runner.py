"""Toplu analiz: kayıtlı fotoğraf ve videolar üzerinde (kamera olmadan) analiz ve Excel çıktısı.

Girdi: dosya ve/veya klasör yolları. Fotoğraflar (png, jpg, bmp, tif) tek kare, videolar
(mp4, avi, mov, mkv, wmv) her ``video_step`` karede bir örneklenir. Her karede görüntü kalitesi
(kenar genişliği, parlaklık, kontrast, uyarılar) ve seçilen analizler çalışır:

* ``diameter``: canlı çap analiziyle aynı algoritma (yuvarlak nesne / yan görünüş)
* ``section``: uç kesit, damar sayısı ve çapları
* ``winding``: sargı tipi, açı, adım
* ``print``: kılıf baskısı OCR (motor kuruluysa)

Ölçek verilirse mm değerleri hesaplanır; hızlı (tek nokta) ölçek doğrulanmış kalibrasyon
olmadığından mm değerleri TAHMİNİ olarak işaretlenir. Ölçülmeyen değer boş bırakılır, 0 yazılmaz.
"""

from __future__ import annotations

import datetime as _dt
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import cv2
import numpy as np

from core.image_io import load_image
from image_processing.quality import assess_quality

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
ANALYSES = ("diameter", "section", "winding", "print")
ANALYSIS_TR = {"diameter": "Çap", "section": "Uç kesit", "winding": "Sargı", "print": "Baskı (OCR)"}


@dataclass
class BatchItem:
    source: str
    frame_index: int | None          # video için kare numarası, fotoğraf için None
    time_s: float | None
    image: np.ndarray | None
    error: str | None = None


@dataclass
class BatchRow:
    source: str
    frame_index: int | None
    time_s: float | None
    width: int | None = None
    height: int | None = None
    error: str | None = None
    results: dict[str, Any] = field(default_factory=dict)       # analiz adı -> sonuç nesnesi
    quality: dict[str, Any] = field(default_factory=dict)
    processing_ms: float = 0.0


def collect_inputs(paths: Iterable[str | os.PathLike[str]], recursive: bool = False) -> list[Path]:
    """Dosya/klasör yollarından desteklenen dosyaların sıralı listesi."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            out += sorted(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXT | VIDEO_EXT)
        elif p.is_file() and p.suffix.lower() in IMAGE_EXT | VIDEO_EXT:
            out.append(p)
    return list(dict.fromkeys(out))


def iter_frames(files: Iterable[Path], video_step: int = 30, max_frames_per_video: int | None = None
                ) -> Iterator[BatchItem]:
    for f in files:
        if f.suffix.lower() in IMAGE_EXT:
            try:
                yield BatchItem(str(f), None, None, load_image(f))
            except Exception as exc:  # bozuk / okunamayan dosya: satır hata ile yazılır
                yield BatchItem(str(f), None, None, None, f"Görüntü okunamadı: {getattr(exc, 'message_tr', exc)}")
            continue
        cap = cv2.VideoCapture(str(f))
        if not cap.isOpened():
            yield BatchItem(str(f), None, None, None, "Video açılamadı (codec desteklenmiyor olabilir)")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        idx = taken = 0
        try:
            while True:
                ok = cap.grab()
                if not ok:
                    break
                if idx % max(1, video_step) == 0:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        yield BatchItem(str(f), idx, idx / fps if fps > 0 else None, frame)
                        taken += 1
                        if max_frames_per_video and taken >= max_frames_per_video:
                            break
                idx += 1
        finally:
            cap.release()
        if taken == 0:
            yield BatchItem(str(f), None, None, None, "Videodan kare okunamadı")


def analyze_item(item: BatchItem, analyses: Iterable[str] = ("diameter",), scales: dict | None = None,
                 catalog=None, ocr_engine=None) -> BatchRow:
    """Bir kare üzerinde seçili analizler. ``scales``: {"ROUND"/"SIDE": ScaleCalibration}."""
    from image_processing.live_diameter import Roi, analyze_frame

    row = BatchRow(item.source, item.frame_index, item.time_s, error=item.error)
    if item.image is None:
        return row
    t0 = time.perf_counter()
    img = item.image
    row.height, row.width = img.shape[:2]
    scales = scales or {}
    row.quality = assess_quality(img).as_dict()
    for a in analyses:
        try:
            if a == "diameter":
                r = analyze_frame(img, Roi(0, 0, row.width, row.height))
                sc = scales.get(r.kind.value) if r.kind is not None else None
                if sc is not None:
                    r = analyze_frame(img, Roi(0, 0, row.width, row.height), scale=sc)
                row.results[a] = r
            elif a == "section":
                from cross_section.analysis import analyze_cross_section

                sc = scales.get("ROUND")
                row.results[a] = analyze_cross_section(img, mm_per_px=sc.mm_per_px if sc else None,
                                                       scale_id=sc.calibration_id if sc else None, catalog=catalog)
            elif a == "winding":
                from winding.analysis import analyze_winding

                sc = scales.get("SIDE")
                row.results[a] = analyze_winding(img, mm_per_px=sc.mm_per_px if sc else None,
                                                 scale_id=sc.calibration_id if sc else None)
            elif a == "print":
                from ocr.engine import read_print

                row.results[a] = read_print(img, catalog=catalog, engine=ocr_engine)
        except Exception as exc:  # bir analizin hatası diğerlerini durdurmaz
            row.error = ((row.error + "; ") if row.error else "") + f"{ANALYSIS_TR.get(a, a)}: {exc}"
    row.processing_ms = (time.perf_counter() - t0) * 1000
    return row


def run_batch(paths: Iterable[str | os.PathLike[str]], analyses: Iterable[str] = ("diameter",),
              scales: dict | None = None, catalog=None, video_step: int = 30, recursive: bool = False,
              max_frames_per_video: int | None = None, ocr_engine=None,
              progress: Callable[[int, str], bool | None] | None = None) -> list[BatchRow]:
    """Tüm girdileri işler. ``progress(n, kaynak)`` False dönerse iş durdurulur."""
    analyses = [a for a in analyses if a in ANALYSES]
    files = collect_inputs(paths, recursive)
    rows: list[BatchRow] = []
    for n, item in enumerate(iter_frames(files, video_step, max_frames_per_video), 1):
        rows.append(analyze_item(item, analyses, scales, catalog, ocr_engine))
        if progress is not None and progress(n, item.source) is False:
            break
    return rows


# --------------------------------------------------------------------------- Excel

def _v(mv) -> float | None:
    return None if mv is None else mv.value


def _flat(row: BatchRow) -> dict[str, Any]:
    """Bir satırın Excel sütunları (None → boş hücre)."""
    d: dict[str, Any] = {"Dosya": Path(row.source).name, "Kare": row.frame_index,
                         "Zaman (s)": None if row.time_s is None else round(row.time_s, 3),
                         "Genişlik": row.width, "Yükseklik": row.height}
    q = row.quality
    if q:
        d.update({"Kalite": q.get("level"), "Kenar genişliği (px)": q.get("edge_width_px"),
                  "Parlaklık": q.get("mean_level"), "Kontrast": q.get("contrast"),
                  "Kalite uyarıları": "; ".join(q.get("warnings") or []) or None})
    r = row.results.get("diameter")
    if r is not None:
        mm = r.diameter_mm
        d.update({"Çap durumu": r.status.message_tr, "Görünüş": r.kind.value if r.kind else None,
                  "Dış Ø (px)": _v(r.diameter_px), "Dış Ø (mm)": _v(mm),
                  "U (mm, k=2)": mm.expanded_uncertainty if mm.value is not None else None,
                  "mm durumu": mm.status.message_tr if mm is not None else None,
                  "İç Ø (px)": _v(r.inner_diameter_px), "İç Ø (mm)": _v(r.inner_diameter_mm),
                  "Ölçek": mm.calibration_id if mm.value is not None else None,
                  "Çap uyarıları": "; ".join(r.warnings) or None})
    s = row.results.get("section")
    if s is not None:
        od = s.outer_diameter
        d.update({"Damar sayısı": s.n_cores,
                  "Kesit dış Ø (px)": s.outer_diameter_px,
                  "Kesit dış Ø (mm)": od.value if od is not None and od.unit == "mm" else None,
                  "Damar renkleri": ", ".join(c.color for c in s.cores if c.color) or None,
                  "Kesit katalog adayları": "; ".join(m.designation for m in s.catalog_matches[:5]) or None,
                  "Kesit uyarıları": "; ".join(s.warnings) or None})
    w = row.results.get("winding")
    if w is not None:
        f = w.families[0] if w.families else None
        d.update({"Sargı tipi": w.label_tr,
                  "Tel açısı (°)": _v(f.angle) if f else None,
                  "Adım (eksenel)": _v(f.axial_pitch) if f else None,
                  "Adım birimi": f.axial_pitch.unit if f and f.axial_pitch.value is not None else None,
                  "Sargı uyarıları": "; ".join(w.warnings) or None})
    p = row.results.get("print")
    if p is not None:
        i = p.info
        d.update({"Baskı metni": i.raw_text or None, "Baskı aile": i.family, "Baskı yapı": i.construction,
                  "Baskı gerilim": i.voltage, "Baskı katalog": "; ".join(m.designation for m in p.matches[:5]) or None,
                  "Baskı uyarıları": "; ".join(p.warnings) or None})
    d["Hata"] = row.error
    d["Süre (ms)"] = round(row.processing_ms, 1)
    return d


def export_excel(rows: list[BatchRow], path: str | os.PathLike[str], settings: dict[str, Any] | None = None) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    from config import SOFTWARE_NAME, SOFTWARE_VERSION

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flats = [_flat(r) for r in rows]
    cols: list[str] = []
    for f in flats:
        cols += [k for k in f if k not in cols]
    wb = Workbook()
    ws = wb.active
    ws.title = "Sonuçlar"
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="E8EEF5")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    est = PatternFill("solid", fgColor="FFF6E0")
    for f in flats:
        ws.append([f.get(k) for k in cols])
        if f.get("Dış Ø (mm)") is not None and "Dış Ø (mm)" in cols:
            ws.cell(ws.max_row, cols.index("Dış Ø (mm)") + 1).fill = est
    for j, k in enumerate(cols, 1):
        width = max([len(k)] + [len(str(f[k])) for f in flats if f.get(k) is not None])
        ws.column_dimensions[get_column_letter(j)].width = min(60, max(9, width + 2))
    ws.freeze_panes = "B2"

    info = wb.create_sheet("Bilgi")
    for kv in [("Yazılım", f"{SOFTWARE_NAME} {SOFTWARE_VERSION}"),
               ("Tarih", _dt.datetime.now().strftime("%d.%m.%Y %H:%M")),
               ("Satır sayısı", len(rows)),
               *[(k, str(v)) for k, v in (settings or {}).items()],
               ("Not", "Sistem fiziksel referanslarla doğrulanmamıştır. Hızlı (tek nokta) ölçekle hesaplanan mm "
                       "değerleri TAHMİNİDİR (sarı hücreler). Boş hücre: ölçülmedi (0 değildir). Sınıf ve katalog "
                       "skorları olasılık değildir. Baskı alanları okunan metindir.")]:
        info.append(list(kv))
    info.column_dimensions["A"].width = 18
    info.column_dimensions["B"].width = 100
    for c in info["A"]:
        c.font = Font(bold=True)
    wb.save(path)
    return path
