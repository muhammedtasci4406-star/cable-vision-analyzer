"""Kurulum öz-denetimi (v0.25): ``CableVisionAnalyzer.exe --self-test`` / ``python main.py --self-test``.

Kurulu (PyInstaller) sürümde pakete girmesi gereken parçaların gerçekten çalıştığını sınar: veritabanı şema
geçişi (Alembic dosyaları), ölçüm kaydı (SQLAlchemy), geçmiş sorgusu, Excel ve PDF raporu, grafik paketi,
görüntü işleme ve ONNX çalışma zamanı. Geçici klasörde çalışır; kullanıcı verisine dokunmaz. Kamera açmaz.
Ölçüm DOĞRULUĞU sınamaz (yalnız kurulumun eksiksizliği).
"""

from __future__ import annotations

import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path


def _db_checks(root: Path) -> list[tuple[str, Callable[[], str]]]:
    state: dict = {}

    def migrate() -> str:
        from database.migrate import head_revision
        from workspace.project_db import ProjectDB

        db = ProjectDB(root / "oz_denetim.sqlite")
        state["db"] = db
        return f"şema {db.migration.after} (beklenen {head_revision()})" + (
            "" if db.migration.after == head_revision() else " UYUMSUZ")

    def record() -> str:
        db = state["db"]
        pid = db.ensure_default_project()
        sid = db.create_session(db.create_sample(pid, "OZ-DENETIM"))
        mid = db.add_measurement(sid, {"kind": "SIDE", "status": "OK", "diameter_px": {"value": 500.0},
                                       "diameter_mm": {"value": 10.0, "expanded_uncertainty": 0.05}})
        state["mid"] = mid
        db.close()
        return f"ölçüm #{mid} kaydedildi"

    def history() -> str:
        from database.repository import HistoryFilter, MeasurementRepository

        repo = MeasurementRepository.open(root / "oz_denetim.sqlite")
        state["repo"] = repo
        n = len(repo.history(HistoryFilter(), with_data=True))
        if n != 1:
            raise RuntimeError(f"1 kayıt beklenirdi, {n} geldi")
        return "1 kayıt okundu"

    def excel() -> str:
        from database.repository import HistoryFilter
        from reports.excel_report import build_excel_report

        p = build_excel_report(state["repo"], root / "oz_denetim.xlsx", HistoryFilter())
        state["repo"].close()
        return f"{Path(p).stat().st_size} bayt"

    def pdf() -> str:
        from reports.pdf_report import build_measurement_report
        from workspace.project_db import ProjectDB

        db = ProjectDB(root / "oz_denetim.sqlite")
        try:
            p = build_measurement_report(db, [state["mid"]], root / "oz_denetim.pdf")
        finally:
            db.close()
        return f"{Path(p).stat().st_size} bayt"

    return [("Veritabanı şema geçişi", migrate), ("Ölçüm kaydı", record), ("Geçmiş sorgusu", history),
            ("Excel raporu", excel), ("PDF raporu", pdf)]


def _lib_checks() -> list[tuple[str, Callable[[], str]]]:
    def pyqtgraph() -> str:
        import pyqtgraph as pg
        return pg.__version__

    def opencv() -> str:
        import cv2
        import numpy as np

        from image_processing.live_diameter import Roi, analyze_frame

        img = np.full((240, 320, 3), 200, np.uint8)
        cv2.circle(img, (160, 120), 50, (40, 40, 40), -1)
        r = analyze_frame(img, Roi(0, 0, 320, 240))
        return f"OpenCV {cv2.__version__}, sentetik daire durumu {getattr(r.status, 'value', r.status)}"

    def onnx() -> str:
        from core.startup_check import probe_onnxruntime

        ok, msg = probe_onnxruntime()
        if not ok:
            raise RuntimeError(msg)
        return msg

    def line_sizing() -> str:
        from line_sizing import LineInput, load_tables, size_line

        tables = load_tables()
        from line_sizing import cable_types

        res = size_line(LineInput(length_m=50, current_a=32, system="3F", vdrop_limit_pct=5.0, cable_type="NYY"),
                        tables)
        return f"{len(tables.all_meta())} kaynaklı tablo, {len(cable_types(tables))} kablo tipi, örnek NYY öneri " + (
            f"{res.recommended.section_mm2:g} mm²" if res.recommended else "yok")

    def cable_catalog() -> str:                       # v0.28: kaynaklı katalog + tahmini kablo
        from catalog.catalog_db import CatalogDB
        from core.status import MeasurementStatus
        from core.types import UNIT_MM, MeasuredValue
        from measurement.cable_estimate import estimate_cable
        from measurement.catalog_check import check_against_catalog

        db = CatalogDB()
        n, errors = db.load_seed()
        if errors:
            raise RuntimeError(f"Tohum katalog hatası: {errors[0]}")
        cat = db.match_catalog()
        db.close()
        mv = MeasuredValue(10.5, UNIT_MM, MeasurementStatus.OK, "öz-denetim", expanded_uncertainty=0.1,
                           coverage_factor=2.0, calibration_id="OZ")
        est = estimate_cable(check_against_catalog(mv, cat, max_candidates=10_000))
        if est.best is None:
            raise RuntimeError("10,5 mm için tahmini kablo bulunamadı")
        return (f"{n} kaynaklı kayıt, {len({e.family for e in cat.entries})} aile; "
                f"10,5 mm → {est.best.title} (+{est.n_types - 1} olası tip)")

    return [("Grafik (pyqtgraph)", pyqtgraph), ("Görüntü işleme", opencv), ("Hat hesabı tabloları", line_sizing),
            ("Kablo kataloğu ve tahmin", cable_catalog),
            ("ONNX çalışma zamanı", onnx)]


def run(print_fn: Callable[[str], None] = print, include_onnx: bool = True) -> int:
    """Sonuçları yazdırır; hepsi geçerse 0, aksi halde 1."""
    from config import SOFTWARE_NAME, SOFTWARE_VERSION

    print_fn(f"{SOFTWARE_NAME} {SOFTWARE_VERSION} kurulum öz-denetimi")
    fails = 0
    with tempfile.TemporaryDirectory(prefix="cva_oz_") as tmp:
        checks = _db_checks(Path(tmp)) + [c for c in _lib_checks() if include_onnx or c[0] != "ONNX çalışma zamanı"]
        for name, fn in checks:
            t0 = time.perf_counter()
            try:
                info = fn()
            except Exception as exc:          # her adımın gerçek hatası yazılır, sonraki adımlar sürer
                fails += 1
                print_fn(f"[HATA] {name}: {type(exc).__name__}: {exc}")
                print_fn(traceback.format_exc().rstrip())
                continue
            print_fn(f"[TAMAM] {name}: {info} ({1000 * (time.perf_counter() - t0):.0f} ms)")
    print_fn("SONUÇ: " + ("hepsi geçti" if not fails else f"{fails} adım başarısız"))
    return 0 if not fails else 1
