"""CVA 1.0 Faz 7: performans ölçümü (bu bilgisayarda, SENTETİK görüntülerle).

Her iş ``n`` kez çalıştırılır; medyan ve %95'lik süre (ms) verilir. Görüntüler sentetiktir, yani süreler gerçek
kamera görüntüsündeki sürelere yakın olsa da aynı değildir; doğruluk hakkında bilgi vermez. Sonuç, çalıştığı
bilgisayarın işlemcisine bağlıdır: Windows bilgisayarında ``python -m tools.benchmark_performance`` ile yeniden
ölçülmelidir.

Bütçeler (``BUDGET_MS``) arayüzün akıcı kalması için hedeflerdir, ölçülmüş garanti değildir:
canlı kare ≤ 100 ms (≥ ~10 kare/s ölçüm), uç kesit ve sargı analizi arka plan işidir (≤ 5 s), veritabanı geçmiş
sorgusu ≤ 500 ms (1000 kayıtta).
"""

from __future__ import annotations

import os
import platform
import sqlite3
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

BUDGET_MS = {
    "canli_kare_640x480": 100.0, "canli_kare_1280x720": 100.0, "canli_kare_1920x1080": 150.0,
    "uc_kesit_analizi_1920x1080": 5000.0, "yalitim_kalinligi_360_isin": 1000.0,
    "sargi_analizi_900x360": 5000.0, "veritabani_kayit": 50.0, "gecmis_sorgusu_1000": 500.0,
    "excel_raporu_1000": 10000.0, "eski_db_gocu_1000": 10000.0,
}


@dataclass
class Timing:
    name: str
    n: int
    median_ms: float
    p95_ms: float
    budget_ms: float | None
    note: str = ""

    @property
    def within_budget(self) -> bool | None:
        return None if self.budget_ms is None else self.p95_ms <= self.budget_ms

    def as_dict(self) -> dict:
        d = asdict(self)
        d["within_budget"] = self.within_budget
        return d


def _time(name: str, fn: Callable[[], object], n: int, warmup: int = 1, note: str = "") -> Timing:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(1000.0 * (time.perf_counter() - t0))
    a = np.array(ts)
    return Timing(name, n, float(np.median(a)), float(np.percentile(a, 95)), BUDGET_MS.get(name), note)


def _ring_frame(w: int, h: int, seed: int = 0) -> np.ndarray:
    """Açık zeminde koyu dolu daire (uç kesit / pim benzeri), hafif gürültü."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 200, np.uint8)
    cv2.circle(img, (w // 2, h // 2), int(0.22 * h), (40, 40, 40), -1, cv2.LINE_AA)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def machine_info() -> dict:
    return {"platform": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "opencv": cv2.__version__, "numpy": np.__version__}


def run_image_benchmarks(n: int = 10) -> list[Timing]:
    from cross_section.analysis import analyze_cross_section
    from cross_section.synthetic import render_insulated_core, render_realistic_section
    from image_processing.live_diameter import Roi, analyze_frame
    from measurement.radial_thickness import ring_thickness
    from surface.synthetic import render_side_cable
    from winding.analysis import analyze_winding

    out = []
    for w, h in ((640, 480), (1280, 720), (1920, 1080)):
        fr = _ring_frame(w, h)
        roi = Roi.centered(w, h, 0.9)
        out.append(_time(f"canli_kare_{w}x{h}", lambda fr=fr, roi=roi: analyze_frame(fr, roi), n,
                         note="tam tarama (takipçi yok): en kötü durum"))
    sec, _ = render_realistic_section(n_cores=3, seed=1)
    out.append(_time("uc_kesit_analizi_1920x1080", lambda: analyze_cross_section(sec), max(2, n // 3),
                     note="3 damar, yalıtım kalınlığı dahil"))
    core, tr = render_insulated_core(seed=2)
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cx, cy = gray.shape[1] / 2, gray.shape[0] / 2
    inner, outer = (cx, cy, 70.0), (cx, cy, 120.0)
    out.append(_time("yalitim_kalinligi_360_isin", lambda: ring_thickness(gray, inner, outer), n))
    side, _d, (c, ang, d) = render_side_cable(winding_period=40.0, seed=3)
    out.append(_time("sargi_analizi_900x360",
                     lambda: analyze_winding(side, axis_angle_deg=ang, diameter_px=d, center=c), max(2, n // 3)))
    return out


def _result(i: int) -> dict:
    v = 10.0 + 0.01 * (i % 7)
    return {"kind": "SIDE", "status": "OK", "diameter_px": {"value": 500.0 + i % 7},
            "diameter_mm": {"value": v, "expanded_uncertainty": 0.03, "status": "OK", "calibration_id": "BENCH"},
            "conformity": {"qc": {"overall": "PASS"}}}


def run_database_benchmarks(n_rows: int = 1000, folder: str | Path | None = None) -> list[Timing]:
    from database.repository import HistoryFilter, MeasurementRepository
    from reports.excel_report import build_excel_report
    from workspace.project_db import ProjectDB

    tmp = tempfile.TemporaryDirectory() if folder is None else None
    root = Path(folder or tmp.name)
    try:
        p = root / "perf.sqlite"
        db = ProjectDB(p)
        pid = db.ensure_default_project()
        sid = db.create_session(db.create_sample(pid, "PERF"))
        i = iter(range(10 ** 9))
        rec = _time("veritabani_kayit", lambda: db.add_measurement(sid, _result(next(i))), 50,
                    note="arayüz iş parçacığında kalan senkron kayıt")
        while next(i) < n_rows:
            db.add_measurement(sid, _result(0))
        db.close()
        repo = MeasurementRepository.open(p)
        out = [rec, _time("gecmis_sorgusu_1000", lambda: repo.history(HistoryFilter()), 5,
                          note=f"{n_rows} kayıt")]
        xl = root / "perf.xlsx"
        out.append(_time("excel_raporu_1000", lambda: build_excel_report(repo, xl, HistoryFilter()), 2, warmup=0,
                         note=f"{n_rows} kayıt"))
        repo.close()
        out.append(_legacy_migration(root, n_rows))
        return out
    finally:
        if tmp is not None:
            tmp.cleanup()


def _legacy_migration(root: Path, n_rows: int) -> Timing:
    from importlib import import_module

    from database.migrate import upgrade

    base = import_module("database.migrations.versions.0001_baseline")
    ts = []
    for k in range(2):
        p = root / f"eski{k}.sqlite"
        con = sqlite3.connect(p)
        for stmt in base.SCHEMA_V017:
            con.execute(stmt)
        con.execute("INSERT INTO project (name) VALUES ('P')")
        con.execute("INSERT INTO sample (project_id, code) VALUES (1, 'N')")
        con.execute("INSERT INTO session (sample_id, name) VALUES (1, 'S')")
        con.executemany("INSERT INTO measurement (session_id, time, view, diameter_mm, data) VALUES "
                        "(1, '2026-12-01T10:00:00', 'SIDE', 10.0, ?)",
                        [('{"result": {"conformity": {"qc": {"overall": "PASS"}}}}',)] * n_rows)
        con.commit()
        con.close()
        t0 = time.perf_counter()
        upgrade(p)
        ts.append(1000.0 * (time.perf_counter() - t0))
    a = np.array(ts)
    return Timing("eski_db_gocu_1000", len(ts), float(np.median(a)), float(np.max(a)),
                  BUDGET_MS["eski_db_gocu_1000"], f"{n_rows} kayıt; yedek alma dahil")


def to_markdown(timings: list[Timing], info: dict) -> str:
    lines = ["| İş | n | medyan (ms) | %95 (ms) | bütçe (ms) | bütçede mi | not |", "|---|---|---|---|---|---|---|"]
    for t in timings:
        ok = {True: "evet", False: "**HAYIR**", None: "—"}[t.within_budget]
        lines.append(f"| {t.name} | {t.n} | {t.median_ms:.1f} | {t.p95_ms:.1f} | "
                     f"{'' if t.budget_ms is None else f'{t.budget_ms:g}'} | {ok} | {t.note} |")
    head = (f"Bilgisayar: {info['platform']}, Python {info['python']}, işlemci {info['processor']} "
            f"({info['cpu_count']} çekirdek), OpenCV {info['opencv']}, NumPy {info['numpy']}.\n"
            "Görüntüler SENTETİKTİR; süreler doğruluk hakkında bilgi vermez.\n\n")
    return head + "\n".join(lines) + "\n"
