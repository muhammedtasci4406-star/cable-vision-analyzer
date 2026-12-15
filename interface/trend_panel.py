"""Ölçüm geçmişi grafiği (PyQtGraph) ve Excel raporu — Faz 6.

Sorgu ``database.repository`` ile ``DatabaseWorker`` iş parçacığında yapılır; arayüz donmaz. Grafik: dış çap
(mm) zamana göre, U (k=2) hata çubukları, noktalar kalite durumuna göre renkli, beklenen kablonun kaynaklı
sınırları (varsa) yatay çizgi. Yalnız mm değeri olan ölçümler çizilir (piksel değerleri birbiriyle
karşılaştırılamaz).
"""

from __future__ import annotations

import datetime as _dt
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout,
                             QWidget)

from database.repository import HistoryFilter, stats

log = logging.getLogger(__name__)

QC_COLORS = {"PASS": (31, 157, 58), "WARNING": (208, 138, 0), "FAIL": (208, 43, 43), "UNVERIFIED": (107, 107, 107),
             None: (40, 90, 200)}
PERIODS = (("Tümü", None), ("Son 7 gün", 7), ("Son 30 gün", 30), ("Son 90 gün", 90))


def _ts(t: str | None) -> float | None:
    if not t:
        return None
    try:
        return _dt.datetime.fromisoformat(t).timestamp()
    except ValueError:
        return None


class TrendPanel(QWidget):
    loaded = pyqtSignal(int)              # çizilen nokta sayısı
    excel_written = pyqtSignal(str)

    def __init__(self, db_path: str | Path, parent=None) -> None:
        super().__init__(parent)
        from database.worker import DatabaseWorker

        self.db_path = str(db_path)
        self.worker = DatabaseWorker(self.db_path, self)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.spec_provider: Callable[[int | None], Any] = lambda _sid: None   # numune → Spec | None
        self.operator_provider: Callable[[], str] = lambda: ""
        self.version = ""
        self.rows: list = []
        self.rows_with_data = False
        self.points: list[tuple[float, float, float | None, str | None]] = []
        self.sample_combo = QComboBox()
        from database.quantities import QUANTITIES

        self.quantity_combo = QComboBox()            # v0.25: dış çap dışındaki büyüklükler
        for q in QUANTITIES.values():
            self.quantity_combo.addItem(f"{q.label} ({q.unit})", q.key)
        self.view_combo = QComboBox()
        for t, v in (("Tüm görünüşler", None), ("Yan", "SIDE"), ("Uç kesit", "ROUND")):
            self.view_combo.addItem(t, v)
        self.period_combo = QComboBox()
        for t, v in PERIODS:
            self.period_combo.addItem(t, v)
        self.refresh_button = QPushButton("Yenile")
        self.excel_button = QPushButton("Excel raporu…")
        self.excel_button.setToolTip("Seçili filtreyle Excel raporu: özet, ölçümler, kalite, kalınlık, referanslar")
        self.stats_label = QLabel("—")
        self.stats_label.setWordWrap(True)
        top = QHBoxLayout()
        for w in (QLabel("Numune:"), self.sample_combo, self.quantity_combo, self.view_combo, self.period_combo, self.refresh_button,
                  self.excel_button):
            top.addWidget(w)
        top.addStretch(1)
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.addLayout(top)
        self.plot = None
        try:
            import pyqtgraph as pg

            pg.setConfigOptions(antialias=True, background="w", foreground="k")
            self.plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom")})
            self.plot.setLabel("left", "Dış çap", units="mm")
            self.plot.showGrid(x=True, y=True, alpha=0.3)
            self.plot.addLegend(offset=(10, 10))
            v.addWidget(self.plot, 1)
        except ImportError as exc:            # paket yoksa nedeni yazılır; panel tablo/Excel ile çalışır
            log.error("pyqtgraph yüklenemedi: %s", exc)
            v.addWidget(QLabel(f"Grafik için pyqtgraph gerekli ({exc}). BASLAT.bat --onar ile kurun."))
        v.addWidget(self.stats_label)
        note = QLabel("Yalnız değeri ölçülmüş kayıtlar çizilir (mm büyüklükleri kalibrasyon ister). Renk: yeşil GEÇ, turuncu UYARI, kırmızı KAL, gri "
                      "DOĞRULANMADI, mavi kalite kararı kaydedilmemiş. Çubuklar: U (k=2).")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        v.addWidget(note)
        self.refresh_button.clicked.connect(self.reload)
        self.excel_button.clicked.connect(self.on_excel)
        for c in (self.sample_combo, self.quantity_combo, self.view_combo, self.period_combo):
            c.currentIndexChanged.connect(lambda _i: self.reload())
        self.reload_samples()

    # ------------------------------------------------------------ filtre
    def current_filter(self) -> HistoryFilter:
        days = self.period_combo.currentData()
        since = (_dt.datetime.now() - _dt.timedelta(days=days)).isoformat(timespec="seconds") if days else None
        return HistoryFilter(sample_id=self.sample_combo.currentData(), since=since,
                             view=self.view_combo.currentData())

    def reload_samples(self) -> None:
        self.worker.submit("samples", lambda repo: repo.samples())

    def set_sample(self, sample_id: int | None) -> None:
        i = self.sample_combo.findData(sample_id)
        if i >= 0 and i != self.sample_combo.currentIndex():
            self.sample_combo.setCurrentIndex(i)

    def quantity(self):
        from database.quantities import QUANTITIES

        return QUANTITIES[self.quantity_combo.currentData() or "dis_cap"]

    def reload(self) -> None:
        f = self.current_filter()
        wd = self.quantity().needs_data
        self.worker.submit("history", lambda repo: (wd, repo.history(f, with_data=wd)))

    # ------------------------------------------------------------ sonuçlar
    def _on_finished(self, key: str, result) -> None:
        if key == "samples":
            cur = self.sample_combo.currentData()
            self.sample_combo.blockSignals(True)
            self.sample_combo.clear()
            self.sample_combo.addItem("Tüm numuneler", None)
            for s in result:
                self.sample_combo.addItem(s["code"], s["id"])
            i = self.sample_combo.findData(cur)
            self.sample_combo.setCurrentIndex(max(0, i))
            self.sample_combo.blockSignals(False)
            self.reload()
        elif key == "history":
            self.rows_with_data, self.rows = result
            self._draw()
        elif key == "excel":
            self.excel_written.emit(str(result))

    def _on_failed(self, key: str, msg: str) -> None:
        self.stats_label.setText(f"Veritabanı hatası ({key}): {msg}")
        if key == "excel":
            QMessageBox.warning(self, "Excel raporu", f"Rapor yazılamadı: {msg}")

    def _draw(self) -> None:
        from database.quantities import series, series_stats

        q = self.quantity()
        if q.needs_data and not self.rows_with_data:
            self.reload()                     # büyüklük değişti, JSON'suz sonuç geldi: yeniden sorgula
            return
        pts = []
        for r, (v, u) in series(self.rows, q):
            t = _ts(r.time)
            if t is not None:
                pts.append((t, v, u, r.qc_status))
        self.points = pts
        st = series_stats(self.rows, q)
        u = q.unit
        txt = f"{q.label}: {st.n} ölçüm, {st.n_value} tanesinde değer var"
        if st.mean is not None:
            txt += f"; ortalama {st.mean:.4f} {u}"
            if st.std is not None:
                txt += f", s = {st.std:.4f} {u}"
            txt += f", aralık {st.min:.4f} – {st.max:.4f} {u}"
        st = stats(self.rows)
        if st.by_qc:
            from quality_control.qc import QcStatus

            txt += "; " + ", ".join(f"{QcStatus(k).label_tr if k in QcStatus.__members__ else 'kayıtsız'} {v}"
                                    for k, v in sorted(st.by_qc.items()))
        self.stats_label.setText(txt)
        if self.plot is not None:
            self._plot(pts)
        self.loaded.emit(len(pts))

    def _plot(self, pts) -> None:
        import numpy as np
        import pyqtgraph as pg

        p = self.plot
        p.clear()
        q = self.quantity()
        p.setLabel("left", q.label, units=q.unit)
        if not pts:
            return
        x = np.array([a[0] for a in pts])
        y = np.array([a[1] for a in pts])
        u = np.array([a[2] if a[2] is not None else 0.0 for a in pts])
        p.plot(x, y, pen=pg.mkPen((150, 150, 150), width=1))
        if (u > 0).any():
            p.addItem(pg.ErrorBarItem(x=x, y=y, height=2 * u, beam=0.0, pen=pg.mkPen((120, 120, 120))))
        for st, col in QC_COLORS.items():
            sel = [i for i, a in enumerate(pts) if a[3] == st]
            if sel:
                from quality_control.qc import QcStatus

                name = QcStatus(st).label_tr if st else "kalite kaydı yok"
                p.plot(x[sel], y[sel], pen=None, symbol="o", symbolSize=8, symbolBrush=pg.mkBrush(*col),
                       symbolPen=pg.mkPen("k", width=0.5), name=name)
        spec = self.spec_provider(self.sample_combo.currentData()) if q.spec_limits else None
        if spec is not None:
            for val, lab in ((spec.lower_mm, "alt sınır"), (spec.upper_mm, "üst sınır")):
                p.addItem(pg.InfiniteLine(pos=val, angle=0, pen=pg.mkPen((208, 43, 43), style=2),
                                          label=f"{lab} {val:g}", labelOpts={"position": 0.05}))

    # ------------------------------------------------------------ Excel
    def export_excel(self, path: str | Path) -> None:
        from reports.excel_report import build_excel_report

        f = self.current_filter()
        op, ver = self.operator_provider(), self.version
        self.worker.submit("excel", lambda repo: build_excel_report(repo, path, f, operator=op, software_version=ver))

    def on_excel(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Excel raporu", "olcum_raporu.xlsx", "Excel (*.xlsx)")
        if path:
            self.export_excel(path)

    def shutdown(self) -> None:
        self.worker.shutdown()
