"""v0.17 SPC kontrol kartı penceresi (X̄ ve R; QPainter ile çizilir, ek paket gerekmez)."""

from __future__ import annotations

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                             QPushButton, QSpinBox, QVBoxLayout, QWidget)

from measurement.spc import SpcResult, xbar_r


class ChartWidget(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(700, 420)
        self.res: SpcResult | None = None
        self.spec: tuple[float, float] | None = None

    def set_result(self, res: SpcResult | None, spec=None) -> None:
        self.res, self.spec = res, spec
        self.update()

    def _panel(self, p: QPainter, rect: QRectF, pts, center, ucl, lcl, title, bad: set[int], spec=None) -> None:
        p.setBrush(Qt.NoBrush)          # önceki panelin nokta dolgusu çerçeveyi boyamasın
        p.setPen(QPen(QColor("#888888"), 1))
        p.drawRect(rect)
        p.setPen(QColor("#cccccc") if self.palette().window().color().lightness() < 128 else QColor("#222222"))
        p.drawText(rect.adjusted(6, 2, 0, 0), Qt.AlignLeft | Qt.AlignTop, title)
        vals = list(pts) + [ucl, lcl] + (list(spec) if spec else [])
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.1 or 1e-3
        lo, hi = lo - pad, hi + pad
        n = len(pts)

        def xy(i, v):
            x = rect.left() + 40 + (rect.width() - 60) * (i / max(n - 1, 1))
            y = rect.bottom() - 10 - (rect.height() - 30) * ((v - lo) / (hi - lo))
            return QPointF(x, y)

        for v, col, style, lab in ((center, "#2e7dd1", Qt.SolidLine, "CL"), (ucl, "#d02b2b", Qt.DashLine, "UCL"),
                                   (lcl, "#d02b2b", Qt.DashLine, "LCL")) + (
                ((spec[0], "#d08a00", Qt.DotLine, "ASL"), (spec[1], "#d08a00", Qt.DotLine, "ÜSL")) if spec else ()):
            p.setPen(QPen(QColor(col), 1, style))
            a, b = xy(0, v), xy(n - 1, v)
            p.drawLine(QPointF(rect.left() + 40, a.y()), QPointF(rect.right() - 20, b.y()))
            p.drawText(QPointF(rect.left() + 2, a.y() + 4), lab)
        p.setPen(QPen(QColor("#4a90e2"), 1.5))
        for i in range(1, n):
            p.drawLine(xy(i - 1, pts[i - 1]), xy(i, pts[i]))
        for i, v in enumerate(pts):
            c = QColor("#d02b2b") if i in bad else QColor("#4a90e2")
            p.setPen(c)
            p.setBrush(c)
            p.drawEllipse(xy(i, v), 3.5, 3.5)

    def paintEvent(self, _ev) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(QFont(self.font().family(), 8))
        r = self.res
        if r is None:
            p.drawText(self.rect(), Qt.AlignCenter, "Yeterli mm ölçümü yok (en az 2 alt grup gerekir).")
            return
        h = self.height()
        bad_x = {i for i, k in r.violations if not k.startswith("R ")}
        bad_r = {i for i, k in r.violations if k.startswith("R ")}
        self._panel(p, QRectF(0, 0, self.width() - 1, h * 0.6 - 4), r.xbar, r.center, r.ucl_x, r.lcl_x,
                    "X̄ kartı (mm)", bad_x, self.spec)
        self._panel(p, QRectF(0, h * 0.6, self.width() - 1, h * 0.4 - 1), r.ranges, r.rbar, r.ucl_r, r.lcl_r,
                    "R kartı (mm)", bad_r)


class SpcDialog(QDialog):
    def __init__(self, db, catalog=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SPC kontrol kartı (X̄–R, Cp/Cpk)")
        self.resize(900, 640)
        self.db, self.catalog = db, catalog
        self.source = QComboBox()
        self.n_spin = QSpinBox(minimum=2, maximum=10, value=5)
        self.lsl = QDoubleSpinBox(decimals=3, minimum=0.0, maximum=200.0, value=0.0, suffix=" mm")
        self.usl = QDoubleSpinBox(decimals=3, minimum=0.0, maximum=200.0, value=0.0, suffix=" mm")
        self.chart = ChartWidget()
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        png = QPushButton("PNG kaydet…")
        top = QGridLayout()
        top.addWidget(QLabel("Veri:"), 0, 0)
        top.addWidget(self.source, 0, 1, 1, 3)
        top.addWidget(QLabel("Alt grup:"), 1, 0)
        top.addWidget(self.n_spin, 1, 1)
        top.addWidget(QLabel("ASL / ÜSL (0 = yok):"), 1, 2)
        hb = QHBoxLayout()
        hb.addWidget(self.lsl)
        hb.addWidget(self.usl)
        top.addLayout(hb, 1, 3)
        v = QVBoxLayout(self)
        v.addLayout(top)
        v.addWidget(self.chart, 1)
        v.addWidget(self.info)
        v.addWidget(png, 0, Qt.AlignRight)
        self._fill_sources()
        self.source.currentIndexChanged.connect(self._source_changed)
        for w in (self.n_spin, self.lsl, self.usl):
            w.valueChanged.connect(lambda _: self.recompute())
        png.clicked.connect(self.on_png)
        self._source_changed()

    def _fill_sources(self) -> None:
        self.source.clear()
        ms = self.db.measurements()
        by_exp: dict[str, int] = {}
        for m in ms:
            if m.get("diameter_mm") is not None and m.get("expected_id"):
                by_exp[m["expected_id"]] = by_exp.get(m["expected_id"], 0) + 1
        for eid, k in sorted(by_exp.items(), key=lambda t: -t[1]):
            e = self.catalog.get(eid) if self.catalog is not None else None
            self.source.addItem(f"Beklenen tip: {e.designation if e else eid} ({k} ölçüm)", ("exp", eid))
        for s in self.db.samples():
            k = sum(1 for m in self.db.measurements(s["id"]) if m.get("diameter_mm") is not None)
            if k:
                self.source.addItem(f"Numune: {s['code']} ({k} ölçüm)", ("smp", s["id"]))
        n_all = sum(1 for m in ms if m.get("diameter_mm") is not None)
        self.source.addItem(f"Tüm mm ölçümleri ({n_all})", ("all", None))

    def values(self) -> list[float]:
        kind, key = self.source.currentData() or ("all", None)
        if kind == "smp":
            ms = self.db.measurements(key)
        else:
            ms = [m for m in self.db.measurements() if kind == "all" or m.get("expected_id") == key]
        return [m["diameter_mm"] for m in ms if m.get("diameter_mm") is not None]

    def _source_changed(self) -> None:
        kind, key = self.source.currentData() or ("all", None)
        e = self.catalog.get(key) if (kind == "exp" and self.catalog is not None) else None
        if e is not None:
            self.lsl.blockSignals(True)
            self.usl.blockSignals(True)
            self.lsl.setValue(e.outer_diameter_min_mm)
            self.usl.setValue(e.outer_diameter_max_mm)
            self.lsl.blockSignals(False)
            self.usl.blockSignals(False)
        self.recompute()

    def recompute(self) -> SpcResult | None:
        lsl, usl = self.lsl.value(), self.usl.value()
        spec = (lsl, usl) if usl > lsl > 0 else None
        res = xbar_r(self.values(), self.n_spin.value(), *(spec or (None, None)))
        self.result = res
        self.chart.set_result(res, spec)
        self.info.setText(res.summary_tr() if res else "Yeterli veri yok: en az 2 alt grup (ör. 10 ölçüm) gerekir.")
        return res

    def on_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Kontrol kartı", "kontrol_karti.png", "PNG (*.png)")
        if path:
            self.chart.grab().save(path)
