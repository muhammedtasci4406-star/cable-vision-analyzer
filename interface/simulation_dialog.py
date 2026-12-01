"""Simülasyon penceresi: sanal kabloyu sanal kameraya göster, uygulamanın analiz hattını çalıştır,
bilinen gerçek değerle karşılaştır, PDF rapor üret, toplu doğruluk taraması yap.

Her şey arka plan iş parçacığında çalışır (kural 8). Pencerenin başlığı ve her kare "SİMÜLASYON" taşır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                             QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
                             QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from interface.camera_widget import bgr_to_qimage
from simulation.cable_model import JACKET_COLORS, PRESETS, WINDING_KINDS, WIRE_MATERIALS, CableSpec
from simulation.runner import SIM_BANNER
from simulation.virtual_camera import CAMERA_PRESETS

VIEW_TR = {"side": "Yan görünüş", "end": "Uç kesit"}
LIGHT_TR = {"both": "Arka (çap) + ön (sargı)", "front": "Yalnızca ön ışık", "back": "Yalnızca arka ışık"}


class _SimWorker(QObject):
    frame = pyqtSignal(object)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, spec, cam, distance, scale_err, seed, fixture, use_yolo):
        super().__init__()
        self.a = (spec, cam, distance, scale_err, seed, fixture, use_yolo)

    def run(self) -> None:
        spec, cam, distance, scale_err, seed, fixture, use_yolo = self.a
        try:
            from simulation.live_scene import SimulationScene
            from simulation.runner import run_simulation

            sc = SimulationScene(spec, cam, distance, enter_s=1.0, fixture=fixture, fps=15, seed=seed)
            for i in range(18):                       # kablo kadraja girer ve durur
                self.frame.emit(sc.frame_at(i / 15))
            rep = run_simulation(spec, cam, seed=seed, distance_mm=distance, scale_error_pct=scale_err,
                                 use_yolo=use_yolo)
            self.done.emit(rep)
        except Exception as exc:  # simülasyon hatası arayüzü düşürmemeli
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _SweepWorker(QObject):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, n, cam, use_yolo):
        super().__init__()
        self.a = (n, cam, use_yolo)

    def run(self) -> None:
        try:
            from simulation.sweep import run_sweep

            n, cam, use_yolo = self.a
            self.done.emit(run_sweep(n, 1000, cam, use_yolo, progress=lambda k, m: self.progress.emit(k, m)))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class SimulationDialog(QDialog):
    log = pyqtSignal(str)

    def __init__(self, out_dir: Path | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Simülasyon — sanal kablo, sanal kamera (gerçek ölçüm değildir)")
        self.resize(1280, 800)
        self.out_dir = Path(out_dir) if out_dir else Path.cwd()
        self.reports: list = []
        self._threads: list[QThread] = []
        self._worker = None

        # --- parametreler ---------------------------------------------------
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS))
        self.view = QComboBox()
        for k, v in VIEW_TR.items():
            self.view.addItem(v, k)
        self.diam = _dspin(0.5, 80, 2, " mm")
        self.light = QComboBox()
        for k, v in LIGHT_TR.items():
            self.light.addItem(v, k)
        self.winding = QComboBox()
        for k, v in WINDING_KINDS.items():
            self.winding.addItem(v, k)
        self.alpha = _dspin(0, 90, 1, " °")
        self.nwires = QSpinBox()
        self.nwires.setRange(4, 120)
        self.wfrac = _dspin(0.3, 0.98, 2, "")
        self.material = QComboBox()
        for k, (_, v) in WIRE_MATERIALS.items():
            self.material.addItem(v, k)
        self.jacket = QComboBox()
        for k, (_, v) in JACKET_COLORS.items():
            self.jacket.addItem(v, k)
        self.ncores = QSpinBox()
        self.ncores.setRange(0, 5)
        self.cored = _dspin(0, 40, 2, " mm")
        self.condd = _dspin(0, 30, 2, " mm")
        self.innerd = _dspin(0, 70, 2, " mm")
        self.innerd.setSpecialValueText("yok")
        self.axis = _dspin(-89, 89, 1, " °")
        self.camera = QComboBox()
        self.camera.addItems(list(CAMERA_PRESETS))
        self.distance = _dspin(0, 1000, 0, " mm")
        self.distance.setSpecialValueText("otomatik")
        self.scale_err = _dspin(-10, 10, 2, " %")
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.hand = QCheckBox("Elde tutuluyor (titreme)")
        self.use_yolo = QCheckBox("YOLO11 kullan (varsa)")
        self.use_yolo.setChecked(True)

        form = QFormLayout()
        for lab, w in [("Hazır sanal kablo", self.preset), ("Görünüş", self.view), ("Dış çap", self.diam),
                       ("Işık", self.light), ("Sargı", self.winding), ("Sargı açısı α", self.alpha),
                       ("Tel sayısı", self.nwires), ("Tel oranı (tel/periyot)", self.wfrac),
                       ("Tel malzemesi", self.material), ("Kılıf rengi", self.jacket), ("Damar sayısı", self.ncores),
                       ("Damar çapı", self.cored), ("İletken çapı", self.condd), ("İç çap (boru)", self.innerd),
                       ("Eksen eğimi", self.axis), ("Sanal kamera", self.camera), ("Mesafe", self.distance),
                       ("Kalibrasyon hatası", self.scale_err), ("Tohum", self.seed)]:
            form.addRow(lab, w)
        form.addRow(self.hand)
        form.addRow(self.use_yolo)
        note = QLabel("Hazır kablolar simülasyon girdisidir; katalog verisi değildir.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#8a4b00")
        form.addRow(note)
        box = QGroupBox("Sanal kablo ve kamera")
        box.setLayout(form)

        self.btn_run = QPushButton("▶  Kabloyu kameraya göster ve analiz et")
        self.btn_run.setStyleSheet("font-weight:bold; padding:6px")
        self.btn_pdf = QPushButton("PDF rapor…")
        self.btn_pdf.setEnabled(False)
        self.sweep_n = QSpinBox()
        self.sweep_n.setRange(5, 500)
        self.sweep_n.setValue(30)
        self.btn_sweep = QPushButton("Toplu doğruluk taraması")
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        left = QVBoxLayout()
        left.addWidget(box)
        left.addWidget(self.btn_run)
        left.addWidget(self.btn_pdf)
        sw = QHBoxLayout()
        sw.addWidget(QLabel("Rastgele kablo:"))
        sw.addWidget(self.sweep_n)
        sw.addWidget(self.btn_sweep)
        left.addLayout(sw)
        left.addWidget(self.progress)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)

        # --- görüntü ve sonuçlar --------------------------------------------
        banner = QLabel(SIM_BANNER)
        banner.setStyleSheet("background:#a00020; color:white; font-weight:bold; padding:4px")
        self.image = QLabel("Sanal kamera görüntüsü burada görünür")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(640, 360)
        self.image.setStyleSheet("background:#202020; color:#aaa")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Büyüklük", "Gerçek (girdi)", "Ölçülen", "Hata", "Hedef", "Durum / not"])
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumHeight(150)
        right = QSplitter(Qt.Vertical)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(banner)
        tl.addWidget(self.image, 1)
        right.addWidget(top)
        right.addWidget(self.table)
        right.addWidget(self.text)
        right.setSizes([480, 220, 120])
        main = QSplitter(Qt.Horizontal)
        main.addWidget(lw)
        main.addWidget(right)
        main.setSizes([330, 950])
        lay = QVBoxLayout(self)
        lay.addWidget(main)

        self.preset.currentIndexChanged.connect(self._load_preset)
        self.view.currentIndexChanged.connect(self._update_enabled)
        self.winding.currentIndexChanged.connect(self._update_enabled)
        self.ncores.valueChanged.connect(self._update_enabled)
        self.btn_run.clicked.connect(self.run)
        self.btn_pdf.clicked.connect(self.export_pdf)
        self.btn_sweep.clicked.connect(self.run_sweep)
        self._load_preset()

    # --- parametreler ------------------------------------------------------
    def _load_preset(self) -> None:
        s = PRESETS[self.preset.currentText()]
        _set_combo(self.view, s.view)
        self.diam.setValue(s.outer_d_mm)
        _set_combo(self.light, s.lighting)
        _set_combo(self.winding, s.winding)
        self.alpha.setValue(s.winding_angle_deg)
        self.nwires.setValue(s.n_wires)
        self.wfrac.setValue(s.wire_fraction)
        _set_combo(self.material, s.wire_material)
        _set_combo(self.jacket, s.jacket_color)
        self.ncores.setValue(s.n_cores)
        self.cored.setValue(s.core_d_mm or 0.0)
        self.condd.setValue(s.conductor_d_mm or 0.0)
        self.innerd.setValue(s.inner_d_mm or 0.0)
        self.axis.setValue(s.axis_angle_deg)
        self._update_enabled()

    def _update_enabled(self) -> None:
        side = self.view.currentData() == "side"
        wound = side and self.winding.currentData() != "plain"
        for w in (self.winding, self.axis, self.light):
            w.setEnabled(side)
        for w in (self.alpha, self.nwires, self.wfrac, self.material):
            w.setEnabled(wound)
        self.ncores.setEnabled(not side)
        cores = (not side) and self.ncores.value() > 0
        self.cored.setEnabled(cores)
        self.condd.setEnabled(cores)
        self.innerd.setEnabled((not side) and self.ncores.value() == 0)

    def spec(self) -> CableSpec:
        side = self.view.currentData() == "side"
        nc = 0 if side else self.ncores.value()
        s = CableSpec(name=self.preset.currentText() + " (düzenlendi)" if self._edited() else self.preset.currentText(),
                      view=self.view.currentData(), outer_d_mm=self.diam.value(),
                      lighting=self.light.currentData() if side else "front", winding=self.winding.currentData() if side
                      else "plain", winding_angle_deg=self.alpha.value(), n_wires=self.nwires.value(),
                      wire_fraction=self.wfrac.value(), wire_material=self.material.currentData(),
                      jacket_color=self.jacket.currentData(), n_cores=nc,
                      core_d_mm=self.cored.value() if nc else None, conductor_d_mm=self.condd.value() if nc else None,
                      inner_d_mm=(self.innerd.value() or None) if (not side and nc == 0) else None,
                      axis_angle_deg=self.axis.value())
        s.validate()
        return s

    def _edited(self) -> bool:
        p = PRESETS[self.preset.currentText()]
        try:
            return (abs(p.outer_d_mm - self.diam.value()) > 1e-6 or p.view != self.view.currentData()
                    or (p.view == "side" and p.winding != self.winding.currentData()))
        except Exception:
            return True

    # --- çalıştırma --------------------------------------------------------
    def run(self) -> None:
        try:
            spec = self.spec()
        except ValueError as exc:
            self.text.setPlainText(f"Parametre hatası: {exc}")
            return
        cam = CAMERA_PRESETS[self.camera.currentText()]
        dist = self.distance.value() or None
        self.btn_run.setEnabled(False)
        self.text.setPlainText("Sanal kablo kameraya gösteriliyor…")
        w = _SimWorker(spec, cam, dist, self.scale_err.value(), self.seed.value(), not self.hand.isChecked(),
                       self.use_yolo.isChecked())
        w.frame.connect(self._show)
        w.done.connect(self._done)
        w.failed.connect(self._failed)
        self._start(w)

    def _start(self, worker) -> None:
        th = QThread(self)
        worker.moveToThread(th)
        th.started.connect(worker.run)
        for sig in ("done", "failed"):
            getattr(worker, sig).connect(th.quit)
        th.finished.connect(lambda: self._threads.remove(th) if th in self._threads else None)
        self._worker = worker
        self._threads.append(th)
        th.start()

    def _show(self, frame: np.ndarray) -> None:
        pm = QPixmap.fromImage(bgr_to_qimage(frame))
        self.image.setPixmap(pm.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _done(self, rep) -> None:
        self.btn_run.setEnabled(True)
        self.reports.append(rep)
        self.btn_pdf.setEnabled(True)
        self._show(rep.overlay)
        self.table.setRowCount(0)
        for r in rep.rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            unit = f" {r.unit}" if r.unit else ""
            vals = [r.quantity, _cell(r.truth, unit), _cell(r.measured, unit),
                    "—" if r.error is None else f"{r.error:+.3f}" + (f" (%{r.error_pct:+.2f})" if r.error_pct is not None else ""),
                    "—" if r.within_target is None else ("✔" if r.within_target else "✘"),
                    r.status + (f" — {r.note}" if r.note else "")]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j == 4 and r.within_target is not None:
                    it.setForeground(QColor("#1a7f37" if r.within_target else "#c62828"))
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        self.text.setPlainText(rep.summary_tr() + "\n\nSüreler (ms): " +
                               ", ".join(f"{k} {v:.0f}" for k, v in rep.timings_ms.items()))
        self.log.emit(f"Simülasyon: {rep.spec.name} — {rep.n_target_ok}/{rep.n_target_checked} büyüklük hedef içinde "
                      "(SİMÜLASYON, gerçek ölçüm değil)")

    def _failed(self, msg: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_sweep.setEnabled(True)
        self.progress.setVisible(False)
        self.text.setPlainText(f"Simülasyon hatası: {msg}")

    def export_pdf(self, path: str | None = None) -> Path | None:
        if not self.reports:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Simülasyon raporu", str(self.out_dir / "simulasyon_raporu.pdf"),
                                                  "PDF (*.pdf)")
            if not path:
                return None
        from simulation.report import build_simulation_report

        out = build_simulation_report(self.reports[-10:], path)
        self.text.appendPlainText(f"\nPDF yazıldı: {out}")
        self.log.emit(f"Simülasyon raporu: {out}")
        return out

    def run_sweep(self) -> None:
        cam = CAMERA_PRESETS[self.camera.currentText()]
        self.btn_sweep.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, self.sweep_n.value())
        self.progress.setValue(0)
        w = _SweepWorker(self.sweep_n.value(), cam, self.use_yolo.isChecked())
        w.progress.connect(lambda k, n: self.progress.setValue(k))
        w.done.connect(self._sweep_done)
        w.failed.connect(self._failed)
        self._start(w)

    def _sweep_done(self, res: dict) -> None:
        from simulation.sweep import sweep_table_tr

        self.btn_sweep.setEnabled(True)
        self.progress.setVisible(False)
        self.last_sweep = res
        self.text.setPlainText(sweep_table_tr(res) + "\n\nOMH = ortalama mutlak hata; %95 = mutlak hatanın 95. "
                               "yüzdeliği; hedef = ±0,1 mm veya ±%1 (uzunluklar), ±1° (açı).")
        self.log.emit(f"Simülasyon taraması tamamlandı ({res['n_scenes']} sanal kablo)")

    def closeEvent(self, ev) -> None:
        for th in list(self._threads):
            th.quit()
            th.wait(3000)
        super().closeEvent(ev)


def _dspin(lo, hi, dec, suffix) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSuffix(suffix)
    return s


def _set_combo(c: QComboBox, data) -> None:
    i = c.findData(data)
    if i >= 0:
        c.setCurrentIndex(i)


def _cell(v, unit) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}{unit}"
    if isinstance(v, int):
        return f"{v}{unit}"
    return str(v)

