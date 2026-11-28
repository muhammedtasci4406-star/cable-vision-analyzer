"""Toplu analiz penceresi: kayıtlı fotoğraf/video → analiz → Excel (kamera gerekmez).

İş arka plan iş parçacığında çalışır; arayüz ve canlı kamera donmaz. Durdur düğmesi o ana kadar
işlenen kareleri korur ve Excel'e yazar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PyQt5.QtCore import QObject, QThread, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                             QListWidget, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout)

from batch.runner import ANALYSIS_TR, IMAGE_EXT, VIDEO_EXT, collect_inputs, export_excel, run_batch


class _BatchWorker(QObject):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object, str)          # satırlar, hata

    def __init__(self, paths, analyses, scales, catalog, video_step, recursive, max_frames):
        super().__init__()
        self.args = (paths, analyses, scales, catalog, video_step, recursive, max_frames)
        self.stop = False

    def run(self) -> None:
        paths, analyses, scales, catalog, step, rec, mx = self.args
        try:
            rows = run_batch(paths, analyses, scales, catalog, step, rec, mx,
                             progress=lambda n, src: (self.progress.emit(n, src), not self.stop)[1])
            self.finished.emit(rows, "")
        except Exception as exc:  # toplu iş hatası arayüzü düşürmemeli
            self.finished.emit([], f"{type(exc).__name__}: {exc}")


class BatchDialog(QDialog):
    log = pyqtSignal(str)

    def __init__(self, scale_provider: Callable[[], dict] = dict, catalog_provider: Callable[[], object] = lambda: None,
                 out_dir: Path | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Toplu Analiz (fotoğraf / video)")
        self.resize(720, 560)
        self.scale_provider, self.catalog_provider = scale_provider, catalog_provider
        self.rows: list = []
        self.last_output: Path | None = None
        self._thread: QThread | None = None
        self._worker: _BatchWorker | None = None

        self.inputs = QListWidget()
        add_files = QPushButton("Dosya ekle…")
        add_dir = QPushButton("Klasör ekle…")
        clear = QPushButton("Temizle")
        self.recursive = QCheckBox("Alt klasörler dahil")
        self.checks = {}
        chk_row = QHBoxLayout()
        for key in ANALYSIS_TR:
            c = QCheckBox(ANALYSIS_TR[key])
            c.setChecked(key == "diameter")
            self.checks[key] = c
            chk_row.addWidget(c)
        chk_row.addStretch(1)
        self.video_step = QSpinBox()
        self.video_step.setRange(1, 10000)
        self.video_step.setValue(30)
        self.video_step.setSuffix(" karede bir")
        self.max_frames = QSpinBox()
        self.max_frames.setRange(0, 100000)
        self.max_frames.setValue(300)
        self.max_frames.setSpecialValueText("sınırsız")
        self.use_scale = QCheckBox("Etkin ölçeği kullan (mm değerleri TAHMİNİ)")
        self.out_path = QLineEdit(str((out_dir or Path.cwd()) / "toplu_analiz.xlsx"))
        browse = QPushButton("…")
        self.start_button = QPushButton("Başlat")
        self.stop_button = QPushButton("Durdur")
        self.stop_button.setEnabled(False)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(2000)

        files_row = QHBoxLayout()
        for w in (add_files, add_dir, clear, self.recursive):
            files_row.addWidget(w)
        files_row.addStretch(1)
        out_row = QHBoxLayout()
        out_row.addWidget(self.out_path, 1)
        out_row.addWidget(browse)
        form = QFormLayout()
        form.addRow("Analizler", chk_row)
        form.addRow("Video örnekleme", self.video_step)
        form.addRow("Video başına en fazla", self.max_frames)
        form.addRow("", self.use_scale)
        form.addRow("Excel dosyası", out_row)
        btns = QHBoxLayout()
        btns.addWidget(self.bar, 1)
        btns.addWidget(self.start_button)
        btns.addWidget(self.stop_button)
        note = QLabel("Kamera gerekmez. Fotoğraflar: " + ", ".join(sorted(IMAGE_EXT)) + ". Videolar: "
                      + ", ".join(sorted(VIDEO_EXT)) + ". Boş hücre = ölçülmedi (0 değildir). Sonuçlar "
                      "doğrulanmamış sistem çıktısıdır.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        v = QVBoxLayout(self)
        v.addLayout(files_row)
        v.addWidget(self.inputs, 1)
        v.addLayout(form)
        v.addLayout(btns)
        v.addWidget(self.text, 1)
        v.addWidget(note)

        add_files.clicked.connect(self._on_add_files)
        add_dir.clicked.connect(self._on_add_dir)
        clear.clicked.connect(self.inputs.clear)
        browse.clicked.connect(self._on_browse)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.request_stop)
        self.use_scale.setEnabled(bool(self.scale_provider()))

    # ------------------------------------------------------------ girdiler
    def add_paths(self, paths) -> None:
        have = {self.inputs.item(i).text() for i in range(self.inputs.count())}
        for p in paths:
            if str(p) not in have:
                self.inputs.addItem(str(p))

    def paths(self) -> list[str]:
        return [self.inputs.item(i).text() for i in range(self.inputs.count())]

    def _on_add_files(self) -> None:
        pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXT | VIDEO_EXT))
        files, _ = QFileDialog.getOpenFileNames(self, "Fotoğraf / video seçin", "", f"Görüntü ve video ({pat})")
        self.add_paths(files)

    def _on_add_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Klasör seçin")
        if d:
            self.add_paths([d])

    def _on_browse(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Excel dosyası", self.out_path.text(), "Excel (*.xlsx)")
        if p:
            self.out_path.setText(p if p.lower().endswith(".xlsx") else p + ".xlsx")

    # ------------------------------------------------------------ çalıştırma
    @property
    def running(self) -> bool:
        return self._thread is not None

    def analyses(self) -> list[str]:
        return [k for k, c in self.checks.items() if c.isChecked()]

    def start(self) -> bool:
        if self.running:
            return False
        paths, analyses = self.paths(), self.analyses()
        if not paths or not analyses:
            self.text.appendPlainText("Önce dosya/klasör ekleyin ve en az bir analiz seçin.")
            return False
        n_files = len(collect_inputs(paths, self.recursive.isChecked()))
        if n_files == 0:
            self.text.appendPlainText("Seçilen yollarda desteklenen fotoğraf/video yok.")
            return False
        self.text.appendPlainText(f"{n_files} dosya işlenecek: " + ", ".join(ANALYSIS_TR[a] for a in analyses))
        self.bar.setRange(0, 0)              # video kare sayısı önceden bilinmiyor: belirsiz ilerleme
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        scales = self.scale_provider() if self.use_scale.isChecked() else {}
        catalog = self.catalog_provider() if any(a in analyses for a in ("section", "print")) else None
        self._thread = QThread(self)
        self._worker = _BatchWorker(paths, analyses, scales, catalog, self.video_step.value(),
                                    self.recursive.isChecked(), self.max_frames.value() or None)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._thread.start()
        return True

    def request_stop(self) -> None:
        if self._worker is not None:
            self._worker.stop = True
            self.text.appendPlainText("Durduruluyor (işlenen kareler kaydedilecek)…")

    def _on_progress(self, n: int, src: str) -> None:
        self.text.appendPlainText(f"{n}: {Path(src).name}")

    def _on_finished(self, rows, error: str) -> None:
        self._thread.quit()
        self._thread.wait(5000)
        self._thread = None
        self._worker = None
        self.bar.setRange(0, 1)
        self.bar.setValue(1)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.rows = rows
        if error:
            self.text.appendPlainText("Hata: " + error)
            return
        if not rows:
            self.text.appendPlainText("İşlenen kare yok.")
            return
        try:
            out = export_excel(rows, self.out_path.text(), {
                "Analizler": ", ".join(ANALYSIS_TR[a] for a in self.analyses()),
                "Video adımı": self.video_step.value(), "Girdiler": "; ".join(self.paths()),
                "Ölçek": "etkin ölçek (TAHMİNİ)" if self.use_scale.isChecked() else "yok (mm hesaplanmadı)"})
        except Exception as exc:  # dosya açık / izin yok
            self.text.appendPlainText(f"Excel yazılamadı: {exc}")
            return
        self.last_output = out
        errs = sum(1 for r in rows if r.error)
        msg = f"{len(rows)} satır yazıldı: {out}" + (f" ({errs} satırda hata)" if errs else "")
        self.text.appendPlainText(msg)
        self.log.emit("Toplu analiz: " + msg)

    def closeEvent(self, ev) -> None:
        if self._worker is not None:
            self._worker.stop = True
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(5000)
        super().closeEvent(ev)
