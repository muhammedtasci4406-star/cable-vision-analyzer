"""Model kartları ve profil başına model atama penceresi (CVA 1.0 Faz 3).

Üstte: uygulamanın kullandığı ve planlanan modellerin kartları (durum, eğitim verisi, lisans, bilinen sınırlar).
Altta: uç kesit / dış yüzey profilleri için hangi modelin kullanılacağı ve çalıştırma cihazı (CPU / GPU).
Kaydedilen atama ``results/model_atama.json`` dosyasına yazılır ve canlı analize hemen uygulanır.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai.assignment import (
    DEVICE_LABEL_TR,
    PROFILES,
    SOURCE_LABEL_TR,
    SOURCES,
    TASKS,
    AssignmentError,
    ModelAssignment,
    active,
    set_active,
)
from ai.model_card import ModelCard, runtime_cards

log = logging.getLogger(__name__)

_DATA_SHORT = {"SENTETIK": "yalnız sentetik", "GERCEK": "gerçek", "KARISIK": "sentetik + gerçek", "YOK": "—",
               "BILINMIYOR": "bilinmiyor"}


class ModelCardsDialog(QDialog):
    assignment_changed = pyqtSignal(object)        # ModelAssignment
    log = pyqtSignal(str)

    def __init__(self, assignment_path: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model kartları ve profil ataması")
        self.resize(900, 680)
        self.assignment_path = Path(assignment_path)
        self.cards: list[ModelCard] = []

        lay = QVBoxLayout(self)
        warn = QLabel("Yapay zekâ yalnız konum / sınıf ÖNERİR; mm değeri klasik kenar ölçümünden gelir. Model skoru "
                      "ölçüm doğruluğu değildir. Yerleşik modeller yalnız SENTETİK veriyle eğitildi.")
        warn.setWordWrap(True)
        lay.addWidget(warn)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Model", "Durum", "Eğitim verisi", "Başarım kapsamı", "Lisans"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.currentCellChanged.connect(lambda r, *_: self._show_card(r))
        lay.addWidget(self.table, 2)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        lay.addWidget(self.details, 2)

        box = QGroupBox("Profil başına model ataması")
        bl = QHBoxLayout(box)
        self.combos: dict[tuple[str, str], QComboBox] = {}
        for prof, spec in PROFILES.items():
            g = QGroupBox(f"{spec.title_tr} — sınıflar: {', '.join(spec.seg_classes)}")
            f = QFormLayout(g)
            for task in spec.tasks:
                cb = QComboBox()
                for src in SOURCES:
                    cb.addItem(SOURCE_LABEL_TR[src], src)
                self.combos[(prof, task)] = cb
                f.addRow(TASKS[task][0] + ":", cb)
            bl.addWidget(g)
        lay.addWidget(box)
        row = QHBoxLayout()
        row.addWidget(QLabel("Çalıştırma cihazı:"))
        self.device = QComboBox()
        for k, v in DEVICE_LABEL_TR.items():
            self.device.addItem(v, k)
        row.addWidget(self.device)
        self.gpu_label = QLabel()
        row.addWidget(self.gpu_label, 1)
        self.save_btn = QPushButton("Kaydet ve uygula")
        self.save_btn.clicked.connect(self.save_and_apply)
        row.addWidget(self.save_btn)
        self.export_btn = QPushButton("Kartları dışa aktar (.md)")
        self.export_btn.clicked.connect(lambda: self.export_markdown())
        row.addWidget(self.export_btn)
        lay.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.load_form(active())
        self.refresh()

    # ------------------------------------------------------------------
    def load_form(self, a: ModelAssignment) -> None:
        for (prof, task), cb in self.combos.items():
            cb.setCurrentIndex(cb.findData(a.source(prof, task)))
        self.device.setCurrentIndex(self.device.findData(a.device))

    def form_assignment(self) -> ModelAssignment:
        src: dict[str, dict[str, str]] = {}
        for (prof, task), cb in self.combos.items():
            src.setdefault(prof, {})[task] = cb.currentData()
        return ModelAssignment(device=self.device.currentData(), sources=src)

    def refresh(self) -> None:
        from ai.onnx_backend import available_providers

        prov = available_providers()
        if not prov:
            self.gpu_label.setText("onnxruntime yok: OpenCV dnn (CPU) kullanılır.")
        elif "CUDAExecutionProvider" in prov:
            self.gpu_label.setText("GPU (CUDA) kullanılabilir.")
        else:
            self.gpu_label.setText("GPU yok (onnxruntime yalnız CPU): GPU seçilse de CPU kullanılır.")
        self.cards = runtime_cards(active())
        self.table.setRowCount(len(self.cards))
        for i, c in enumerate(self.cards):
            name = c.title_tr + ("" if c.path is None else f" — {Path(c.path).name}")
            vals = [name, c.status_label_tr, _DATA_SHORT.get(c.training_data, c.training_data),
                    c.metrics_scope or "—", c.license.split(".")[0]]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setToolTip(c.text_tr())
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        if self.cards:
            self.table.setCurrentCell(0, 0)
            self._show_card(0)

    def _show_card(self, row: int) -> None:
        if 0 <= row < len(self.cards):
            self.details.setPlainText(self.cards[row].text_tr())

    def save_and_apply(self) -> ModelAssignment | None:
        try:
            a = self.form_assignment()
            a.save(self.assignment_path)
        except (AssignmentError, OSError) as exc:
            self.status.setText(f"Kaydedilemedi: {exc}")
            log.error("Model ataması kaydedilemedi: %s", exc)
            return None
        set_active(a)
        missing = [f"{PROFILES[p].title_tr}: {TASKS[t][0]}" for (p, t) in self.combos
                   if (path := a.resolve(p, t)) is not None and not path.exists()]
        self.status.setText("Atama kaydedildi ve uygulandı."
                            + (" Model dosyası YOK (bu görev çalışmaz): " + "; ".join(missing) if missing else ""))
        self.log.emit(f"Model ataması değişti: cihaz {a.device}; "
                      + "; ".join(f"{p}/{t}={s}" for p, ts in a.sources.items() for t, s in ts.items()))
        self.refresh()
        self.assignment_changed.emit(a)
        return a

    def export_markdown(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            from PyQt5.QtWidgets import QFileDialog

            name, _ = QFileDialog.getSaveFileName(self, "Model kartları", str(self.assignment_path.with_name(
                "model_kartlari.md")), "Markdown (*.md)")
            if not name:
                return None
            path = name
        parts = ["# Model kartları", "", "Yapay zekâ yalnız konum / sınıf önerir; mm üretmez.", ""]
        for c in self.cards:
            parts += [f"## {c.title_tr}", "", "```", c.text_tr(), "```", ""]
        try:
            p = Path(path)
            p.write_text("\n".join(parts), encoding="utf-8")
        except OSError as exc:
            self.status.setText(f"Dışa aktarılamadı: {exc}")
            return None
        self.status.setText(f"Model kartları yazıldı: {p}")
        return p
