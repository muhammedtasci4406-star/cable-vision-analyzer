"""Ölçüm geçmişi: kaydedilen ölçümler (numune / oturum filtresi), PDF rapor, CSV ve doğrulama dışa aktarımı."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from workspace.project_db import ProjectDB

COLUMNS = (
    ("id", "No"), ("time", "Zaman"), ("sample_code", "Numune"), ("session_name", "Oturum"), ("view", "Görünüş"),
    ("diameter_px", "Dış Ø (px)"), ("diameter_mm", "Dış Ø (mm)"), ("u_mm", "U (mm, k=2)"),
    ("mm_status", "mm durumu"), ("inner_mm", "İç Ø (mm)"), ("best_catalog_id", "En iyi katalog"),
    ("best_score", "Çap tutarlılığı"), ("expected_status", "Beklenen tip"), ("ai_score", "AI skoru"),
    ("image_path", "Görüntü"),
)
VIEW_TR = {"ROUND": "Kesit/yuvarlak", "SIDE": "Yan görünüş"}
EXPECTED_TR = {"CONSISTENT": "Uyumlu", "BORDERLINE": "Sınırda", "INCONSISTENT": "Uyumsuz",
               "NOT_CALIBRATED": "Ölçek yok", "NOT_MEASURED": "Ölçülmedi", "NOT_SELECTED": "Seçilmedi"}


def _status_tr(v: str) -> str:
    from core.status import MeasurementStatus

    try:
        return MeasurementStatus(v).message_tr
    except ValueError:
        return str(v)


def _cell(key: str, v) -> str:
    if v is None or v == "":
        return "—"
    if key == "time":
        d, _, t = str(v).partition("T")
        return f"{d[8:10]}.{d[5:7]} {t}" if t else str(v)
    if key == "mm_status":
        return _status_tr(v)
    if key == "expected_status":
        return EXPECTED_TR.get(v, str(v))
    if key == "view":
        return VIEW_TR.get(v, str(v))
    if key in ("best_score", "ai_score"):
        return f"%{float(v) * 100:.0f}"
    if key == "diameter_px":
        return f"{float(v):.1f}".replace(".", ",")
    if isinstance(v, float):
        return f"{v:.3f}".replace(".", ",")
    if key == "image_path":
        return Path(str(v)).name
    return str(v)


class HistoryPanel(QWidget):
    open_image = pyqtSignal(str)

    def __init__(self, db: ProjectDB, parent=None):
        super().__init__(parent)
        self.db = db
        self.sample_id: int | None = None
        self.only_active = QCheckBox("Yalnızca etkin numune")
        self.only_active.setChecked(True)
        self.count_label = QLabel()
        self.delete_button = QPushButton("Seçili ölçümü sil")
        self.pdf_button = QPushButton("PDF rapor…")
        self.pdf_button.setToolTip("Seçili ölçümler (seçim yoksa listedeki tümü) için PDF rapor: görüntü, çap, "
                                   "belirsizlik, katalog sonucu, analizler ve uyarılar.")
        self.csv_button = QPushButton("CSV dışa aktar…")
        self.validation_button = QPushButton("Doğrulama klasörüne aktar…")
        self.validation_button.setToolTip(
            "numuneler.csv, referans_olcumler.csv, goruntuler.csv ve sistem_sonuclari.csv üretir; "
            "python -m tools.evaluate_validation <klasör> ile raporlanır.")
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([c[1] for c in COLUMNS])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        top = QHBoxLayout()
        top.addWidget(self.only_active)
        top.addWidget(self.count_label, 1)
        for b in (self.delete_button, self.pdf_button, self.csv_button, self.validation_button):
            top.addWidget(b)
        note = QLabel("mm değerleri yalnızca ölçek varken yazılır; ölçek yoksa boş (—) kalır, 0 yazılmaz. "
                      "Çap tutarlılığı bir olasılık değildir.")
        note.setProperty("role", "muted")
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.addLayout(top)
        v.addWidget(self.table, 1)
        v.addWidget(note)
        self.only_active.toggled.connect(lambda _: self.reload())
        self.delete_button.clicked.connect(self.on_delete)
        self.pdf_button.clicked.connect(self.on_export_pdf)
        self.csv_button.clicked.connect(self.on_export_csv)
        self.validation_button.clicked.connect(self.on_export_validation)
        self.table.cellDoubleClicked.connect(self._on_double)
        self.reload()

    def set_sample(self, sample_id: int | None) -> None:
        self.sample_id = sample_id
        self.reload()

    def rows(self) -> list[dict]:
        if self.only_active.isChecked() and self.sample_id is not None:
            return self.db.measurements(self.sample_id)
        return self.db.measurements()

    def reload(self) -> None:
        rows = list(reversed(self.rows()))
        self.table.setRowCount(len(rows))
        for i, m in enumerate(rows):
            for j, (key, _) in enumerate(COLUMNS):
                it = QTableWidgetItem(_cell(key, m.get(key)))
                if j == 0:
                    it.setData(Qt.UserRole, m["id"])
                    it.setData(Qt.UserRole + 1, m.get("image_path"))
                if key in ("diameter_mm", "u_mm") and m.get("mm_status") not in (None, "OK"):
                    it.setToolTip("TAHMİNİ: doğrulanmış kalibrasyon yok")
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()        # yalnızca kayıt değişince çağrılır (canlı akışta değil)
        self.count_label.setText(f"{len(rows)} ölçüm")

    def selected_id(self) -> int | None:
        r = self.table.currentRow()
        it = self.table.item(r, 0) if r >= 0 else None
        return it.data(Qt.UserRole) if it else None

    def selected_ids(self) -> list[int]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 0).data(Qt.UserRole) for r in rows if self.table.item(r, 0)]

    def report_ids(self) -> list[int]:
        """Rapora girecek ölçümler: seçim varsa seçilenler, yoksa listedekilerin tümü (eskiden yeniye)."""
        return sorted(self.selected_ids() or [m["id"] for m in self.rows()])

    def export_pdf(self, path: str | Path, ids: list[int] | None = None) -> Path:
        from reports.pdf_report import build_measurement_report

        b, bpath = self.branding_provider() if getattr(self, "branding_provider", None) else (None, None)
        op = self.operator_provider() if getattr(self, "operator_provider", None) else ""
        ids = ids if ids is not None else self.report_ids()
        lang = self.lang_provider() if getattr(self, "lang_provider", None) else "tr"
        out = build_measurement_report(self.db, ids, path, operator=op, branding=b, branding_path=bpath, lang=lang)
        if hasattr(self.db, "log"):
            self.db.log("RAPOR_OLUSTURULDU", f"{Path(out).name}: ölçüm {', '.join(map(str, ids))}")
        return out

    def on_export_pdf(self) -> None:
        ids = self.report_ids()
        if not ids:
            QMessageBox.information(self, "PDF rapor", "Raporlanacak ölçüm yok.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "PDF rapor", "olcum_raporu.pdf", "PDF (*.pdf)")
        if not path:
            return
        from reports.pdf_report import ReportError

        try:
            out = self.export_pdf(path, ids)
        except ReportError as exc:
            QMessageBox.warning(self, "PDF rapor", exc.message_tr)
            return
        QMessageBox.information(self, "PDF rapor", f"{len(ids)} ölçümlük rapor yazıldı:\n{out}")

    def _on_double(self, row: int, _col: int) -> None:
        it = self.table.item(row, 0)
        if it and it.data(Qt.UserRole + 1):
            self.open_image.emit(it.data(Qt.UserRole + 1))

    def on_delete(self) -> None:
        mid = self.selected_id()
        if mid is None:
            return
        if QMessageBox.question(self, "Ölçümü sil", f"{mid} numaralı ölçüm silinsin mi?") != QMessageBox.Yes:
            return
        self.db.delete_measurement(mid)
        self.reload()

    def on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Ölçümleri dışa aktar", "olcumler.csv", "CSV (*.csv)")
        if path:
            self.db.export_measurements_csv(path, self.sample_id if self.only_active.isChecked() else None)

    def on_export_validation(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Doğrulama klasörü seçin")
        if folder:
            self.db.export_validation(folder)
            QMessageBox.information(self, "Dışa aktarıldı",
                                    f"Dört CSV yazıldı: {folder}\nRapor: python -m tools.evaluate_validation \"{folder}\"")
