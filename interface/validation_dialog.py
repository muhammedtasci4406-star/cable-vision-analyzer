"""v0.17 Doğrulama sihirbazı: referans değerleri gir, %90 hedefini ve Gage R&R'yi hesapla, PDF üret."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
                             QHeaderView, QLabel, QMessageBox, QPushButton, QSpinBox, QTableWidget,
                             QTableWidgetItem, QVBoxLayout)

from validation.gage import GageSettings, analyze_workspace

GUIDE = ("<b>Nasıl yapılır?</b> 1) Her kablo için bir numune açın (Gelişmiş mod → Çalışma alanı). "
         "2) Kumpas/mikrometreyle dış çapı 3 noktada, 0° ve 90° yönünde ölçüp ortalamasını aşağıdan "
         "<i>Referans Ø</i> olarak girin (uç kesit için damar sayısını da). 3) Uygulamada ölçek alıp her kabloyu "
         "5 kez, kabloyu her seferinde yerinden çıkarıp yeniden koyarak ölçün ve kaydedin. Başka bir gün / "
         "operatörle yeni bir oturumda tekrarlayın. 4) <i>Hesapla</i>. %90 iddiası için ≈150 ölçüm gerekir "
         "(30 kablo × 5 tekrar).")

COLS = ["Numune", "Katalog tipi", "Referans Ø (mm)", "n", "Ortalama (mm)", "Yanlılık (mm)", "Tolerans içi",
        "Oturum"]


class ValidationDialog(QDialog):
    def __init__(self, db, parent=None, operator_provider=None, header_provider=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Doğrulama sihirbazı — %90 hedefi ve Gage R&R")
        self.resize(980, 680)
        self.db = db
        self.report = None
        self.operator_provider = operator_provider or (lambda: "")
        self.header_provider = header_provider
        guide = QLabel(GUIDE)
        guide.setWordWrap(True)
        guide.setTextFormat(Qt.RichText)

        self.abs_tol = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=5.0, singleStep=0.01, value=0.10,
                                      suffix=" mm")
        self.rel_tol = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=20.0, singleStep=0.1, value=1.0, suffix=" %")
        self.target = QSpinBox(minimum=50, maximum=100, value=90, suffix=" %")
        sbox = QGroupBox("Hedef ve tolerans")
        sg = QGridLayout(sbox)
        sg.addWidget(QLabel("Mutlak tolerans:"), 0, 0)
        sg.addWidget(self.abs_tol, 0, 1)
        sg.addWidget(QLabel("Bağıl tolerans:"), 0, 2)
        sg.addWidget(self.rel_tol, 0, 3)
        sg.addWidget(QLabel("Hedef oran:"), 0, 4)
        sg.addWidget(self.target, 0, 5)

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)

        self.ref_spin = QDoubleSpinBox(decimals=3, minimum=0.1, maximum=200.0, value=10.0, suffix=" mm")
        self.res_spin = QDoubleSpinBox(decimals=3, minimum=0.0, maximum=1.0, singleStep=0.005, value=0.01,
                                       suffix=" mm")
        self.res_spin.setToolTip("Referans aletin çözünürlüğü (kumpas 0,01 / 0,02 mm, mikrometre 0,001 mm). "
                                 "Ölçümün belirsizlik beyanını (En) sınamak için kullanılır; 0 = bilinmiyor.")
        self.ref_button = QPushButton("Seçili numuneye dış çap referansı ekle")
        self.cores_spin = QSpinBox(minimum=1, maximum=61, value=3)
        self.cores_button = QPushButton("Damar sayısı referansı ekle")
        rb = QHBoxLayout()
        for w in (QLabel("Referans Ø:"), self.ref_spin, QLabel("çözünürlük:"), self.res_spin, self.ref_button, QLabel("  Damar:"), self.cores_spin,
                  self.cores_button):
            rb.addWidget(w)
        rb.addStretch(1)

        self.result_label = QLabel("Hesaplamak için 'Hesapla'ya basın.")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result_label.setStyleSheet("font-size: 11pt;")
        self.calc_button = QPushButton("Hesapla")
        self.pdf_button = QPushButton("PDF rapor…")
        self.pdf_button.setEnabled(False)
        close = QPushButton("Kapat")
        bb = QHBoxLayout()
        bb.addWidget(self.calc_button)
        bb.addWidget(self.pdf_button)
        bb.addStretch(1)
        bb.addWidget(close)

        v = QVBoxLayout(self)
        v.addWidget(guide)
        v.addWidget(sbox)
        v.addWidget(self.table, 1)
        v.addLayout(rb)
        v.addWidget(self.result_label)
        v.addLayout(bb)

        self.calc_button.clicked.connect(self.recompute)
        self.pdf_button.clicked.connect(self.on_pdf)
        self.ref_button.clicked.connect(self.on_add_ref)
        self.cores_button.clicked.connect(self.on_add_cores)
        close.clicked.connect(self.accept)
        self.recompute()

    def settings(self) -> GageSettings:
        return GageSettings(abs_tol_mm=self.abs_tol.value(), rel_tol=self.rel_tol.value() / 100,
                            target=self.target.value() / 100)

    def selected_sample(self) -> int | None:
        r = self.table.currentRow()
        if r < 0:
            return None
        it = self.table.item(r, 0)
        return it.data(Qt.UserRole) if it else None

    def recompute(self) -> None:
        sel = self.selected_sample()
        self.report = analyze_workspace(self.db, self.settings())
        cats = {s["id"]: s.get("catalog_id") or "—" for s in self.db.samples()}
        self.table.setRowCount(0)
        for r in self.report.rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            f = (lambda v, nd=3: "—" if v is None else f"{v:.{nd}f}".replace(".", ","))
            vals = [r.code, cats.get(r.sample_id, "—"), f(r.ref_mm), str(r.n), f(r.mean_mm), f(r.bias_mm),
                    f"{r.n_pass}/{r.n}" if r.ref_mm is not None else "—", str(r.n_sessions)]
            for j, t in enumerate(vals):
                it = QTableWidgetItem(t)
                if j == 0:
                    it.setData(Qt.UserRole, r.sample_id)
                self.table.setItem(i, j, it)
            if r.sample_id == sel:
                self.table.selectRow(i)
        verdict = self.report.tolerance.verdict
        color = {"MET": "#2e9e2e", "NOT_MET": "#c03030"}.get(verdict, "#c07a00")
        self.result_label.setText(self.report.summary_tr())
        self.result_label.setStyleSheet(f"font-size: 11pt; color: {color};")
        self.pdf_button.setEnabled(bool(self.report.rows))

    def _need_sample(self) -> int | None:
        sid = self.selected_sample()
        if sid is None:
            QMessageBox.information(self, "Numune seçin", "Önce tablodan bir numune seçin.")
        return sid

    def on_add_ref(self) -> None:
        sid = self._need_sample()
        if sid is not None:
            self.db.add_reference(sid, "dis_cap", self.ref_spin.value(), instrument="kumpas/mikrometre",
                                  resolution=self.res_spin.value() or None, operator=self.operator_provider() or "")
            self.recompute()

    def on_add_cores(self) -> None:
        sid = self._need_sample()
        if sid is not None:
            self.db.add_reference(sid, "damar_sayisi", self.cores_spin.value(), operator=self.operator_provider() or "")
            self.recompute()

    def export_pdf(self, path: str | Path) -> Path:
        from reports.validation_report import build_validation_report
        if self.report is None:
            self.recompute()
        b, bpath = self.header_provider() if self.header_provider else (None, None)
        return build_validation_report(self.report, path, operator=self.operator_provider() or "",
                                       branding=b, branding_path=bpath)

    def on_pdf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Doğrulama raporu", "dogrulama_raporu.pdf", "PDF (*.pdf)")
        if path:
            try:
                out = self.export_pdf(path)
            except Exception as exc:  # noqa: BLE001 – kullanıcıya göster
                QMessageBox.warning(self, "PDF üretilemedi", str(exc))
                return
            QMessageBox.information(self, "PDF hazır", str(out))
