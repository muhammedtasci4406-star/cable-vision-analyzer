"""v0.17 Rapor şablonu ayarları (firma, logo, rapor no öneki, imza alanları, referans cihaz sertifikası)."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                             QLineEdit, QPushButton, QWidget)

from reports.branding import Branding


class BrandingDialog(QDialog):
    def __init__(self, path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Rapor şablonu")
        self.path = Path(path)
        self.b = Branding.load(self.path)
        self.company = QLineEdit(self.b.company)
        self.address = QLineEdit(self.b.address)
        self.logo = QLineEdit(self.b.logo_path)
        browse = QPushButton("Seç…")
        browse.clicked.connect(self._browse)
        logo_row = QWidget()
        lr = QHBoxLayout(logo_row)
        lr.setContentsMargins(0, 0, 0, 0)
        lr.addWidget(self.logo, 1)
        lr.addWidget(browse)
        self.prefix = QLineEdit(self.b.report_prefix)
        self.prepared_title = QLineEdit(self.b.prepared_title)
        self.approver_name = QLineEdit(self.b.approver_name)
        self.approver_title = QLineEdit(self.b.approver_title)
        self.cert = QLineEdit(self.b.calibration_certificate)
        self.cert.setPlaceholderText("ör. Mikrometre sert. no 2026-123, geçerlilik 12.2027")
        self.show_qr = QCheckBox("QR kod (rapor no + içerik özeti)")
        self.show_qr.setChecked(self.b.show_qr)
        self.show_sig = QCheckBox("İmza alanları")
        self.show_sig.setChecked(self.b.show_signatures)
        f = QFormLayout(self)
        f.addRow("Firma adı:", self.company)
        f.addRow("Adres / iletişim:", self.address)
        f.addRow("Logo (PNG/JPG):", logo_row)
        f.addRow("Rapor no öneki:", self.prefix)
        f.addRow("Hazırlayan unvanı:", self.prepared_title)
        f.addRow("Onaylayan adı:", self.approver_name)
        f.addRow("Onaylayan unvanı:", self.approver_title)
        f.addRow("Referans cihaz sertifikası:", self.cert)
        f.addRow(self.show_qr)
        f.addRow(self.show_sig)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _browse(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Logo", "", "Görüntü (*.png *.jpg *.jpeg)")
        if p:
            self.logo.setText(p)

    def save(self) -> None:
        b = self.b
        b.company, b.address, b.logo_path = self.company.text().strip(), self.address.text().strip(), self.logo.text().strip()
        b.report_prefix = self.prefix.text().strip() or "CVA"
        b.prepared_title, b.approver_name = self.prepared_title.text().strip(), self.approver_name.text().strip()
        b.approver_title, b.calibration_certificate = self.approver_title.text().strip(), self.cert.text().strip()
        b.show_qr, b.show_signatures = self.show_qr.isChecked(), self.show_sig.isChecked()
        b.save(self.path)
        self.accept()
