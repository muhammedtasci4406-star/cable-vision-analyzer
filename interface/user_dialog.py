"""v0.17: kullanıcı seçimi / ekleme ve denetim izi görüntüleyici.

Roller: Operatör (yalnızca basit mod), Mühendis, Yönetici. Bu bir parola sistemi DEĞİLDİR; amaç ölçümü
kimin yaptığını kayda geçirmek ve operatörün gelişmiş ayarlara yanlışlıkla girmesini önlemektir.
"""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                             QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

from workspace.project_db import ROLES


class UserDialog(QDialog):
    """Etkin kullanıcıyı seç veya yeni kullanıcı ekle. ``selected`` → (ad, rol) ya da None."""

    def __init__(self, db, parent=None, current: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Kullanıcı")
        self.db = db
        self.selected: tuple[str, str] | None = None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Ölçümler ve denetim izi bu kullanıcı adıyla kaydedilir. "
                             "Operatör rolü yalnızca basit modu kullanabilir."))
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _i: self.accept_selected())
        lay.addWidget(self.list)
        form = QFormLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Ad Soyad")
        self.role_combo = QComboBox()
        for k, v in ROLES.items():
            self.role_combo.addItem(v, k)
        add = QPushButton("Kullanıcı ekle")
        add.clicked.connect(self.on_add)
        row = QHBoxLayout()
        row.addWidget(self.name_edit, 1)
        row.addWidget(self.role_combo)
        row.addWidget(add)
        form.addRow("Yeni:", row)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept_selected)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.refresh(current)

    def refresh(self, current: str = "") -> None:
        self.list.clear()
        for u in self.db.users():
            it = QListWidgetItem(f"{u['name']}  ·  {ROLES.get(u['role'], u['role'])}")
            it.setData(Qt.UserRole, (u["name"], u["role"]))
            self.list.addItem(it)
            if u["name"] == current:
                self.list.setCurrentItem(it)
        if self.list.currentRow() < 0 and self.list.count():
            self.list.setCurrentRow(0)

    def on_add(self) -> bool:
        name = self.name_edit.text().strip()
        if not name:
            return False
        if self.db.user(name) is not None:
            QMessageBox.information(self, "Kullanıcı", f"{name} zaten var.")
            self.refresh(name)
            return False
        self.db.add_user(name, self.role_combo.currentData())
        self.name_edit.clear()
        self.refresh(name)
        return True

    def accept_selected(self) -> None:
        it = self.list.currentItem()
        if it is None:
            return
        self.selected = tuple(it.data(Qt.UserRole))
        self.accept()


class AuditDialog(QDialog):
    """Denetim izi (değiştirilemez) + CSV dışa aktarma."""

    def __init__(self, db, parent=None, limit: int = 2000) -> None:
        super().__init__(parent)
        self.setWindowTitle("Denetim izi")
        self.resize(820, 480)
        self.db = db
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Her kayıt, düzenleme ve silme burada zaman ve kullanıcıyla tutulur. "
                             "Kayıtlar değiştirilemez ve silinemez (veritabanı tetikleyicisi)."))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Zaman", "Kullanıcı", "İşlem", "Ayrıntı"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        exp = QPushButton("CSV dışa aktar…")
        exp.clicked.connect(self.on_export)
        row.addStretch(1)
        row.addWidget(exp)
        close = QPushButton("Kapat")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)
        rows = db.audit_log(limit)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, k in enumerate(("time", "user", "action", "detail")):
                self.table.setItem(i, j, QTableWidgetItem(str(r.get(k) or "")))
        self.table.resizeColumnsToContents()

    def export_csv(self, path):
        return self.db.export_audit_csv(path)

    def on_export(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Denetim izi", "denetim_izi.csv", "CSV (*.csv)")
        if p:
            self.export_csv(p)
